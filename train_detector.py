"""Train a defensive image detector from an existing, labelled evaluation corpus."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from feature_squeezing import calibrate, score_images
from train_gtsrb import CLASSES, IMAGE_SIZE, TrafficSignCNN, preprocessing, write_json

SPLITS = ("train", "validation", "test")


def read_manifest(manifest):
    root = manifest.parent.resolve()
    splits = {split: [] for split in SPLITS}
    groups = {}
    files = set()
    content = {}
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        required = {"path", "split", "source_group", "label"}
        if not required.issubset(rows.fieldnames or []):
            raise ValueError("Manifest requires path, split, source_group and label columns.")
        for line, row in enumerate(rows, 2):
            if any(row[key] is None for key in required) or None in row:
                raise ValueError(f"Unexpected number of fields on line {line}.")
            split, group, label = (row[key].strip() for key in ("split", "source_group", "label"))
            relative = Path(row["path"].strip())
            image = (root / relative).resolve()
            if split not in splits or not group or label not in {"0", "1"}:
                raise ValueError(f"Invalid split, source group or label on line {line}.")
            if relative.is_absolute() or not image.is_relative_to(root) or not image.is_file():
                raise ValueError(f"Image on line {line} must be a file inside the manifest directory.")
            if image in files:
                raise ValueError(f"Duplicate image path on line {line}.")
            files.add(image)
            if groups.setdefault(group, split) != split:
                raise ValueError(f"Source group {group} appears in multiple splits.")
            try:
                with Image.open(image) as source:
                    rgb = source.convert("RGB")
                    digest = hashlib.sha256(
                        f"{rgb.width}x{rgb.height}:".encode("ascii") + rgb.tobytes()
                    ).hexdigest()
            except (OSError, Image.DecompressionBombError) as exc:
                raise ValueError(f"Unreadable or oversized image on line {line}: {image}") from exc
            if content.setdefault(digest, (split, label)) != (split, label):
                raise ValueError(f"Identical image pixels have a conflicting split or label on line {line}.")
            splits[split].append((image, int(label)))
    for split, items in splits.items():
        if {label for _, label in items} != {0, 1}:
            raise ValueError(f"The {split} split must contain both clean and perturbed images.")
    return splits


class DetectorImages(Dataset):
    def __init__(self, items):
        self.items = items
        self.transform = preprocessing()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, label


def build_detector():
    detector = TrafficSignCNN()
    detector.classifier[-1] = nn.Linear(detector.classifier[-1].in_features, 1)
    return detector


def measure(scores, labels, threshold):
    flags = scores > threshold
    positive = labels.bool()
    tp = int((positive & flags).sum())
    fp = int((~positive & flags).sum())
    fn = int((positive & ~flags).sum())
    tn = int((~positive & ~flags).sum())
    _, inverse, counts = torch.unique(scores, sorted=True, return_inverse=True, return_counts=True)
    ranks = counts.cumsum(0) - (counts - 1) / 2
    positives, negatives = tp + fn, fp + tn
    auc = (float(ranks[inverse[positive]].double().sum()) - positives * (positives + 1) / 2)
    return {
        "samples": len(labels), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / len(labels),
        "false_positive_rate": fp / negatives, "recall": tp / positives,
        "precision": tp / (tp + fp) if tp + fp else None,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "roc_auc": auc / (positives * negatives),
    }


def run_batches(model, batches, device, loss_fn, optimizer=None):
    model.train(optimizer is not None)
    scores, labels_out = [], []
    with torch.set_grad_enabled(optimizer is not None):
        for images, labels in batches:
            logits = model(images.to(device)).flatten()
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(logits, labels.float().to(device))
                if not torch.isfinite(loss):
                    raise RuntimeError("Detector training produced a non-finite loss.")
                loss.backward()
                optimizer.step()
            else:
                scores.append(logits.sigmoid().cpu())
                labels_out.append(labels)
    if optimizer is None:
        scores = torch.cat(scores)
        if not torch.isfinite(scores).all():
            raise RuntimeError("Detector evaluation produced non-finite scores.")
        return scores, torch.cat(labels_out)


@torch.inference_mode()
def compare_feature_squeezing(classifier_path, batches, device, target_fpr):
    checkpoint = torch.load(classifier_path, map_location="cpu", weights_only=True)
    if (checkpoint["image_size"], checkpoint["classes"]) != (IMAGE_SIZE, CLASSES):
        raise ValueError("The supplied sign classifier is incompatible with the baseline.")
    model = TrafficSignCNN()
    model.load_state_dict(checkpoint["weights"], strict=True)
    model.eval().to(device)
    results = {}
    for split in ("validation", "test"):
        scores, labels = [], []
        for images, batch_labels in batches[split]:
            batch_scores, _ = score_images(model, images.to(device))
            scores.append(batch_scores.cpu())
            labels.append(batch_labels)
        scores, labels = torch.cat(scores), torch.cat(labels)
        if not torch.isfinite(scores).all():
            raise RuntimeError("Feature Squeezing produced non-finite scores.")
        if split == "validation":
            threshold = calibrate(scores[labels == 0], target_fpr)
        results[split] = measure(scores, labels, threshold)
    return {"classifier_epoch": checkpoint["epoch"], "threshold": threshold, **results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/perturbation-detector"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-fpr", type=float, default=0.05)
    parser.add_argument("--classifier", type=Path, help="Stage 3 checkpoint for a matched baseline.")
    parser.add_argument("--validate-only", action="store_true", help="Check the manifest without training.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 0 <= args.target_fpr < 1:
        parser.error("epochs and batch size must be positive and target FPR must be in [0, 1)")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    splits = read_manifest(args.manifest)
    split_counts = {
        name: {"clean": len(items) - sum(label for _, label in items),
               "perturbed": sum(label for _, label in items)}
        for name, items in splits.items()
    }
    if args.validate_only:
        print(json.dumps(split_counts, indent=2))
        return
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / "detector.pt"
    if destination.exists():
        raise FileExistsError(f"{destination} already exists. Use a fresh output directory.")

    batches = {name: DataLoader(DetectorImages(items), batch_size=args.batch_size,
                                shuffle=name == "train") for name, items in splits.items()}
    positives = sum(label for _, label in splits["train"])
    weight = (len(splits["train"]) - positives) / positives
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=device))
    model = build_detector().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    best = (-1.0, -1.0)
    for epoch in range(1, args.epochs + 1):
        run_batches(model, batches["train"], device, loss_fn, optimizer)
        scores, labels = run_batches(model, batches["validation"], device, loss_fn)
        threshold = calibrate(scores[labels == 0], args.target_fpr)
        validation = measure(scores, labels, threshold)
        score = (validation["recall"], validation["roc_auc"])
        if score > best:
            best = score
            staged = destination.with_suffix(".tmp")
            weights = {name: weight.detach().cpu() for name, weight in model.state_dict().items()}
            torch.save({"weights": weights, "epoch": epoch, "threshold": threshold,
                        "image_size": IMAGE_SIZE, "validation": validation}, staged)
            staged.replace(destination)
        print(f"Epoch {epoch}: validation recall {validation['recall']:.2%}, "
              f"false-positive rate {validation['false_positive_rate']:.2%}.", flush=True)

    checkpoint = torch.load(destination, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["weights"], strict=True)
    test_scores, test_labels = run_batches(model, batches["test"], device, loss_fn)
    report = {
        "seed": args.seed, "epoch": checkpoint["epoch"], "threshold": checkpoint["threshold"],
        "split_counts": split_counts,
        "target_validation_fpr": args.target_fpr, "validation": checkpoint["validation"],
        "test": measure(test_scores, test_labels, checkpoint["threshold"]),
    }
    if args.classifier:
        report["feature_squeezing"] = compare_feature_squeezing(
            args.classifier, batches, device, args.target_fpr,
        )
    write_json(args.output / "detector_report.json", report)
    print(f"Report: {args.output / 'detector_report.json'}")


if __name__ == "__main__":
    main()
