"""Train and verify a clean GTSRB classifier."""
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import GTSRB

CLASSES = 43
IMAGE_SIZE = 48
# Torchvision downloads GTSRB-Training_fixed.zip, the initial official release.
TRAIN_COUNT = 26640
TEST_COUNT = 12630


class TrafficSignCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for inputs, outputs in [(3, 32), (32, 64), (64, 96)]:
            layers.extend([
                nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
                nn.BatchNorm2d(outputs), nn.ReLU(),
                nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
                nn.BatchNorm2d(outputs), nn.ReLU(),
                nn.MaxPool2d(2),
            ])
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(), nn.Dropout(0.2),
            nn.Linear(96 * 3 * 3, CLASSES),
        )

    def forward(self, images):
        return self.classifier(self.features(images))


def preprocessing(training=False):
    steps = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    if training:
        steps.extend([
            transforms.RandomAffine(8, translate=(0.06, 0.06), scale=(0.9, 1.1),
                                    interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ])
    steps.extend([transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
    return transforms.Compose(steps)


def track_split(samples, seed):
    """Split each class by physical sign track, using official training filenames."""
    classes = defaultdict(lambda: defaultdict(list))
    for i, (filename, label) in enumerate(samples):
        path = Path(filename)
        parts = path.stem.split("_")
        if len(parts) != 2 or not all(part.isdecimal() for part in parts):
            raise ValueError(f"Unexpected GTSRB training filename: {path.name}")
        if int(path.parent.name) != label:
            raise ValueError(f"Class directory and label disagree: {path}")
        classes[label][parts[0]].append(i)

    if set(classes) != set(range(CLASSES)):
        raise ValueError("Expected every GTSRB class in the official training data.")

    rng = random.Random(seed)
    train_indices, val_indices, validation_tracks = [], [], []
    for label, tracks in sorted(classes.items()):
        keys = sorted(tracks)
        if len(keys) < 2:
            raise ValueError(f"Class {label} needs at least two tracks.")
        rng.shuffle(keys)
        count = max(1, round(len(keys) * 0.15))
        for track in keys[:count]:
            val_indices.extend(tracks[track])
            validation_tracks.append([label, track])
        for track in keys[count:]:
            train_indices.extend(tracks[track])

    if len(set(train_indices + val_indices)) != len(samples):
        raise RuntimeError("Split coverage or exclusivity check failed.")
    return sorted(train_indices), sorted(val_indices), sorted(validation_tracks)


def loader(dataset, args, shuffle=False):
    return DataLoader(
        dataset, batch_size=args.batch_size, shuffle=shuffle,
        num_workers=args.workers, persistent_workers=args.workers > 0,
    )


def run_epoch(model, batches, device, optimizer=None, scaler=None):
    model.train(optimizer is not None)
    loss_fn = nn.CrossEntropyLoss()
    totals = torch.zeros(2, device=device)
    size = 0
    use_amp = device.type == "cuda"
    with torch.set_grad_enabled(optimizer is not None):
        for batch_number, (images, labels) in enumerate(batches, 1):
            images = images.to(device, non_blocking=use_amp)
            labels = labels.to(device, non_blocking=use_amp)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp and optimizer is not None):
                logits = model(images)
                loss = loss_fn(logits, labels)
            if optimizer is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            totals[0] += loss.detach() * labels.size(0)
            totals[1] += (logits.argmax(1) == labels).sum()
            size += labels.size(0)
            if optimizer is not None and batch_number in {1, len(batches) // 2}:
                print(f"  Training batch {batch_number}/{len(batches)}", flush=True)
    loss_sum, correct = totals.tolist()
    if not math.isfinite(loss_sum):
        raise RuntimeError("Training or evaluation produced a non-finite loss.")
    return {"loss": loss_sum / size, "correct": int(correct), "samples": size,
            "accuracy": correct / size}


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def train(args, device):
    torch.manual_seed(args.seed)
    training = GTSRB(args.data, split="train", transform=preprocessing(True), download=True)
    validation = GTSRB(args.data, split="train", transform=preprocessing())
    if len(training) != TRAIN_COUNT or training._samples != validation._samples:
        raise RuntimeError("Unexpected GTSRB training count or ordering.")
    train_ids, val_ids, tracks = track_split(training._samples, args.seed)
    print(f"Device: {device}. Train: {len(train_ids)}. Validation: {len(val_ids)}.", flush=True)
    train_batches = loader(Subset(training, train_ids), args, shuffle=True)
    val_batches = loader(Subset(validation, val_ids), args)

    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output / "classifier.pt"
    if checkpoint_path.exists():
        raise FileExistsError(f"{checkpoint_path} already exists. Use a new --output folder.")
    model = TrafficSignCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    report = {"seed": args.seed, "torch": str(torch.__version__), "device": str(device),
              "training_archive": "GTSRB-Training_fixed.zip",
              "batch_size": args.batch_size, "workers": args.workers,
              "training_samples": len(train_ids), "validation_samples": len(val_ids),
              "validation_tracks": tracks, "epochs": []}
    best = (-1.0, float("-inf"))
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_batches, device, optimizer, scaler)
        val_metrics = run_epoch(model, val_batches, device)
        schedule.step()
        score = (val_metrics["accuracy"], -val_metrics["loss"])
        if score > best:
            best = score
            report["selected_epoch"] = epoch
            weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
            temporary = checkpoint_path.with_suffix(".tmp")
            torch.save({"weights": weights, "epoch": epoch, "image_size": IMAGE_SIZE,
                        "classes": CLASSES}, temporary)
            temporary.replace(checkpoint_path)
        report["epochs"].append({"epoch": epoch, "train": train_metrics, "validation": val_metrics})
        write_json(args.output / "training.json", report)
        print(f"Epoch {epoch:02d}/{args.epochs}  "
              f"train {train_metrics['accuracy']:.2%}  validation {val_metrics['accuracy']:.2%}", flush=True)


def evaluate(args, device, full_test):
    checkpoint = torch.load(args.output / "classifier.pt", map_location="cpu", weights_only=True)
    if (checkpoint["classes"], checkpoint["image_size"]) != (CLASSES, IMAGE_SIZE):
        raise ValueError("The saved classifier does not match the expected preprocessing or labels.")
    model = TrafficSignCNN()
    model.load_state_dict(checkpoint["weights"], strict=True)
    model.eval()
    with torch.inference_mode():
        probe = model(torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE))
        if probe.shape != (1, CLASSES) or not torch.isfinite(probe).all():
            raise RuntimeError("CPU checkpoint reload failed the inference check.")
    print(f"CPU reload verified for epoch {checkpoint['epoch']}.", flush=True)
    if not full_test:
        return

    test = GTSRB(args.data, split="test", transform=preprocessing(), download=True)
    if len(test) != TEST_COUNT:
        raise RuntimeError(f"Expected {TEST_COUNT} official test images, found {len(test)}.")
    results = run_epoch(model.to(device), loader(test, args), device)
    write_json(args.output / "test.json", {"selected_epoch": checkpoint["epoch"], **results})
    print(f"Official test accuracy: {results['accuracy']:.2%} "
          f"({results['correct']}/{results['samples']}).", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "verify", "evaluate"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/gtsrb-baseline"))
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("epochs and batch size must be positive and workers must be non-negative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but PyTorch cannot access a GPU.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if args.action == "train":
        train(args, device)
    else:
        evaluate(args, device, full_test=args.action == "evaluate")


if __name__ == "__main__":
    main()
