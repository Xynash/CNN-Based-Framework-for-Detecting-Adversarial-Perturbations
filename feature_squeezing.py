"""Calibrate Feature Squeezing on clean GTSRB validation images."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import GTSRB

from train_gtsrb import (
    CLASSES, IMAGE_SIZE, TEST_COUNT, TRAIN_COUNT, TrafficSignCNN,
    preprocessing, track_split, write_json,
)

BITS = 5
WINDOW = 3


def squeeze(images):
    levels = 2**BITS - 1
    pixels = (images + 1) / 2
    reduced = (pixels * levels).round() / levels
    padded = F.pad(pixels, (1, 1, 1, 1), mode="replicate")
    windows = padded.unfold(2, WINDOW, 1).unfold(3, WINDOW, 1)
    smoothed = windows.flatten(-2).median(dim=-1).values
    return reduced * 2 - 1, smoothed * 2 - 1


def score_images(model, images):
    reduced, smoothed = squeeze(images)
    original = model(images).softmax(dim=1)
    reduced_predictions = model(reduced).softmax(dim=1)
    smoothed_predictions = model(smoothed).softmax(dim=1)
    scores = torch.maximum(
        (original - reduced_predictions).abs().sum(dim=1),
        (original - smoothed_predictions).abs().sum(dim=1),
    )
    return scores, original.argmax(dim=1)


@torch.inference_mode()
def score_dataset(model, dataset, device, batch_size, label):
    batches = DataLoader(dataset, batch_size=batch_size)
    scores, correct = [], []
    for index, (images, labels) in enumerate(batches, 1):
        batch_scores, predictions = score_images(model, images.to(device))
        scores.append(batch_scores.cpu())
        correct.append(predictions.cpu() == labels)
        if index == 1 or index == len(batches) or index % 50 == 0:
            print(f"{label}: {index}/{len(batches)} batches", flush=True)
    scores = torch.cat(scores)
    if not torch.isfinite(scores).all():
        raise RuntimeError(f"{label} produced non-finite scores.")
    return scores, torch.cat(correct)


def calibrate(scores, target_fpr):
    permitted_flags = math.floor(len(scores) * target_fpr)
    return float(torch.sort(scores).values[len(scores) - permitted_flags - 1])


def summarize(scores, correct, threshold):
    flagged = scores > threshold
    accepted = ~flagged
    mistakes = ~correct
    size = len(scores)
    accepted_count = int(accepted.sum())
    accepted_errors = int((accepted & mistakes).sum())
    flags = int(flagged.sum())
    return {
        "samples": size,
        "flags": flags,
        "false_positive_rate": flags / size,
        "classifier_correct": int(correct.sum()),
        "classifier_accuracy": int(correct.sum()) / size,
        "accepted_samples": accepted_count,
        "coverage": accepted_count / size,
        "accepted_errors": accepted_errors,
        "accepted_error_rate": accepted_errors / size,
        "error_among_accepted": accepted_errors / accepted_count if accepted_count else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--baseline", type=Path, default=Path("checkpoints/gtsrb-baseline"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/feature-squeezing"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--target-fpr", type=float, default=0.05)
    args = parser.parse_args()
    if not 0 <= args.target_fpr < 1 or args.batch_size < 1:
        parser.error("target false-positive rate must be in [0, 1) and batch size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "clean_report.json"
    if report_path.exists():
        raise FileExistsError(f"{report_path} exists. Use a new --output directory.")

    history = json.loads((args.baseline / "training.json").read_text(encoding="utf-8"))
    baseline_test = json.loads((args.baseline / "test.json").read_text(encoding="utf-8"))
    path = args.baseline / "classifier.pt"
    with path.open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint["classes"], checkpoint["image_size"]) != (CLASSES, IMAGE_SIZE):
        raise ValueError("The checkpoint has incompatible model metadata.")
    if checkpoint["epoch"] != history["selected_epoch"] or checkpoint["epoch"] != baseline_test["selected_epoch"]:
        raise ValueError("The checkpoint and Stage 3 reports disagree on the selected epoch.")
    model = TrafficSignCNN()
    model.load_state_dict(checkpoint["weights"], strict=True)
    model.eval().to(device)

    training = GTSRB(args.data, split="train", transform=preprocessing())
    testing = GTSRB(args.data, split="test", transform=preprocessing())
    if len(training) != TRAIN_COUNT or len(testing) != TEST_COUNT:
        raise ValueError("The GTSRB partitions do not match the Stage 3 run.")
    _, validation_indices, tracks = track_split(training._samples, history["seed"])
    if tracks != history["validation_tracks"] or len(validation_indices) != history["validation_samples"]:
        raise ValueError("Calibration tracks do not match the Stage 3 validation split.")

    validation_scores, validation_correct = score_dataset(
        model, Subset(training, validation_indices), device, args.batch_size, "Validation",
    )
    threshold = calibrate(validation_scores, args.target_fpr)
    validation = summarize(validation_scores, validation_correct, threshold)
    test_scores, test_correct = score_dataset(model, testing, device, args.batch_size, "Official clean test")
    test = summarize(test_scores, test_correct, threshold)
    if test["classifier_correct"] != baseline_test["correct"]:
        raise RuntimeError("Clean classifier predictions do not reproduce the Stage 3 accuracy count.")
    report = {
        "method": "Feature Squeezing", "clean_images_only": True,
        "checkpoint_sha256": checkpoint_hash, "checkpoint_epoch": checkpoint["epoch"],
        "bit_depth": BITS, "median_window": WINDOW, "target_validation_fpr": args.target_fpr,
        "threshold": threshold, "flag_rule": "score > threshold",
        "validation": validation, "test": test,
    }
    write_json(report_path, report)
    print(f"Validation false-positive rate: {validation['false_positive_rate']:.2%}.")
    print(f"Clean test false-positive rate: {test['false_positive_rate']:.2%} "
          f"({test['flags']}/{test['samples']}).")
    print(f"Clean test accepted errors: {test['accepted_errors']}/{test['samples']}.")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
