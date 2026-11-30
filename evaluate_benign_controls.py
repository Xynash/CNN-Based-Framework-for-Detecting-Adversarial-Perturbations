"""Measure false alarms under ordinary image changes at a frozen threshold."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision.datasets import GTSRB
from torchvision.transforms.functional import gaussian_blur

from feature_squeezing import BITS, WINDOW, score_dataset, summarize
from train_gtsrb import CLASSES, IMAGE_SIZE, TEST_COUNT, TrafficSignCNN, preprocessing, write_json


def dim_image(tensor):
    """Reduce pixel intensity by 20 percent before restoring model normalization."""
    return (tensor + 1) * 0.8 - 1


def blur_image(tensor):
    """Apply a mild Gaussian blur to the resized classifier input."""
    return gaussian_blur(tensor, kernel_size=[3, 3], sigma=[0.8, 0.8])


class BenignImages(Dataset):
    def __init__(self, clean, variation):
        self.clean = clean
        self.variation = variation

    def __len__(self):
        return len(self.clean)

    def __getitem__(self, index):
        image, label = self.clean[index]
        return self.variation(image), label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--classifier", type=Path, default=Path("checkpoints/gtsrb-baseline/classifier.pt"))
    parser.add_argument("--calibration", type=Path, default=Path("checkpoints/feature-squeezing/clean_report.json"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/feature-squeezing/benign_report.json"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    if args.output.exists():
        raise FileExistsError(f"{args.output} exists. Use a new output path.")
    device = torch.device(args.device)
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    with args.classifier.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != calibration["checkpoint_sha256"]:
        raise ValueError("This calibration was made with a different classifier checkpoint.")
    if (calibration["bit_depth"], calibration["median_window"]) != (BITS, WINDOW):
        raise ValueError("This calibration was made with different squeezing settings.")
    if calibration["test"]["samples"] != TEST_COUNT:
        raise ValueError("The calibration report does not contain the full official clean test cohort.")
    checkpoint = torch.load(args.classifier, map_location="cpu", weights_only=True)
    if (checkpoint["classes"], checkpoint["image_size"]) != (CLASSES, IMAGE_SIZE):
        raise ValueError("Classifier checkpoint metadata does not match this evaluator.")
    model = TrafficSignCNN()
    model.load_state_dict(checkpoint["weights"], strict=True)
    model.eval().to(device)
    clean = GTSRB(args.data, split="test", transform=preprocessing())
    if len(clean) != TEST_COUNT:
        raise ValueError("The official GTSRB test split is incomplete.")

    threshold = calibration["threshold"]
    results = {}
    for label, fn in [("brightness_reduced_20_percent", dim_image), ("gaussian_blur_3x3", blur_image)]:
        scores, correct = score_dataset(model, BenignImages(clean, fn), device, args.batch_size, label)
        results[label] = summarize(scores, correct, threshold)
        summary = results[label]
        print(f"{label}: {summary['false_positive_rate']:.2%} false alarms "
              f"({summary['flags']}/{summary['samples']}).", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {
        "method": "Feature Squeezing", "checkpoint_sha256": digest, "threshold": threshold,
        "cohort": "Official GTSRB test crops with deterministic benign image variations",
        "clean_reference": calibration["test"], "benign_variations": results,
    })
    print(f"Report: {args.output}", flush=True)


if __name__ == "__main__":
    main()
