"""Prepare a small long-tailed CIFAR-100 image dataset and preserve its labels."""

import logging
import os
from pathlib import Path

import numpy as np
import torch
from jeanzaydata import fetch_real_data
from jeanzaydata._cifar100_lt import load_cifar100_lt_arrays


DATA_ROOT = Path(os.environ.get("JEANZAY_DATA", Path.home() / "jz_datasets")) / "raw/cifar100_lt"
OUTPUT = Path(os.environ.get("ASSET_DIR", Path(__file__).resolve().parents[1] / ".assets")) / "datasets/cifar100_lt.pt"
IMAGE_SIZE = 32
IMBALANCE_FACTOR = 10
VAL_SIZE = 0.1
TEST_SIZE = 0.1
SEED = 0
LOGGER = logging.getLogger("CIFAR100-LT")


def main() -> None:
    x_train, x_val, x_test, metadata = fetch_real_data(
        "cifar100_lt",
        data_home=DATA_ROOT,
        split="train",
        image_size=IMAGE_SIZE,
        imbalance_factor=IMBALANCE_FACTOR,
        val_size=VAL_SIZE,
        test_size=TEST_SIZE,
        random_state=SEED,
        standardize=False,
        return_metadata=True,
    )
    labels = {
        split: torch.tensor([int(row["class_id"]) for row in metadata["splits"][split]["records"]],
                            dtype=torch.long)
        for split in ("train", "val", "test")
    }
    held_out = [row["source_index"] for split in ("val", "test") for row in metadata["splits"][split]["records"]]
    evaluator_images, evaluator_labels, evaluator_indices, _, _ = load_cifar100_lt_arrays(
        root=DATA_ROOT, split="train", imbalance_factor=1, max_samples=None, seed=SEED)
    evaluator_train = ~np.isin(evaluator_indices, held_out)
    calibration_images, calibration_labels, _, _, _ = load_cifar100_lt_arrays(
        root=DATA_ROOT, split="test", imbalance_factor=1, max_samples=None, seed=SEED)

    def as_uint8(images):
        return torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).contiguous()

    tensors = {"train": x_train.cpu(), "val": x_val.cpu(), "test": x_test.cpu(),
               **{f"{key}_labels": value for key, value in labels.items()},
               "classifier_train": as_uint8(evaluator_images[evaluator_train]),
               "classifier_train_labels": torch.from_numpy(evaluator_labels[evaluator_train].copy()),
               "classifier_calibration": as_uint8(calibration_images),
               "classifier_calibration_labels": torch.from_numpy(calibration_labels.copy())}
    tensors.update({"source": "CIFAR-100 training images, long-tailed by class",
                    "description": f"{IMAGE_SIZE}x{IMAGE_SIZE} RGB, imbalance factor {IMBALANCE_FACTOR}",
                    "classifier_source": "Balanced CIFAR-100 train excluding benchmark validation/test; official CIFAR-100 test for calibration",
                    "class_histograms": {split: metadata["splits"][split]["class_histogram"]
                                         for split in ("train", "val", "test")}})
    if any(len(tensors[split]) != len(labels[split]) for split in labels):
        raise ValueError("CIFAR image and label counts do not match")
    if len(tensors["classifier_train"]) != len(evaluator_images) - len(held_out):
        raise ValueError("Classifier training pool overlaps the benchmark validation or test split")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensors, OUTPUT)
    LOGGER.info("saved=%s | train/val/test=%s | image=%s | imbalance=%g",
                OUTPUT, "/".join(f"{len(tensors[k]):,}" for k in ("train", "val", "test")),
                tuple(x_train.shape[1:]), IMBALANCE_FACTOR)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    main()
