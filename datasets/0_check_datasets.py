import argparse
import logging
import os
from pathlib import Path

import numpy as np
import torch


ROOT = Path(os.environ.get("ASSET_DIR", Path(__file__).resolve().parents[1] / ".assets")) / "datasets"
HRRR_COUNTS = {"train": 20_000, "val": 1_000}
HRRR_DIM = 150
HOUR_NS = 3_600_000_000_000
START_NS = int(np.datetime64("2014-10-06T00", "ns").astype(np.int64))
END_NS = int(np.datetime64("2026-09-30T23", "ns").astype(np.int64))
logger = logging.getLogger(__name__)


def check_matrix(name, x, shape, *, positive=False):
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or tuple(x.shape) != shape:
        return [f"{name}: expected tensor of shape {shape}"]
    if not x.is_floating_point():
        return [f"{name}: expected floating-point values"]
    errors = []
    if not bool(torch.isfinite(x).all()):
        errors.append(f"{name}: nonfinite values")
    if bool((x < 0).any()) or (positive and bool((x == 0).any())):
        errors.append(f"{name}: invalid negative or zero values")
    if bool((x.var(dim=0) == 0).any()):
        errors.append(f"{name}: at least one constant dimension")
    logger.info("%s | shape=%s | min=%.3g max=%.3g", name, tuple(x.shape), x.min(), x.max())
    return errors


def check_hrrr(region, data):
    errors = []
    cities = data.get("cities")
    coordinates = data.get("city_lat_lon")
    grid = data.get("city_grid_xy")
    times_by_split = data.get("hour_time_ns")
    if data.get("region") != region or data.get("source") != "noaa-hrrr-analysis" or data.get("units") != "mm / hour":
        errors.append(f"HRRR-{region}: wrong source, region, or units")
    if not isinstance(cities, list) or len(cities) != HRRR_DIM or len(set(cities)) != HRRR_DIM:
        return errors + [f"HRRR-{region}: expected {HRRR_DIM} distinct fixed cities"]
    if not isinstance(coordinates, torch.Tensor) or coordinates.shape != (HRRR_DIM, 2) or not bool(torch.isfinite(coordinates).all()):
        return errors + [f"HRRR-{region}: invalid city coordinates"]
    if not isinstance(grid, torch.Tensor) or grid.shape != (HRRR_DIM, 2) or len(torch.unique(grid, dim=0)) != HRRR_DIM:
        return errors + [f"HRRR-{region}: invalid or repeated HRRR grid cells"]
    if not isinstance(times_by_split, dict):
        return errors + [f"HRRR-{region}: missing hourly time metadata"]
    if region == "east" and bool((coordinates[:, 1] <= -100).any()):
        errors.append("HRRR-east: western city present")
    if region == "west" and bool((coordinates[:, 1] >= -100).any()):
        errors.append("HRRR-west: eastern city present")
    complete, zero, nonzero = (data.get(key) for key in ("complete_hours", "zero_hours", "nonzero_hours"))
    if data.get("conditioning") != "at_least_one_city_positive":
        errors.append(f"HRRR-{region}: missing nonzero-hour conditioning")
    if not all(isinstance(count, int) for count in (complete, zero, nonzero)):
        return errors + [f"HRRR-{region}: missing complete/zero/nonzero hour counts"]
    if zero < 0 or nonzero <= sum(HRRR_COUNTS.values()) or complete != zero + nonzero:
        return errors + [f"HRRR-{region}: inconsistent complete/zero/nonzero hour counts"]
    counts = {**HRRR_COUNTS, "test": nonzero - sum(HRRR_COUNTS.values())}

    all_times = []
    for split, size in counts.items():
        x = data.get(split)
        errors += check_matrix(f"HRRR-{region} {split}", x, (size, HRRR_DIM))
        times = times_by_split.get(split)
        if not isinstance(times, torch.Tensor) or times.shape != (size,) or times.dtype != torch.int64:
            errors.append(f"HRRR-{region} {split}: invalid hour timestamps")
            continue
        if bool(((times < START_NS) | (times > END_NS) | (times % HOUR_NS != 0)).any()):
            errors.append(f"HRRR-{region} {split}: timestamp outside source period or off the hourly grid")
        all_times.append(times)
        if isinstance(x, torch.Tensor) and tuple(x.shape) == (size, HRRR_DIM):
            if bool((x == 0).all(dim=1).any()):
                errors.append(f"HRRR-{region} {split}: all-zero precipitation vector remains")
            wet = (x > 0).float().mean(dim=0)
            logger.info("HRRR-%s %s | wet-hour fraction per city min/median/max=%.3f/%.3f/%.3f",
                        region, split, wet.min(), wet.median(), wet.max())
    if len(all_times) == 3:
        timestamps = torch.cat(all_times)
        if len(torch.unique(timestamps)) != len(timestamps):
            errors.append(f"HRRR-{region}: repeated hour across train/val/test")
    if isinstance(data.get("test"), torch.Tensor) and tuple(data["test"].shape) == (counts["test"], HRRR_DIM):
        log_tail(f"HRRR-{region} test radius", data["test"].norm(dim=1))
    return errors


def log_tail(name, values):
    positive = values[torch.isfinite(values) & (values > 0)]
    if len(positive) < 1_000:
        logger.warning("%s | fewer than 1,000 positive observations", name)
        return
    q99, q999 = torch.quantile(positive, torch.tensor([0.99, 0.999]))
    excess = torch.log(positive[positive > q99] / q99)
    alpha = 1 / excess.mean() if q99 > 0 and len(excess) and excess.mean() > 0 else float("nan")
    logger.info("%s | positive-tail q99.9/q99=%.2f | Hill alpha=%.2f [exploratory]", name, q999 / q99, alpha)


def check_cifar(data):
    errors = []
    for split in ("train", "val", "test"):
        images = data.get(split)
        labels = data.get(f"{split}_labels")
        if not isinstance(images, torch.Tensor) or images.ndim != 4 or tuple(images.shape[1:]) != (3, 32, 32):
            errors.append(f"CIFAR {split}: expected images shaped (N, 3, 32, 32)")
            continue
        if not bool(torch.isfinite(images).all()) or bool(((images < 0) | (images > 1)).any()):
            errors.append(f"CIFAR {split}: images must be finite and in [0, 1]")
        if not isinstance(labels, torch.Tensor) or labels.shape != (len(images),) or labels.dtype != torch.long:
            errors.append(f"CIFAR {split}: image/label counts or label dtype are invalid")
        elif bool(((labels < 0) | (labels >= 100)).any()):
            errors.append(f"CIFAR {split}: labels must be in [0, 99]")
        else:
            counts = torch.bincount(labels, minlength=100)
            logger.info("CIFAR %s | images=%s | classes=%d/100 | min/median/max=%d/%d/%d",
                        split, tuple(images.shape), int((counts > 0).sum()), int(counts.min()),
                        int(counts.median()), int(counts.max()))
    for split in ("classifier_train", "classifier_calibration"):
        images, labels = data.get(split), data.get(f"{split}_labels")
        if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[1:] != (3, 32, 32) or images.dtype != torch.uint8:
            errors.append(f"CIFAR {split}: expected uint8 images shaped (N, 3, 32, 32)")
        elif not isinstance(labels, torch.Tensor) or labels.shape != (len(images),) or labels.dtype != torch.long:
            errors.append(f"CIFAR {split}: image/label counts or label dtype are invalid")
        elif int((torch.bincount(labels, minlength=100) > 0).sum()) != 100:
            errors.append(f"CIFAR {split}: not all 100 classes are represented")
        else:
            logger.info("CIFAR %s | images=%s | classes=100/100", split, tuple(images.shape))
    if data.get("source") != "CIFAR-100 training images, long-tailed by class":
        errors.append("CIFAR: missing source description")
    return errors


def check_imagenet(data):
    errors = []
    wnids = data.get("class_wnids", [])
    if len(wnids) != 1000 or len(set(wnids)) != 1000:
        errors.append("ImageNet: expected 1,000 distinct synsets in label order")
    if data.get("source") != "ImageNet-LT official annotations" or data.get("image_size") != 64:
        errors.append("ImageNet: wrong source or resolution")
    expected = {"train": 100000, "val": 20000, "classifier_calibration": 12000,
                "classifier_validation": 13000, "test": 25000}
    seen = set()
    for split, size in expected.items():
        images, labels = data.get(split), data.get(f"{split}_labels")
        if not isinstance(images, torch.Tensor) or images.shape != (size, 3, 64, 64) or images.dtype != torch.uint8:
            errors.append(f"ImageNet {split}: expected uint8 images shaped ({size}, 3, 64, 64)")
        valid_labels = isinstance(labels, torch.Tensor) and labels.shape == (size,) and labels.dtype == torch.long
        valid_labels = valid_labels and not bool(((labels < 0) | (labels >= 1000)).any())
        if not valid_labels:
            errors.append(f"ImageNet {split}: invalid class labels")
        else:
            counts = torch.bincount(labels, minlength=1000)
            if split == "train":
                if int(counts.min()) != 4 or int(counts.max()) != 1105:
                    errors.append("ImageNet train: expected proportional 100k subset, class counts ranging from 4 to 1,105")
            elif not bool((counts == size // 1000).all()):
                errors.append(f"ImageNet {split}: expected {size // 1000} images per class")
            logger.info("ImageNet %s | images=%d | classes=%d/1000 | min/max=%d/%d",
                        split, size, int((counts > 0).sum()), int(counts.min()), int(counts.max()))
        paths = data.get("split_paths", {}).get(split, [])
        unique = set(paths)
        if len(paths) != size or len(unique) != size or seen.intersection(unique):
            errors.append(f"ImageNet {split}: missing, repeated, or overlapping image paths")
        if valid_labels and len(paths) == size and len(wnids) == 1000:
            if any(Path(path).parent.name != wnids[label] for path, label in zip(paths, labels.tolist())):
                errors.append(f"ImageNet {split}: paths do not match the recorded class synsets")
        seen.update(unique)
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check the datasets used by this benchmark.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--datasets", nargs="+", choices=("HRRR-east", "HRRR-west", "Fire", "CIFAR", "ImageNet"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    errors = []
    datasets = (("HRRR-east", "hrrr_east_hourly_precip_150d_nonzero.pt"),
                ("HRRR-west", "hrrr_west_hourly_precip_150d_nonzero.pt"),
                ("Fire", "us_wildfire_size.pt"),
                ("CIFAR", "cifar100_lt.pt"), ("ImageNet", "imagenet_lt_100k.pt"))
    for name, filename in datasets:
        if args.datasets is not None and name not in args.datasets:
            continue
        path = args.root / filename
        try:
            data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        except (OSError, RuntimeError, ValueError) as exc:
            logger.error("%s | cannot load %s: %s", name, path, exc)
            errors.append(f"{name}: missing or invalid file")
            continue
        if not isinstance(data, dict):
            errors.append(f"{name}: expected a dictionary payload")
            continue
        previous = len(errors)
        if name.startswith("HRRR"):
            errors += check_hrrr(name.split("-")[1], data)
        elif name == "CIFAR":
            errors += check_cifar(data)
        elif name == "ImageNet":
            errors += check_imagenet(data)
        else:
            if data.get("columns") != ["fire_size"] or data.get("units") != "acres":
                errors.append("Fire: expected positive fire size in acres")
            for split, size in (("train", 25_000), ("val", 1_000), ("test", 1_000_000)):
                errors += check_matrix(f"Fire {split}", data.get(split), (size, 1), positive=True)
            if isinstance(data.get("test"), torch.Tensor):
                log_tail("Fire test area", data["test"][:, 0])
        logger.info("%s | %s", name, "PASS" if len(errors) == previous else "FAIL")
    if errors:
        logger.error("HEALTH CHECK FAILED | %s", "; ".join(errors))
        raise SystemExit(1)
    logger.info("HEALTH CHECK PASSED")
