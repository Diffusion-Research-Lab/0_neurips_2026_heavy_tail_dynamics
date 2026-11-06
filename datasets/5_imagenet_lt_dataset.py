"""Prepare ImageNet-LT with disjoint classifier calibration and reporting images."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import json
import logging
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from jeanzaydata._imagenet_lt import (_parse_imagenet_lt_split_file, _resolve_imagenet_lt_annotation,
                                      _resolve_imagenet_lt_image_path, _resolve_imagenet_root)


DATA_ROOT = Path(os.environ.get("JEANZAY_DATA", Path.home() / "jz_datasets")) / "raw/imagenet_lt"
OUTPUT = Path(os.environ.get("ASSET_DIR", Path(__file__).resolve().parents[1] / ".assets")) / "datasets/imagenet_lt_100k.pt"
LOGGER = logging.getLogger("ImageNet-LT")
TRAIN_SIZE = 100_000
CHUNK_SIZE = 1000


def subsample_training(rows: list[dict], train_size: int, seed: int) -> list[dict]:
    if not 1000 <= train_size <= len(rows):
        raise ValueError(f"Training size must be between 1,000 and {len(rows):,}")
    counts = np.bincount([row["class_id"] for row in rows], minlength=1000)
    quotas = counts * (train_size / len(rows))
    selected_counts = np.floor(quotas).astype(int)
    if (selected_counts == 0).any():
        raise ValueError("Training budget is too small to preserve every class proportionally")
    remainder = train_size - int(selected_counts.sum())
    order = np.argsort(-(quotas - selected_counts), kind="stable")
    selected_counts[order[:remainder]] += 1
    by_class = [[] for _ in range(1000)]
    for row in rows:
        by_class[row["class_id"]].append(row)
    generator = np.random.default_rng(seed)
    return [group[index] for group, count in zip(by_class, selected_counts)
            for index in generator.choice(len(group), int(count), replace=False)]


def prepare_records(data_root: Path, seed: int = 0, train_size: int = TRAIN_SIZE) -> tuple[dict, list[str]]:
    records = {
        split: _parse_imagenet_lt_split_file(_resolve_imagenet_lt_annotation(
            data_home=data_root, split=split, annotation_path=None))
        for split in ("train", "val", "test")
    }
    wnids = {}
    seen = set()
    for split_records in records.values():
        for record in split_records:
            path, label, wnid = record["relative_path"], record["class_id"], record["wnid"]
            if path in seen:
                raise ValueError(f"Repeated ImageNet image across annotations: {path}")
            seen.add(path)
            if label in wnids and wnids[label] != wnid:
                raise ValueError(f"Inconsistent ImageNet synset for class {label}")
            wnids[label] = wnid
    if sorted(wnids) != list(range(1000)) or len(set(wnids.values())) != 1000:
        raise ValueError("ImageNet-LT must provide a one-to-one mapping of 1,000 labels to synsets")
    records["train"] = subsample_training(records["train"], train_size, seed)
    for split, expected_count in (("val", 20), ("test", 50)):
        labels = torch.tensor([row["class_id"] for row in records[split]])
        if not bool((torch.bincount(labels, minlength=1000) == expected_count).all()):
            raise ValueError(f"Official ImageNet-LT {split} must contain {expected_count} images per class")

    # Original ImageNet validation images were not used to train the pretrained evaluator.
    official_test = records.pop("test")
    records.update({"classifier_calibration": [], "classifier_validation": [], "test": []})
    by_class = [[] for _ in range(1000)]
    for row in official_test:
        by_class[row["class_id"]].append(row)
    generator = torch.Generator().manual_seed(seed)
    for rows in by_class:
        indices = torch.randperm(len(rows), generator=generator).tolist()
        for split, selected in (("classifier_calibration", indices[:12]),
                                ("classifier_validation", indices[12:25]), ("test", indices[25:])):
            records[split].extend(rows[index] for index in selected)
    for split_index, (split, rows) in enumerate(records.items()):
        generator = torch.Generator().manual_seed(seed + 1000 + split_index)
        order = torch.randperm(len(rows), generator=generator).tolist()
        records[split] = [rows[index] for index in order]
    return records, [wnids[label] for label in range(1000)]


def read_image(row: dict, image_root: Path, image_size: int) -> np.ndarray:
    path = _resolve_imagenet_lt_image_path(row, image_root)
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.size != (image_size, image_size):
            image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.uint8).transpose(2, 0, 1).copy()


def duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def build_dataset(data_root: Path, image_root: Path | None, output: Path, image_size: int = 64, seed: int = 0,
                  train_size: int = TRAIN_SIZE, workers: int = 4, force: bool = False, benchmark: int = 0) -> None:
    if workers < 1 or benchmark < 0:
        raise ValueError("Workers must be positive and benchmark size nonnegative")
    LOGGER.info("reading annotations | train budget=%s | workers=%d", f"{train_size:,}", workers)
    records, wnids = prepare_records(data_root, seed, train_size)
    image_root = _resolve_imagenet_root(data_home=data_root, imagenet_root=image_root)
    paths = {split: [row["relative_path"] for row in rows] for split, rows in records.items()}
    labels = {split: torch.tensor([row["class_id"] for row in rows], dtype=torch.long) for split, rows in records.items()}
    identity = {"version": 2, "image_root": str(image_root.resolve()), "image_size": image_size, "seed": seed,
                "paths": paths, "labels": {split: value.tolist() for split, value in labels.items()}, "wnids": wnids}
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    total = sum(map(len, records.values()))
    LOGGER.info("plan | %s | total=%s | uint8 pixels=%.2f GB",
                " | ".join(f"{key}={len(rows):,}" for key, rows in records.items()), f"{total:,}",
                total * 3 * image_size ** 2 / 1e9)
    if output.is_file() and not force and not benchmark:
        cached = torch.load(output, map_location="cpu", weights_only=True, mmap=True)
        if cached.get("preprocessing_signature") == signature:
            LOGGER.info("reuse complete dataset | %s", output)
            return
        LOGGER.info("existing dataset has different settings; rebuilding with separate chunk identities")
    reader = partial(read_image, image_root=image_root, image_size=image_size)
    started = time.perf_counter()
    if benchmark:
        rows = [row for group in records.values() for row in group][:benchmark]
        LOGGER.info("benchmark | decoding %s images; no dataset/cache writes", f"{len(rows):,}")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(rows), CHUNK_SIZE):
                for _ in pool.map(reader, rows[start:start + CHUNK_SIZE]):
                    pass
        elapsed = time.perf_counter() - started
        LOGGER.info("benchmark | %.1f images/s | elapsed=%s | projected full decode=%s (excludes saving)",
                    len(rows) / elapsed, duration(elapsed), duration(total * elapsed / len(rows)))
        return
    cache_dir = output.with_suffix(".cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    done, reused, last_log = 0, 0, started

    def log_progress(split: str, split_done: int, split_total: int) -> None:
        nonlocal last_log
        now = time.perf_counter()
        if done == 1 or done % 1000 == 0 or now - last_log >= 30:
            rate = done / (now - started)
            LOGGER.info("%s %s/%s | overall %s/%s | %.1f images/s | elapsed=%s | ETA=%s | reused=%s",
                        split, f"{split_done:,}", f"{split_total:,}", f"{done:,}", f"{total:,}", rate,
                        duration(now - started), duration((total - done) / rate), f"{reused:,}")
            last_log = now

    payload = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for split, rows in records.items():
            LOGGER.info("start split | %s | images=%s", split, f"{len(rows):,}")
            images = torch.empty((len(rows), 3, image_size, image_size), dtype=torch.uint8)
            pixels = images.numpy()
            for start in range(0, len(rows), CHUNK_SIZE):
                end = min(start + CHUNK_SIZE, len(rows))
                cache_path = cache_dir / f"{signature[:16]}_{split}_{start:06d}.pt"
                if cache_path.is_file() and not force:
                    chunk = torch.load(cache_path, map_location="cpu", weights_only=True, mmap=True)
                    if chunk.dtype != torch.uint8 or chunk.shape != images[start:end].shape:
                        raise ValueError(f"Invalid cached chunk; rerun with --force: {cache_path}")
                    pixels[start:end] = chunk.numpy()
                    done += end - start
                    reused += end - start
                    log_progress(split, end, len(rows))
                else:
                    for index, array in enumerate(pool.map(reader, rows[start:end]), start=start):
                        pixels[index] = array
                        done += 1
                        log_progress(split, index + 1, len(rows))
                    temporary = cache_path.with_suffix(".partial.pt")
                    torch.save(images[start:end].clone(), temporary)
                    temporary.replace(cache_path)
            payload[split] = images
            payload[f"{split}_labels"] = labels[split]
            LOGGER.info("finished split | %s | overall %s/%s | reused=%s | elapsed=%s",
                        split, f"{done:,}", f"{total:,}", f"{reused:,}", duration(time.perf_counter() - started))
    payload.update({
        "source": "ImageNet-LT official annotations",
        "description": f"{image_size}x{image_size} RGB, proportional seeded subset of ImageNet-LT training images",
        "train_selection": {"method": "proportional_largest_remainder", "budget": train_size, "seed": seed},
        "preprocessing_signature": signature,
        "class_wnids": wnids,
        "image_size": image_size,
        "seed": seed,
        "split_paths": paths,
        "class_histograms": {split: torch.bincount(payload[f"{split}_labels"], minlength=1000)
                             for split in records},
        "classifier_source": "Frozen ImageNet ResNet-50; LT validation for support; original ImageNet validation split per class into 12 calibration, 13 audit, and 25 reporting images",
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".partial.pt")
    LOGGER.info("saving combined dataset | %s | chunk cache retained for restart", output)
    torch.save(payload, temporary)
    temporary.replace(output)
    LOGGER.info("saved=%s | train/val/test=%s", output, "/".join(f"{len(payload[k]):,}" for k in ("train", "val", "test")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--train-size", type=int, default=TRAIN_SIZE)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true", help="Ignore the completed dataset and decoded chunk caches.")
    parser.add_argument("--benchmark", type=int, default=0, metavar="N", help="Time N images without writing a dataset.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S", force=True)
    torch.set_num_threads(1)
    build_dataset(args.data_root, args.image_root, args.output, train_size=args.train_size,
                  workers=args.workers, force=args.force, benchmark=args.benchmark)
