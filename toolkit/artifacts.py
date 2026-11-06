"""Record dataset identity, software provenance, and sample previews."""

from datetime import datetime, timezone
import hashlib
import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path
import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.ticker import FormatStrFormatter, NullFormatter


DATASET_PROVENANCE = {
    "alpha_stable": {
        "origin": "Synthetic isotropic alpha-stable samples",
        "generator": "gendynamics.datasets.fetch_synthetic_data('alpha_stable')",
        "preparation": "Sample the configured distribution, then make a seeded random train/validation/test split.",
    },
    "unbalanced_highdim_alpha_stable_mixture": {
        "origin": "Synthetic unbalanced high-dimensional alpha-stable mixture",
        "generator": "gendynamics.datasets.fetch_synthetic_data('unbalanced_highdim_alpha_stable_mixture')",
        "preparation": "Sample the configured mixture, then make a seeded random train/validation/test split.",
    },
    "hrrr_east_hourly_precip": {
        "origin": "NOAA HRRR analysis, distributed by dynamical.org",
        "source_url": "https://dynamical.org/catalog/noaa-hrrr-analysis/",
        "preparation_script": "datasets/1_hrrr_east_tabular_dataset.py",
        "preparation": "One hourly precipitation value per fixed eastern U.S. city, approximated by its nearest HRRR grid cell. Remove exactly all-zero vectors from all complete aligned hours at 150 cities, then randomly reserve 20,000 training and 1,000 validation samples; every remaining nonzero hour is used for testing.",
    },
    "hrrr_west_hourly_precip": {
        "origin": "NOAA HRRR analysis, distributed by dynamical.org",
        "source_url": "https://dynamical.org/catalog/noaa-hrrr-analysis/",
        "preparation_script": "datasets/2_hrrr_west_tabular_dataset.py",
        "preparation": "One hourly precipitation value per fixed western U.S. city, approximated by its nearest HRRR grid cell. Remove exactly all-zero vectors from all complete aligned hours at 150 cities, then randomly reserve 20,000 training and 1,000 validation samples; every remaining nonzero hour is used for testing.",
    },
    "us_wildfire_size": {
        "origin": "USDA Forest Service FPA-FOD current-edition fire occurrences",
        "source_url": "https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_FireOccurrenceCurrentEdition_01/MapServer/0/query",
        "preparation_script": "datasets/3_us_wildfire_size_dataset.py",
        "preparation": "Sample distinct 1992–2024 records with positive final fire size, retain size in acres, and randomly split 25,000/1,000/1,000,000 records.",
    },
    "cifar100_lt": {
        "origin": "CIFAR-100 training images, class-imbalanced with factor 10",
        "generator": "jeanzaydata.fetch_real_data('cifar100_lt')",
        "preparation": "Resize images to 32x32, preserve the long-tailed class distribution, and split into train/validation/test sets.",
    },
    "imagenet_lt": {
        "origin": "ImageNet-LT official annotations and local ImageNet-1K images",
        "preparation_script": "datasets/5_imagenet_lt_dataset.py",
        "preparation": "Resize to 64x64, retain a seeded proportional 100,000-image subset of LT training and the official validation pool. Split original ImageNet validation per class into 12 evaluator calibration, 13 audit, and 25 reporting images. Resample validation/test for generative loss using the selected training prior; weight reporting examples exactly for label metrics.",
    },
}


def add_dataset_provenance(data: dict) -> dict:
    """Fill publication metadata without changing a previously trained checkpoint."""
    data = dict(data)
    data.setdefault("provenance", DATASET_PROVENANCE[data["name"]])
    return data


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_revision(path: Path) -> dict:
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        status = subprocess.check_output(
            ["git", "-C", str(path), "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True)
        return {"commit": commit, "dirty": bool(status)}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def record_provenance(output_dir: Path, device: str) -> None:
    """Record a compact software environment and source revision."""
    root = Path(__file__).resolve().parents[1]
    dependencies = {}
    for name in ("torch", "gendynamics", "benchtools", "jeanzaydata"):
        try:
            dependencies[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            dependencies[name] = None
    provenance = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(torch.device(device)) if str(device).startswith("cuda") else None,
        "cuda_version": torch.version.cuda,
        "source": _git_revision(root),
        "dependencies": dependencies,
    }
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


def dataset_metadata(config: dict, tensors: tuple[torch.Tensor, ...], source_path: Path | None = None) -> dict:
    dataset = config["dataset"]
    counts = dict(zip(("train", "validation", "test"), map(len, tensors)))
    result = {
        "name": dataset["name"], "kind": dataset["kind"], "params": dataset.get("params", {}),
        "split": dataset["split"], "split_mode": "predefined" if source_path else "random", "counts": counts,
        "n_samples": sum(counts.values()), "sample_shape": list(tensors[0].shape[1:]),
        "seed": int(config["run"].get("seed", 0)),
        "normalization": "Per-coordinate training mean and standard deviation; zero deviations replaced by one."
        if dataset["split"].get("standardize") else "None",
    }
    if source_path is not None:
        payload = torch.load(source_path, map_location="cpu", weights_only=True)
        result["source"] = {"filename": source_path.name, "sha256": _sha256(source_path),
                            "url": payload.get("source"),
                            "columns": payload.get("columns", payload.get("cities")), "units": payload.get("units"),
                            "description": payload.get("description")}
        if "conditioning" in payload:
            result["source"].update({key: payload[key] for key in
                                     ("conditioning", "complete_hours", "zero_hours", "nonzero_hours", "split_seed")})
    return add_dataset_provenance(result)


def plot_samples(samples: torch.Tensor, reference: torch.Tensor, output_path: Path) -> None:
    generated, observed = samples.double().numpy(), reference.double().numpy()
    figure = Figure(figsize=(10, 5), layout="constrained")
    axes = figure.subplots(1, 2)
    for values, label in ((observed, "Test"), (generated, "Generated")):
        marginal = np.sort(values[:, 0])
        axes[0].step(marginal, np.arange(1, len(values) + 1) / len(values), where="post", label=label)
        radii = np.sort(np.linalg.norm(values, axis=1))
        survival = np.arange(len(values), 0, -1) / len(values)
        axes[1].step(radii[radii > 0], survival[radii > 0], where="pre", label=label)
    axes[0].set(xlabel="Coordinate 0", ylabel="Empirical CDF")
    axes[1].set(xlabel="Euclidean norm", ylabel="Empirical P(norm ≥ r)", xscale="log", yscale="log")
    axes[1].set_xticks(np.geomspace(*axes[1].get_xlim(), num=4))
    axes[1].xaxis.set_major_formatter(FormatStrFormatter("%.3g"))
    axes[1].xaxis.set_minor_formatter(NullFormatter())
    for axis in axes:
        axis.legend()
    figure.suptitle(f"Sample preview: {len(samples)} generated; too few to establish tail accuracy")
    figure.savefig(output_path, dpi=150)
