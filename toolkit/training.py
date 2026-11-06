"""Shared data, model, pilot, and final-training helpers."""

import argparse
import copy
import csv
import hashlib
import itertools
import json
import logging
import math
import os
from pathlib import Path
from typing import Any
import torch
import yaml
from gendynamics.datasets import fetch_synthetic_data
from gendynamics.diffusion import DDPMV, DLPMEps
from gendynamics.flow_matching import GaussianFlowLinear
from gendynamics.nn import MLPModel, TransformerModel
from gendynamics.thirdparty import TEDMOrigin
from gendynamics.training import train
from .artifacts import dataset_metadata, plot_samples, record_provenance
from .networks import MLP_PARAMS
from .runtime import parse_dtype, set_seed

_MODEL_CLASSES = {
    "ddpm_v": DDPMV,
    "dlpm_eps": DLPMEps,
    "tedm_origin": TEDMOrigin,
    "gaussian_flow_linear": GaussianFlowLinear,
}
_MODEL_LABELS = {
    "ddpm_v": "DDPM-V",
    "dlpm_eps": "DLPM-Eps",
    "tedm_origin": "t-EDM",
    "gaussian_flow_linear": "Linear Gaussian flow",
}
LOGGER = logging.getLogger(__name__)


class _CoreFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        return f"\033[1;36m{message}\033[0m" if getattr(record, "core_step", False) else message


def setup_logging(tag: str) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(_CoreFormatter(f"%(asctime)s | %(levelname)s | {tag} | %(message)s", datefmt="%H:%M:%S"))
    logging.basicConfig(level=logging.INFO, handlers=[handler])
    logging.captureWarnings(True)


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def benchmark_root(config: dict[str, Any]) -> Path:
    project_root = Path(__file__).resolve().parents[1]
    asset_root = Path(os.environ.get("ASSET_DIR", project_root / ".assets"))
    return asset_root / config["run"]["name"]


def _dataset_path(config: dict[str, Any]) -> Path:
    asset_root = benchmark_root(config).parent
    return asset_root / "datasets" / config["dataset"]["file"]


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def class_prior_weights(labels: torch.Tensor, train_counts: torch.Tensor) -> torch.Tensor:
    """Weight each holdout class to its training probability, with mean weight one."""
    counts = torch.bincount(labels, minlength=len(train_counts))
    if len(counts) != len(train_counts) or bool(((counts == 0) & (train_counts > 0)).any()):
        raise ValueError("Prior-weighted holdout must cover every training class")
    weights = train_counts.double()[labels] / counts[labels]
    return weights * (len(labels) / weights.sum())


def _load_data(config: dict[str, Any], dtype: torch.dtype, n_samples: int | None = None):
    dataset = config["dataset"]
    standardize = bool(dataset["split"].get("standardize", False))
    loader_dtype = torch.float32 if standardize else dtype
    if dataset["kind"] == "synthetic":
        params = copy.deepcopy(dataset["params"])
        if n_samples is not None:
            params["n_samples"] = int(n_samples)
        split = {key: value for key, value in dataset["split"].items() if key != "standardize"}
        tensors = fetch_synthetic_data(dataset["name"], **params, **split, standardize=False,
                                       device="cpu", dtype=loader_dtype)
    elif dataset["kind"] in {"tabular", "image"}:
        payload = torch.load(_dataset_path(config), map_location="cpu", weights_only=True, mmap=True)
        tensors = []
        generator = torch.Generator().manual_seed(int(config["run"].get("seed", 0)))
        for key in ("train", "val", "test"):
            tensor = payload[key]
            if key != "train" and dataset["split"].get("match_train_prior", False):
                weights = class_prior_weights(payload[f"{key}_labels"], torch.bincount(payload["train_labels"]))
                # Fixed resampling lets the shared unweighted trainer estimate the LT validation risk.
                indices = torch.multinomial(weights, len(tensor), replacement=True, generator=generator)
                tensor = tensor[indices]
            is_uint8 = tensor.dtype == torch.uint8
            tensor = tensor.to(dtype=loader_dtype)
            if dataset["kind"] == "image" and is_uint8:
                tensor.div_(255)
            tensors.append(tensor)
        tensors = tuple(tensors)
        if n_samples is not None:
            if dataset["kind"] == "image":
                generator = torch.Generator().manual_seed(int(config["run"].get("seed", 0)))
                indices = torch.randperm(len(tensors[0]), generator=generator)[:int(n_samples)]
                tensors = (tensors[0][indices], *tensors[1:])
            else:
                tensors = (tensors[0][:int(n_samples)], *tensors[1:])
        expected_ndim = 4 if dataset["kind"] == "image" else 2
        if any(x.ndim != expected_ndim or not torch.isfinite(x).all() or len(x) == 0 for x in tensors):
            raise ValueError(f"Invalid {dataset['kind']} dataset: {_dataset_path(config)}")
        if dataset["kind"] == "image":
            if any(x.shape[1:] != tensors[0].shape[1:] for x in tensors):
                raise ValueError("Image splits have inconsistent sample shapes")
            tensors = tuple(x.mul(2).sub_(1) for x in tensors)
    else:
        raise ValueError(f"Unknown dataset kind: {dataset['kind']!r}")
    if not standardize:
        return (*tensors, None)

    x_train, x_validation, x_test = tensors
    mean = x_train.mean(dim=0, keepdim=True)
    std = x_train.std(dim=0, keepdim=True)
    std = torch.where(std == 0, torch.ones_like(std), std)
    tensors = tuple(((x - mean) / std).to(dtype=dtype) for x in tensors)
    return (*tensors, {"mean": mean, "std": std})


def _build_network(config: dict[str, Any], sample_shape: tuple[int, ...], pilot: bool = False):
    params = copy.deepcopy(config["network"].get("params", {}))
    if pilot:
        params.update(copy.deepcopy(config["pilot"].get("network", {}).get("params", {})))
    name = config["network"]["name"]
    if name == "mlp":
        params.setdefault("dim", int(torch.tensor(sample_shape).prod()))
        return MLPModel(**{**MLP_PARAMS, **params})
    if name == "transformer":
        params.setdefault("sample_size", tuple(sample_shape[-2:]))
        params.setdefault("in_channels", int(sample_shape[0]))
        params.setdefault("out_channels", int(sample_shape[0]))
        return TransformerModel(**params)
    raise ValueError(f"Unknown network: {name!r}")


def _build_model(model_name: str, net, sample_shape, dtype, device, params):
    if model_name not in _MODEL_CLASSES:
        raise ValueError(f"Unknown model: {model_name!r}")
    dim = sample_shape[0] if len(sample_shape) == 1 else sample_shape
    return _MODEL_CLASSES[model_name](net=net, dim=dim, fdtype=dtype, device=device,
                                      **copy.deepcopy(params))


def _train_params(config: dict[str, Any], pilot: bool, updates: dict[str, Any]):
    params = copy.deepcopy(config["train"])
    if pilot:
        params.update(copy.deepcopy(config["pilot"].get("train", {})))
    params.update(updates)
    return params


def run_pilot(config_path: str | Path, model_name: str) -> Path:
    """Fit each candidate once, then select one setting by mean validation loss."""
    config = load_config(config_path)
    if model_name not in config["models"]:
        raise ValueError(f"Model {model_name!r} is not enabled for {config['run']['name']}")
    output_dir = benchmark_root(config) / "pilot" / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    dtype = parse_dtype(config["run"]["dtype"])
    device = config["train"].get("device", "cuda")
    pilot_samples = config["pilot"].get("n_samples")
    sweep = config["pilot"]["sweep"][model_name]
    entries = [("model", key, values) for key, values in sweep.get("model", {}).items()]
    entries += [("train", key, values) for key, values in sweep.get("train", {}).items()]
    candidates = []
    for values in itertools.product(*(entry[2] for entry in entries)):
        updates = {"model": {}, "train": {}}
        for (section, key, _), value in zip(entries, values):
            updates[section][key] = value
        candidates.append(updates)
    n_trials = int(config["pilot"].get("n_trials", 1))
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    LOGGER.info("start | candidates=%d | trials=%d | requested samples=%s",
                len(candidates), n_trials, pilot_samples or "all", extra={"core_step": True})
    LOGGER.info("data | loading")
    set_seed(int(config["run"].get("seed", 0)))
    x_train, x_validation, _, _ = _load_data(config, dtype, pilot_samples)
    shape = tuple(x_train.shape[1:])
    LOGGER.info("data | ready | train=%d | validation=%d | shape=%s", len(x_train), len(x_validation), shape)
    rows = []

    for candidate_index, updates in enumerate(candidates):
        candidate_path = output_dir / f"candidate_{candidate_index:03d}.json"
        if candidate_path.is_file():
            cached = json.loads(candidate_path.read_text(encoding="utf-8"))
            if cached.get("config_hash") == config_hash and cached.get("updates") == updates:
                updates["validation_loss"] = cached["validation_loss"]
                rows.extend(cached["rows"])
                LOGGER.info("candidate | %d/%d | reused | validation loss=%.6g", candidate_index + 1,
                            len(candidates), updates["validation_loss"])
                continue
        LOGGER.info("candidate | %d/%d | start | model=%s | train=%s",
                    candidate_index + 1, len(candidates), updates["model"], updates["train"],
                    extra={"core_step": True})
        losses = []
        candidate_rows = []
        for trial in range(n_trials):
            LOGGER.info("candidate | %d/%d | trial=%d/%d", candidate_index + 1, len(candidates),
                        trial + 1, n_trials)
            set_seed(int(config["run"].get("seed", 0)) + 100 * candidate_index + trial)
            net = _build_network(config, shape, pilot=True).to(device=device, dtype=dtype)
            model_params = {**config["models"][model_name].get("params", {}),
                            **config["pilot"].get("model", {}).get("params", {}), **updates["model"]}
            model = _build_model(model_name, net, shape, dtype, device, model_params)
            train_params = _train_params(config, pilot=True, updates=updates["train"])
            _, diagnostics = train(model, target_data=x_train, validation_data=x_validation,
                                   restore_best=True, **train_params)
            loss = float(diagnostics["stats"]["best_validation_loss"])
            losses.append(loss)
            candidate_rows.append({"candidate": candidate_index, "trial": trial + 1, "validation_loss": loss,
                                   "model_params": json.dumps(model_params, sort_keys=True),
                                   "train_updates": json.dumps(updates["train"], sort_keys=True)})
            del model, net
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        validation_loss = sum(losses) / len(losses)
        candidate_result = {"config_hash": config_hash, "updates": updates,
                            "validation_loss": validation_loss, "rows": candidate_rows}
        temporary = candidate_path.with_suffix(".partial.json")
        _write_json(temporary, candidate_result)
        temporary.replace(candidate_path)
        updates["validation_loss"] = validation_loss
        rows.extend(candidate_rows)
        LOGGER.info("candidate | %d/%d | done | validation loss=%.6g", candidate_index + 1,
                    len(candidates), updates["validation_loss"], extra={"core_step": True})

    _write_rows(output_dir / "pilot.csv", rows)
    selected = min(candidates, key=lambda item: item["validation_loss"])
    selection = {
        "model": model_name,
        "model_params": {**config["models"][model_name].get("params", {}), **selected["model"]},
        "train_updates": selected["train"],
        "validation_loss": selected["validation_loss"], "config_hash": config_hash,
    }
    _write_json(output_dir / "selected.json", selection)
    LOGGER.info("done | validation loss=%.6g | model=%s | train=%s | output=%s",
                selected["validation_loss"], selected["model"], selected["train"], output_dir,
                extra={"core_step": True})
    return output_dir


@torch.inference_mode()
def _mean_loss(model, data: torch.Tensor, batch_size: int, repeats: int) -> float:
    model._net.eval()
    losses = []
    for repeat in range(repeats):
        set_seed(10_000 + repeat)
        total = 0.0
        for start in range(0, len(data), batch_size):
            batch = data[start:start + batch_size].to(device=model._device, dtype=model._fdtype)
            total += float(model.loss(batch)) * len(batch)
        losses.append(total / len(data))
    return sum(losses) / len(losses)


def validate_samples(samples: torch.Tensor, n_samples: int, sample_shape: tuple[int, ...]) -> None:
    expected = (n_samples, *sample_shape)
    if tuple(samples.shape) != expected:
        raise ValueError(f"Invalid sample shape: expected {expected}, got {tuple(samples.shape)}")
    if not torch.isfinite(samples).all():
        raise ValueError("Generated samples contain NaN or infinity")


@torch.inference_mode()
def generate_samples(model, sample_shape: tuple[int, ...], normalization: dict | None, test: dict, n_samples: int):
    batch_size = int(test["batch_size"])
    if n_samples < 1 or batch_size < 1:
        raise ValueError("Sample count and batch size must be positive")
    seed = int(test.get("sample_seed", 20_000))
    set_seed(seed)
    model._net.eval()
    batches = []
    for start in range(0, n_samples, batch_size):
        count = min(batch_size, n_samples - start)
        batch = model.sample(count).float().cpu()
        validate_samples(batch, count, sample_shape)
        batches.append(batch)
    samples = torch.cat(batches)
    if normalization is not None:
        samples = samples * normalization["std"].cpu() + normalization["mean"].cpu()
    # Check before clipping: clamp_min would hide negative infinity.
    validate_samples(samples, n_samples, sample_shape)
    clipped_fraction = 0.0
    if "clamp_min" in test:
        clipped_fraction = float((samples < float(test["clamp_min"])).float().mean())
        samples = samples.clamp_min(float(test["clamp_min"]))
    validate_samples(samples, n_samples, sample_shape)
    report = {
        "passed": True, "shape": list(samples.shape), "finite": True,
        "seed": seed, "batch_size": batch_size, "device": str(model._device),
        "model_dtype": str(model._fdtype), "sample_dtype": str(samples.dtype),
        "min": float(samples.min()), "max": float(samples.max()),
        "std": float(samples.double().std(unbiased=False)),
        "clamp_min": test.get("clamp_min"), "clipped_fraction": clipped_fraction,
        "scope": "Shape and numerical validity only; not distribution quality or tail accuracy.",
    }
    return samples, report


def run_training(config_path: str | Path, model_name: str) -> Path:
    """Train and evaluate one final model using its selected pilot setting."""
    config = load_config(config_path)
    if model_name not in config["models"]:
        raise ValueError(f"Model {model_name!r} is not enabled for {config['run']['name']}")
    root = benchmark_root(config)
    LOGGER.info("start", extra={"core_step": True})
    selected_path = root / "pilot" / model_name / "selected.json"
    if not selected_path.is_file():
        raise FileNotFoundError(f"Run the {model_name} pilot first: {selected_path}")
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    LOGGER.info("pilot setting | model=%s | train=%s | validation loss=%.6g",
                selected["model_params"], selected["train_updates"], selected["validation_loss"])

    dtype = parse_dtype(config["run"]["dtype"])
    device = config["train"].get("device", "cuda")
    output_dir = root / "models" / model_name
    output_dir.mkdir(parents=True, exist_ok=True)
    record_provenance(output_dir, device)
    set_seed(int(config["run"].get("seed", 0)))
    LOGGER.info("data | loading")
    x_train, x_validation, x_test, normalization = _load_data(config, dtype)
    shape = tuple(x_train.shape[1:])
    source_path = _dataset_path(config) if config["dataset"]["kind"] in {"tabular", "image"} else None
    data_info = dataset_metadata(config, (x_train, x_validation, x_test), source_path)
    _write_json(output_dir / "dataset.json", data_info)
    LOGGER.info("data | ready | train=%d | validation=%d | test=%d | shape=%s",
                len(x_train), len(x_validation), len(x_test), shape)
    net = _build_network(config, shape).to(device=device, dtype=dtype)
    model_params = selected["model_params"]
    model = _build_model(model_name, net, shape, dtype, device, model_params)

    train_params = _train_params(config, pilot=False, updates=selected["train_updates"])
    train_params["ckpt_dir"] = str(output_dir / "checkpoints")
    model, diagnostics = train(model, target_data=x_train, validation_data=x_validation,
                               restore_best=True, **train_params)

    test = config["test"]
    loss_samples = min(len(x_test), int(test.get("loss_samples", len(x_test))))
    if loss_samples < 1:
        raise ValueError("At least one test-loss sample is required")
    LOGGER.info("evaluation | start | test=%d | loss samples=%d | generated samples=%d", len(x_test),
                loss_samples, min(len(x_test), int(test["n_samples"])), extra={"core_step": True})
    test_loss = _mean_loss(model, x_test[:loss_samples], int(test["batch_size"]), int(test.get("loss_repeats", 1)))
    samples, sampling = generate_samples(model, shape, normalization, test, min(len(x_test), int(test["n_samples"])))
    sampling["model_params"] = model_params
    reference = x_test[:len(samples)].float().cpu()
    if normalization is not None:
        reference = reference * normalization["std"] + normalization["mean"]
    if config["dataset"]["kind"] == "image":
        _plot_image_samples(samples, reference, output_dir / "samples.png")
    else:
        plot_samples(samples, reference, output_dir / "samples.png")

    metrics = {
        "best_epoch": int(diagnostics["stats"]["best_epoch"]),
        "validation_loss": float(diagnostics["stats"]["best_validation_loss"]),
        "test_loss_samples": loss_samples,
        "test_loss": test_loss,
    }
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError(f"Nonfinite evaluation metrics: {metrics}")

    resolved_config = copy.deepcopy(config)
    resolved_config["train"].update(selected["train_updates"])
    resolved_config["models"][model_name]["params"] = copy.deepcopy(model_params)

    checkpoint = {
        "config": resolved_config,
        "model_name": model_name,
        "model_params": model_params,
        "sample_shape": shape,
        "data_scale": float(x_train.abs().median()),
        "model_state": {name: value.detach().cpu() for name, value in net.state_dict().items()},
        "normalization": normalization,
        "diagnostics": diagnostics,
    }
    torch.save(checkpoint, output_dir / "checkpoint.pt")
    torch.save(samples, output_dir / "samples.pt")
    _write_json(output_dir / "sampling.json", sampling)
    _write_json(output_dir / "metrics.json", metrics)
    histories = {name: values for name, values in diagnostics["stats"].items() if isinstance(values, list)}
    _write_rows(output_dir / "training.csv", [
        {name: values[index] for name, values in histories.items()}
        for index in range(len(histories["epoch"]))
    ])
    LOGGER.info("done | best epoch=%d | validation loss=%.6g | test loss=%.6g | output=%s",
                metrics["best_epoch"], metrics["validation_loss"], metrics["test_loss"], output_dir,
                extra={"core_step": True})
    return output_dir


def _plot_image_samples(samples: torch.Tensor, reference: torch.Tensor, output_path: Path) -> None:
    """Save a small visual smoke check for image samples."""
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 4), layout="constrained")
    axes = figure.subplots(2, 8)
    for row, batch in enumerate((reference, samples)):
        for column, image in enumerate(batch[:8]):
            axes[row, column].imshow(image.clamp(-1, 1).add(1).div(2).permute(1, 2, 0).cpu().numpy())
            axes[row, column].axis("off")
    figure.savefig(output_path, dpi=120)


def restore_model(checkpoint: dict[str, Any], device: str = "cpu", *, sampler: str | None = None):
    config = checkpoint["config"]
    dtype = parse_dtype(config["run"]["dtype"])
    shape = tuple(checkpoint["sample_shape"])
    net = _build_network(config, shape).to(device=device, dtype=dtype)
    net.load_state_dict(checkpoint["model_state"])
    params = dict(checkpoint["model_params"])
    if sampler is not None:
        if checkpoint["model_name"] != "ddpm_v" or sampler != "ddim":
            raise ValueError("Only DDPM-to-DDIM checkpoint reuse is supported")
        params.update(sampler="ddim", eta=0.0)
    model = _build_model(checkpoint["model_name"], net, shape, dtype, device, params)
    model._net.eval()
    return model


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "train", "run", "run-all"))
    parser.add_argument("config", type=Path)
    parser.add_argument("--model", choices=_MODEL_CLASSES)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.stage == "run-all":
        if args.model is not None:
            parser.error("--model is only used with pilot, train, and run")
        setup_logging(f"{config['run']['name']} | run")
        for model_name in config["models"]:
            LOGGER.info("model | %s", _MODEL_LABELS[model_name], extra={"core_step": True})
            run_pilot(args.config, model_name)
            run_training(args.config, model_name)
    else:
        if args.model is None:
            parser.error("--model is required with pilot, train, and run")
        setup_logging(f"{config['run']['name']} | {_MODEL_LABELS[args.model]} | {args.stage}")
        if args.stage == "run":
            run_pilot(args.config, args.model)
            run_training(args.config, args.model)
        else:
            {"pilot": run_pilot, "train": run_training}[args.stage](args.config, args.model)
