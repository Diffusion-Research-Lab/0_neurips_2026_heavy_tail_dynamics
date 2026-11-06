"""DDPM/DDIM/DLPM sample-size learning curves on isotropic alpha-stable data."""

import argparse
import hashlib
import itertools
import json
import logging
import math
from pathlib import Path

import numpy as np
import torch
from gendynamics._noise import sample_scaled_isotropic_alpha_stable
from gendynamics.metrics import tail_coverage_area
from matplotlib.figure import Figure

from .artifacts import record_provenance
from .evaluation import LABELS, _score
from .runtime import parse_dtype, set_seed
from .shariatan_et_al import msle
from .training import (_build_model, _build_network, _mean_loss, _write_json, _write_rows,
                       benchmark_root, generate_samples, load_config, restore_model, setup_logging)


LOGGER = logging.getLogger(__name__)
CURVE_METHODS = ("ddpm_v", "ddim_v", "dlpm_eps")
METRICS = {"coordinate_tce_area": "Coordinate TCE area", "maximum_event_tce_area": "Maximum-event TCE area",
           "mmd2": r"MMD$^2$", "msle95": r"MSLE$_{0.95}$"}


def validate_config(config: dict) -> None:
    if config["dataset"]["name"] != "alpha_stable" or config["dataset"]["kind"] != "synthetic":
        raise ValueError("Learning curves require the isotropic alpha-stable target")
    if set(config["models"]) != {"ddpm_v", "dlpm_eps"}:
        raise ValueError("Learning curves compare ddpm_v and dlpm_eps")
    for key, values in (("dimensions", config["dimensions"]), ("train_sizes", config["train_sizes"]),
                        ("seeds", config["run"]["seeds"])):
        minimum = 0 if key == "seeds" else 1
        if not values or len(set(values)) != len(values) or any(type(x) is not int or x < minimum for x in values):
            raise ValueError(f"{key} must contain distinct integers >= {minimum}")
    train, evaluation = config["train"], config["evaluation"]
    for value in (train["n_updates"], train["batch_size"], train["log_every"],
                  config["dataset"]["validation_size"], evaluation["batch_size"], evaluation["loss_repeats"]):
        if type(value) is not int or value < 1:
            raise ValueError("Training and evaluation counts must be positive integers")
    if evaluation["n_samples"] < 4 or not 0 <= train["warmup_steps"] < train["n_updates"]:
        raise ValueError("Need at least four test samples and warmup_steps < n_updates")


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def make_pools(config: dict, dim: int, seed: int) -> tuple[torch.Tensor, ...]:
    """Use independent streams for training, validation, and evaluation."""
    counts = (max(config["train_sizes"]), config["dataset"]["validation_size"], config["evaluation"]["n_samples"])
    pools = []
    for stream, count in enumerate(counts):
        set_seed(seed + 10_000 * dim + 1_000_000 * stream)
        values = sample_scaled_isotropic_alpha_stable(count, dim, **config["dataset"]["params"],
                                                      dtype=parse_dtype(config["run"]["dtype"]))
        if not torch.isfinite(values).all():
            raise ValueError("Nonfinite synthetic data")
        pools.append(values)
    return tuple(pools)


def fit_steps(model, data: torch.Tensor, settings: dict, seed: int) -> list[dict]:
    """Fit with a fixed number of updates and fixed-size replacement minibatches."""
    optimizer = torch.optim.AdamW(model._net.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    data = data.to(device=model._device, dtype=model._fdtype)
    order = torch.Generator(device=model._device).manual_seed(seed)
    updates, warmup = int(settings["n_updates"]), int(settings["warmup_steps"])
    history = []
    model._net.train()
    for step in range(updates):
        if step < warmup:
            ratio = (step + 1) / warmup
        else:
            progress = (step - warmup) / max(1, updates - warmup - 1)
            floor = settings["cosine_eta_min_ratio"]
            ratio = floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2
        for group in optimizer.param_groups:
            group["lr"] = settings["lr"] * ratio
        indices = torch.randint(len(data), (settings["batch_size"],), generator=order, device=data.device)
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(data[indices])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite training loss at update {step + 1}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model._net.parameters(), settings["grad_clip_norm"], error_if_nonfinite=True)
        optimizer.step()
        if (step + 1) % settings["log_every"] == 0 or step + 1 == updates:
            history.append({"update": step + 1, "loss": float(loss.detach()), "lr": settings["lr"] * ratio})
            LOGGER.info("update=%d/%d | loss=%.6g", step + 1, updates, history[-1]["loss"])
    return history


def point_directory(config: dict, dim: int, seed: int, size: int, method: str) -> Path:
    return benchmark_root(config) / f"d{dim}" / f"seed{seed}" / f"n{size}" / method


def run(config: dict, dimensions: list[int] | None = None, seeds: list[int] | None = None) -> None:
    validate_config(config)
    dimensions = config["dimensions"] if dimensions is None else dimensions
    seeds = config["run"]["seeds"] if seeds is None else seeds
    if not set(dimensions) <= set(config["dimensions"]) or not set(seeds) <= set(config["run"]["seeds"]):
        raise ValueError("Requested dimensions/seeds must belong to the configured sweep")
    digest = config_hash(config)
    device, dtype = config["train"]["device"], parse_dtype(config["run"]["dtype"])
    for dim, seed in itertools.product(dimensions, seeds):
        training, validation, reference = make_pools(config, dim, seed)
        for size, method in itertools.product(sorted(config["train_sizes"]), CURVE_METHODS):
            output = point_directory(config, dim, seed, size, method)
            result_path = output / "result.json"
            if result_path.is_file() and json.loads(result_path.read_text())["config_hash"] == digest:
                LOGGER.info("reuse | d=%d | seed=%d | n=%d | %s", dim, seed, size, method)
                continue
            LOGGER.info("start | d=%d | seed=%d | n=%d | %s", dim, seed, size, method)
            output.mkdir(parents=True, exist_ok=True)
            source_name = "ddpm_v" if method == "ddim_v" else method
            checkpoint_path = point_directory(config, dim, seed, size, source_name) / "checkpoint.pt"
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False) if checkpoint_path.is_file() else None
            if checkpoint is not None and checkpoint.get("config_hash") == digest:
                model = restore_model(checkpoint, device, **({"sampler": "ddim"} if method == "ddim_v" else {}))
            else:
                if method == "ddim_v":
                    raise FileNotFoundError(f"DDIM requires the matching DDPM checkpoint: {checkpoint_path}")
                # Reset initialization for paired methods/sizes; only the empirical training pool changes.
                set_seed(3_000_000 + seed)
                net = _build_network(config, (dim,)).to(device=device, dtype=dtype)
                params = config["models"][method]["params"]
                model = _build_model(method, net, (dim,), dtype, device, params)
                history = fit_steps(model, training[:size], config["train"], 4_000_000 + seed)
                validation_loss = _mean_loss(model, validation, config["evaluation"]["batch_size"],
                                             config["evaluation"]["loss_repeats"])
                checkpoint = {"config": config, "config_hash": digest, "model_name": method, "model_params": params,
                              "sample_shape": (dim,), "normalization": None,
                              "model_state": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                              "loss_last": history[-1]["loss"], "validation_loss": validation_loss}
                temporary = checkpoint_path.with_suffix(".partial.pt")
                torch.save(checkpoint, temporary)
                temporary.replace(checkpoint_path)
                _write_rows(output / "training.csv", history)
                record_provenance(output, device)
                del net
            count = config["evaluation"]["n_samples"]
            samples, _ = generate_samples(model, (dim,), None,
                                          {**config["evaluation"], "sample_seed": 5_000_000 + seed}, count)
            scores = _score(config, reference.float(), {method: samples}, device)
            row = {"dimension": dim, "seed": seed, "n_train": size, "method": method,
                   "n_updates": config["train"]["n_updates"], "n_eval": count,
                   "loss_last": checkpoint["loss_last"], "validation_loss": checkpoint["validation_loss"]}
            half = len(reference) // 2
            for name in (method, "test_test"):
                metrics = scores["methods"][name]
                prefix = "test_test_" if name == "test_test" else ""
                row[prefix + "coordinate_tce_area"] = float(tail_coverage_area(metrics["coordinate_tce"], scores["probabilities"]))
                row[prefix + "maximum_event_tce_area"] = float(tail_coverage_area(metrics["maximum_event_tce"], scores["probabilities"]))
                row[prefix + "mmd2"] = float(metrics["mmd2"])
                row[prefix + "msle95"] = msle(reference[:half], reference[half:2 * half]) if prefix else msle(reference, samples)
            if not all(math.isfinite(value) for value in row.values() if isinstance(value, float)):
                raise FloatingPointError(f"Nonfinite evaluation at {output}")
            torch.save(scores, output / "metrics.pt")
            temporary = result_path.with_suffix(".partial.json")
            _write_json(temporary, {"config_hash": digest, "checkpoint_method": source_name, "row": row})
            temporary.replace(result_path)
            del model, checkpoint, samples, scores
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def figure(config: dict, output_dir: Path) -> Path:
    """Aggregate only a complete sweep; show means and sample standard deviations."""
    validate_config(config)
    rows, missing = [], []
    digest = config_hash(config)
    points = itertools.product(config["dimensions"], config["run"]["seeds"], sorted(config["train_sizes"]), CURVE_METHODS)
    for dim, seed, size, method in points:
        path = point_directory(config, dim, seed, size, method) / "result.json"
        result = json.loads(path.read_text()) if path.is_file() else None
        if result is None or result["config_hash"] != digest:
            missing.append(str(path))
        else:
            rows.append(result["row"])
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing or stale learning-curve results; first: {missing[0]}")
    root = benchmark_root(config)
    _write_rows(root / "results.csv", rows)
    _write_json(root / "config.json", config)
    summaries = []
    sizes = sorted(config["train_sizes"])
    plot = Figure(figsize=(12, 9), layout="constrained")
    axes = plot.subplots(2, 2).flatten()
    colors = {"ddpm_v": "tab:orange", "ddim_v": "tab:red", "dlpm_eps": "tab:blue"}
    styles = ("-", "--", ":", "-.")
    for column, dim in enumerate(config["dimensions"]):
        for method in CURVE_METHODS:
            groups = [[row for row in rows if row["dimension"] == dim and row["method"] == method and row["n_train"] == size]
                      for size in sizes]
            for size, group in zip(sizes, groups):
                summary = {"dimension": dim, "n_train": size, "method": method, "n_seeds": len(group)}
                for key in METRICS:
                    values = [row[key] for row in group]
                    summary[key + "_mean"] = float(np.mean(values))
                    summary[key + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
                summaries.append(summary)
            for index, key in enumerate(METRICS):
                values = np.array([[row[key] for row in group] for group in groups])
                means = values.mean(axis=1)
                axis = axes[index]
                color, style = colors[method], styles[column % len(styles)]
                axis.plot(sizes, means, marker="o", color=color, linestyle=style, label=f"{LABELS[method]}, d={dim}")
                if values.shape[1] > 1:
                    std = values.std(axis=1, ddof=1)
                    axis.fill_between(sizes, means - std, means + std, color=color, alpha=0.06)
        first_method = next(iter(config["models"]))
        baseline = [row for row in rows if row["dimension"] == dim and row["n_train"] == sizes[0] and row["method"] == first_method]
        for index, (key, label) in enumerate(METRICS.items()):
            axes[index].axhline(
                np.mean([row["test_test_" + key] for row in baseline]), color="0.5",
                ls=styles[column % len(styles)], alpha=0.6, label=f"Test-test (half pool), d={dim}")
    for axis, label in zip(axes, METRICS.values()):
        axis.set(xscale="log", xlabel="Training samples", ylabel=label)
        axis.grid(alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    plot.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=8)
    plot.suptitle("DDPM / DDIM / DLPM learning curves — mean ± 1 SD across seeds; lower is better")
    _write_rows(root / "summary.csv", summaries)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{config['run']['name']}.pdf"
    plot.savefig(path)
    LOGGER.info("figure | %s", path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "figure"))
    parser.add_argument("config", type=Path)
    parser.add_argument("--dimensions", nargs="+", type=int)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    setup_logging("learning-curves")
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    config = load_config(args.config)
    if args.stage == "run":
        run(config, args.dimensions, args.seeds)
    else:
        if args.dimensions is not None or args.seeds is not None:
            parser.error("figure aggregates the complete configured sweep; filters apply only to run")
        figure(config, args.output_dir)
