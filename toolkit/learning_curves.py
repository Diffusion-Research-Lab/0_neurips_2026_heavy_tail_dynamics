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
from gendynamics.metrics import tail_coverage_curve, tail_coverage_reference
from matplotlib.figure import Figure

from .artifacts import record_provenance
from .plotting import STYLES, model_legends, tce_ylim
from .runtime import parse_dtype, set_seed
from .training import (_build_model, _build_network, _mean_loss, _write_json, _write_rows,
                       benchmark_root, generate_samples, load_config, restore_model, setup_logging)


LOGGER = logging.getLogger(__name__)
CURVE_METHODS = ("ddpm_v", "ddim_v", "dlpm_eps")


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
    for value in (train["n_updates"], train["batch_size"], train["log_every"], train["min_updates"],
                  train["validation_every"], train["early_stopping_patience"],
                  config["dataset"]["validation_size"], evaluation["batch_size"], evaluation["loss_repeats"]):
        if type(value) is not int or value < 1:
            raise ValueError("Training and evaluation counts must be positive integers")
    if evaluation["n_samples"] < 4 or not 0 <= train["warmup_steps"] < train["min_updates"] <= train["n_updates"]:
        raise ValueError("Need at least four evaluation samples and warmup_steps < min_updates <= n_updates")
    quantiles = evaluation["quantiles"]
    if not quantiles or quantiles != sorted(set(quantiles)) or any(not 0 < q < 1 for q in quantiles):
        raise ValueError("Evaluation quantiles must be distinct, increasing, and between zero and one")


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def make_pools(config: dict, dim: int, seed: int) -> tuple[torch.Tensor, ...]:
    """Use independent streams for training, validation, and evaluation."""
    counts = (max(config["train_sizes"]), config["dataset"]["validation_size"],
              config["evaluation"]["n_samples"], config["evaluation"]["n_samples"])
    pools = []
    for stream, count in enumerate(counts):
        set_seed(seed + 10_000 * dim + 1_000_000 * stream)
        values = sample_scaled_isotropic_alpha_stable(count, dim, **config["dataset"]["params"],
                                                      dtype=parse_dtype(config["run"]["dtype"]))
        if not torch.isfinite(values).all():
            raise ValueError("Nonfinite synthetic data")
        pools.append(values if stream < 2 else values.float())
    return tuple(pools)


def fit_steps(model, data: torch.Tensor, validation: torch.Tensor, settings: dict, seed: int,
              evaluation: dict) -> tuple[list[dict], int, float]:
    """Fit replacement minibatches and restore the best validation checkpoint."""
    optimizer = torch.optim.AdamW(model._net.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    data = data.to(device=model._device, dtype=model._fdtype)
    order = torch.Generator(device=model._device).manual_seed(seed)
    updates, warmup = int(settings["n_updates"]), int(settings["warmup_steps"])
    history = []
    best_loss, best_update, stale = float("inf"), 0, 0
    best_state = None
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
        check_validation = (step + 1) % settings["validation_every"] == 0 or step + 1 == updates
        validation_loss = None
        if check_validation:
            device = torch.device(model._device)
            devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
            # Validation reuses fixed noise without perturbing the training noise stream.
            with torch.random.fork_rng(devices=devices):
                validation_loss = _mean_loss(model, validation, evaluation["batch_size"], evaluation["loss_repeats"])
            model._net.train()
            if not math.isfinite(validation_loss):
                raise FloatingPointError(f"Nonfinite validation loss at update {step + 1}")
            if validation_loss < best_loss:
                best_loss, best_update, stale = validation_loss, step + 1, 0
                best_state = {key: value.detach().clone() for key, value in model._net.state_dict().items()}
            else:
                stale += 1
        if (step + 1) % settings["log_every"] == 0 or check_validation:
            history.append({"update": step + 1, "loss": float(loss.detach()), "lr": settings["lr"] * ratio,
                            "validation_loss": validation_loss})
            LOGGER.info("update=%d/%d | loss=%.6g", step + 1, updates, history[-1]["loss"])
            if check_validation:
                LOGGER.info("validation=%.6g | best update=%d", validation_loss, best_update)
        if check_validation and step + 1 >= settings["min_updates"] and stale >= settings["early_stopping_patience"]:
            LOGGER.info("early stop | update=%d | best update=%d", step + 1, best_update)
            break
    model._net.load_state_dict(best_state)
    LOGGER.info("restored best validation weights | update=%d | loss=%.6g", best_update, best_loss)
    return history, best_update, best_loss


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
    evaluation = config["evaluation"]
    probabilities = 1 - torch.tensor(evaluation["quantiles"], dtype=torch.float64)
    keys = [f"coordinate_tce_{100 * q:g}".replace(".", "_") for q in evaluation["quantiles"]]
    for dim, seed in itertools.product(dimensions, seeds):
        training, validation, reference, baseline_samples = make_pools(config, dim, seed)
        reference = reference.to(device)
        reference_cache = tail_coverage_reference(reference, probabilities, feature_block=evaluation["feature_block"], absolute=True)
        baseline = tail_coverage_curve(baseline_samples.to(device), reference_cache, mode="log", absolute=True).cpu()
        del reference, baseline_samples
        for size, method in itertools.product(sorted(config["train_sizes"]), CURVE_METHODS):
            output = point_directory(config, dim, seed, size, method)
            result_path = output / "result.json"
            cached = json.loads(result_path.read_text()) if result_path.is_file() else None
            if cached is not None and cached["config_hash"] == digest:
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
                history, best_update, validation_loss = fit_steps(
                    model, training[:size], validation, config["train"], 4_000_000 + seed, evaluation)
                checkpoint = {"config": config, "config_hash": digest, "model_name": method, "model_params": params,
                              "sample_shape": (dim,), "normalization": None,
                              "model_state": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                              "loss_last": history[-1]["loss"], "validation_loss": validation_loss,
                              "n_updates": history[-1]["update"], "best_update": best_update}
                temporary = checkpoint_path.with_suffix(".partial.pt")
                torch.save(checkpoint, temporary)
                temporary.replace(checkpoint_path)
                _write_rows(output / "training.csv", history)
                record_provenance(output, device)
                del net
            count = evaluation["n_samples"]
            samples, _ = generate_samples(model, (dim,), None,
                                          {**evaluation, "sample_seed": 5_000_000 + seed}, count)
            curve = tail_coverage_curve(samples.to(device), reference_cache, mode="log", absolute=True).cpu()
            scores = {"quantiles": torch.tensor(evaluation["quantiles"], dtype=torch.float64),
                      "probabilities": probabilities, "methods": {
                method: {"coordinate_tce": curve}, "test_test": {"coordinate_tce": baseline}}}
            row = {"dimension": dim, "seed": seed, "n_train": size, "method": method,
                   "n_updates": checkpoint["n_updates"], "best_update": checkpoint["best_update"], "n_eval": count,
                   "loss_last": checkpoint["loss_last"], "validation_loss": checkpoint["validation_loss"],
                   **{key: float(value) for key, value in zip(keys, curve)},
                   **{f"test_test_{key}": float(value) for key, value in zip(keys, baseline)}}
            if not all(math.isfinite(value) for value in row.values() if isinstance(value, float)):
                raise FloatingPointError(f"Nonfinite evaluation at {output}")
            torch.save(scores, output / "metrics.pt")
            temporary = result_path.with_suffix(".partial.json")
            _write_json(temporary, {"config_hash": digest, "checkpoint_method": source_name, "row": row})
            temporary.replace(result_path)
            del model, checkpoint, samples, scores
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def figure(config: dict, output_dir: Path, *, skip_incomplete: bool = False) -> Path | None:
    """Show mean coordinate TCE with rows for quantiles and columns for dimensions."""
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
        message = f"{len(missing)} missing or stale learning-curve results; first: {missing[0]}"
        if skip_incomplete:
            LOGGER.warning("skip unfinished learning curves | %s", message)
            (output_dir / f"{config['run']['name']}.pdf").unlink(missing_ok=True)
            return None
        raise FileNotFoundError(message)
    root = benchmark_root(config)
    _write_rows(root / "results.csv", rows)
    _write_json(root / "config.json", config)
    summaries = []
    sizes = sorted(config["train_sizes"])
    quantiles = config["evaluation"]["quantiles"]
    plot = Figure(figsize=(4.5 * len(config["dimensions"]), 3.3 * len(quantiles)), layout="constrained")
    axes = plot.subplots(len(quantiles), len(config["dimensions"]), squeeze=False)
    handles = {}
    for axes_row, quantile in zip(axes, quantiles):
        key = f"coordinate_tce_{100 * quantile:g}".replace(".", "_")
        for axis, dim in zip(axes_row, config["dimensions"]):
            curves = {}
            for method in CURVE_METHODS:
                means = []
                for size in sizes:
                    group = [row for row in rows if row["dimension"] == dim and row["method"] == method and row["n_train"] == size]
                    means.append(float(np.mean([row[key] for row in group])))
                    summaries.append({"dimension": dim, "n_train": size, "method": method, "n_seeds": len(group),
                                      "quantile": quantile, "coordinate_tce_mean": means[-1]})
                label, color, style, marker = STYLES[method]
                handles[method], = axis.plot(sizes, means, marker=marker, color=color, linestyle=style, label=label)
                curves[method] = means
            baseline = [row for row in rows if row["dimension"] == dim and row["n_train"] == sizes[0] and row["method"] == "ddpm_v"]
            label, color, style, _ = STYLES["test_test"]
            curves["test_test"] = np.array([np.mean([row[f"test_test_{key}"] for row in baseline])])
            handles["test_test"] = axis.axhline(curves["test_test"][0], color=color, linestyle=style, label=label)
            axis.set(title=f"d = {dim}", xscale="log", xlabel="Training samples", ylabel=f"Coordinate TCE{100 * quantile:g}%")
            tce_ylim(axis, curves)
            axis.grid(alpha=0.2)
    model_legends(plot, handles)
    _write_rows(root / "summary.csv", summaries)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{config['run']['name']}.pdf"
    plot.savefig(path, bbox_inches="tight")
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
