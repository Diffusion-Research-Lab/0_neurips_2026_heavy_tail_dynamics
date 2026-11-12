"""Run the Shariatian stable-data protocol with the common benchmark MLP."""

import argparse
import os
import random
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm
from gendynamics.diffusion import DLPMEps
from gendynamics.nn import MLPModel
from gendynamics.thirdparty import DLPMEpsOrigin
from .artifacts import _git_revision, record_provenance
from .networks import MLP_PARAMS
from .training import _write_json
from .vendor import dlpm_root

REPO_ROOT = Path(__file__).resolve().parents[1]
VENDOR_ROOT = dlpm_root()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FDTYPE = torch.float32
IDTYPE = torch.int32

ARTIFACT_ROOT = Path(os.environ.get("ASSET_DIR", REPO_ROOT / ".assets")) / "shariatan_et_al"
TABLE_ROOT = REPO_ROOT / "tables"

N_SEEDS = 5
MODEL_ALPHAS = [1.5, 1.7, 1.9, 2.0]
METHODS = ["DLPMEps", "DLPMEpsOrig"]

TRAIN_SIZE = 32_000
EVAL_SIZE = 15_000
BATCH_SIZE = 1024
N_EPOCHS = 64
DIFFUSION_STEPS = 100
LEARNING_RATE = 5e-3
ALPHA_DATA = 1.7
DATA_SCALE = 0.1
XI = 0.95

METHOD_LABELS = {
    "DLPMEps": "DLPM (our code)",
    "DLPMEpsOrig": "DLPM (author code wrapped)",
}
PAPER_VALUES = {
    1.5: (0.160, 0.128),
    1.7: (0.071, 0.028),
    1.9: (0.132, 0.101),
    2.0: (0.798, 0.601),
}


def sample_target_sas(n_samples: int, seed: int) -> torch.Tensor:
    from bem.datasets.Distributions import gen_sas

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    x = DATA_SCALE * gen_sas(alpha=ALPHA_DATA, size=(n_samples, 2), device=DEVICE, isotropic=True)
    return x.to(device=DEVICE, dtype=FDTYPE)


def msle(x_real: torch.Tensor, x_gen: torch.Tensor, xi: float = XI, n_grid: int = 1000) -> float:
    if not 0 <= xi < 1 or n_grid < 1:
        raise ValueError("Require 0 <= xi < 1 and n_grid >= 1")
    if x_real.ndim != 2 or x_gen.ndim != 2 or x_real.shape[1] != x_gen.shape[1]:
        raise ValueError("MSLE requires two sample matrices with matching feature counts")
    if not len(x_real) or not len(x_gen) or not torch.isfinite(x_real).all() or not torch.isfinite(x_gen).all():
        raise ValueError("MSLE samples must be nonempty and finite")
    x_real = x_real.detach().cpu().numpy()
    x_gen = x_gen.detach().cpu().numpy()
    probs = xi + (np.arange(1, n_grid + 1) - 0.5) / n_grid * (1 - xi)
    per_dim = []
    for dim in range(x_real.shape[1]):
        q_real = np.clip(np.quantile(np.abs(x_real[:, dim]), probs), 1e-12, None)
        q_gen = np.clip(np.quantile(np.abs(x_gen[:, dim]), probs), 1e-12, None)
        per_dim.append((1 - xi) / n_grid * np.sum((np.log(q_real) - np.log(q_gen)) ** 2))
    return float(np.mean(per_dim))


def build_model(method_name: str, model_alpha: float):
    net = MLPModel(dim=2, **MLP_PARAMS)
    common = {"net": net, "dim": 2, "n_steps": DIFFUSION_STEPS,
              "fdtype": FDTYPE, "idtype": IDTYPE, "device": DEVICE}
    if method_name == "DLPMEps":
        return DLPMEps(**common, alpha=model_alpha, n_trial_A=1, n_trial_G=1, reduce_type="mean")
    if method_name == "DLPMEpsOrig":
        return DLPMEpsOrigin(**common, alpha=model_alpha, loss_monte_carlo="mean",
                             monte_carlo_outer=1, monte_carlo_inner=1, lploss=2.0, scale="scale_preserving")
    raise ValueError(f"Unknown training method: {method_name}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Run the standalone Shariatian et al. synthetic benchmark.")
    parser.add_argument("--output-root", type=Path, default=ARTIFACT_ROOT)
    parser.add_argument("--table-root", type=Path, default=TABLE_ROOT)
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS)
    parser.add_argument("--model-alphas", nargs="+", type=float, default=MODEL_ALPHAS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--train-size", type=int, default=TRAIN_SIZE)
    parser.add_argument("--eval-size", type=int, default=EVAL_SIZE)
    parser.add_argument("--epochs", type=int, default=N_EPOCHS)
    parser.add_argument("--diffusion-steps", type=int, default=DIFFUSION_STEPS)
    args = parser.parse_args()
    if min(args.n_seeds, args.train_size, args.eval_size, args.epochs) < 1 or args.diffusion_steps < 2:
        parser.error("Counts must be positive and --diffusion-steps must be at least 2")
    if any(not 0 < alpha <= 2 for alpha in args.model_alphas):
        parser.error("Model alphas must be in (0, 2]")
    TRAIN_SIZE, EVAL_SIZE = args.train_size, args.eval_size
    N_EPOCHS, DIFFUSION_STEPS = args.epochs, args.diffusion_steps
    if not (VENDOR_ROOT / "bem" / "datasets" / "Distributions.py").is_file():
        parser.error("DLPM source is missing: run python -m toolkit.vendor dlpm first")
    sys.path.insert(0, str(VENDOR_ROOT))
    output_root = args.output_root.expanduser()
    table_root = args.table_root.expanduser()
    output_root.mkdir(parents=True, exist_ok=True)
    table_root.mkdir(parents=True, exist_ok=True)
    record_provenance(output_root, str(DEVICE))
    _write_json(output_root / "settings.json", {
        **vars(args), "output_root": str(output_root), "table_root": str(table_root),
        "vendor_root": str(VENDOR_ROOT), "vendor_revision": _git_revision(VENDOR_ROOT),
        "data_alpha": ALPHA_DATA, "data_scale": DATA_SCALE, "network": {"name": "mlp", "params": MLP_PARAMS},
        "batch_size": BATCH_SIZE, "lr": LEARNING_RATE})

    seeds = list(range(args.n_seeds))
    model_alphas = list(args.model_alphas)
    methods = list(args.methods)

    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    print("[INFO] Shariatian et al. protocol with the common benchmark MLP")

    rows = []
    total = len(methods) * len(model_alphas) * len(seeds)
    progress = tqdm(total=total, desc="[INFO] In-house models sweep")
    for method_name in methods:
        for model_alpha in model_alphas:
            for seed in seeds:
                x_train = sample_target_sas(TRAIN_SIZE, seed)
                x_eval = sample_target_sas(EVAL_SIZE, 100_000 + seed)
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                model = build_model(method_name, model_alpha)
                dataset = TensorDataset(x_train.detach().cpu())
                generator = torch.Generator(device="cpu")
                generator.manual_seed(seed)
                loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, generator=generator, num_workers=0)
                optimizer = torch.optim.AdamW(model._net.parameters(), lr=LEARNING_RATE)

                loss_last = float("nan")
                model._net.train()
                for _ in range(N_EPOCHS):
                    for (xb,) in loader:
                        xb = xb.to(device=DEVICE, dtype=FDTYPE)
                        optimizer.zero_grad(set_to_none=True)
                        loss = model.loss(xb)
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f"Nonfinite loss: {method_name}, alpha={model_alpha}, seed={seed}")
                        loss.backward()
                        optimizer.step()
                        loss_last = float(loss.detach().cpu())

                model._net.eval()
                random.seed(200_000 + seed)
                np.random.seed(200_000 + seed)
                torch.manual_seed(200_000 + seed)
                with torch.no_grad():
                    x_gen = model.sample(int(x_eval.shape[0]))
                rows.append({
                    "method": method_name,
                    "model_alpha": float(model_alpha),
                    "seed": int(seed),
                    "msle95": msle(x_eval, x_gen),
                    "loss_last": loss_last,
                    "n_steps": N_EPOCHS * int(np.ceil(TRAIN_SIZE / BATCH_SIZE)),
                })
                progress.update(1)
    progress.close()
    results_df = pd.DataFrame(rows).sort_values(["method", "model_alpha", "seed"]).reset_index(drop=True)
    results_df.to_csv(output_root / "results.csv", index=False)
    summary_df = (
        results_df.groupby(["model_alpha", "method"], as_index=False)
        .agg(msle95_mean=("msle95", "mean"), msle95_std=("msle95", "std"))
        .sort_values(["model_alpha", "method"])
        .reset_index(drop=True)
    )
    summary_df.to_csv(output_root / "summary.csv", index=False)

    row_labels = [METHOD_LABELS[method] for method in methods]
    row_labels.append("DLPM (paper results)")
    table_df = pd.DataFrame(
        "NA",
        index=row_labels,
        columns=[f"$\\alpha = {alpha:.1f}$" for alpha in model_alphas],
        dtype=object,
    )

    for _, row in summary_df.iterrows():
        label = METHOD_LABELS[row["method"]]
        col = f"$\\alpha = {float(row['model_alpha']):.1f}$"
        table_df.loc[label, col] = f"${row['msle95_mean']:.3f} \\pm {row['msle95_std']:.3f}$"

    for alpha, (mean, std) in PAPER_VALUES.items():
        if alpha not in model_alphas:
            continue
        table_df.loc["DLPM (paper results)", f"$\\alpha = {alpha:.1f}$"] = f"${mean:.3f} \\pm {std:.3f}$"

    filepath = table_root / "shariatan_et_al_msle_table.tex"
    print(f"[INFO] Saving results under '{filepath}'")
    lines = [
        r"% Requires \usepackage{booktabs}",
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Shariatian et al. (2025) protocol comparing our DLPM and the wrapped author implementation with the common benchmark MLP. Paper values retain the original architecture. Lower $\mathrm{MSLE}_{0.95}$ is better.}",
        r"\label{tab:shariatan-et-al-msle}",
        rf"\begin{{tabular}}{{l{'c' * len(table_df.columns)}}}",
        r"\toprule",
        r"$\mathrm{MSLE}_{0.95}$ & " + " & ".join(table_df.columns) + r" \\",
        r"\midrule",
    ]
    for row_label, row in table_df.iterrows():
        values = [str(value).replace("NA", r"--") for value in row]
        lines.append(f"{row_label} & " + " & ".join(values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    filepath.write_text("\n".join(lines), encoding="utf-8")
