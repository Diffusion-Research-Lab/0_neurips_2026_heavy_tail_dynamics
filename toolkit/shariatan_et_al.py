"""Run the Shariatian stable-data protocol with the common benchmark MLP."""

import argparse
import ast
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm
import gendynamics
from gendynamics.diffusion import DDPMV, DLPMEps
from gendynamics.nn import MLPModel
from gendynamics.thirdparty import DLPMEpsOrigin
from .artifacts import _git_revision, record_provenance
from .networks import AuthorMLP, MLP_PARAMS
from .training import _write_json
from .vendor import dlpm_root

REPO_ROOT = Path(__file__).resolve().parents[1]
VENDOR_ROOT = dlpm_root()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FDTYPE = torch.float32
IDTYPE = torch.int32

ARTIFACT_ROOT = Path(os.environ.get("ASSET_DIR", REPO_ROOT / ".assets")) / "shariatan_et_al"
TABLE_ROOT = REPO_ROOT / "tables"

N_SEEDS = 20
MODEL_ALPHAS = [1.5, 1.6, 1.7, 1.8, 1.9, 2.0]
METHODS = ["DDPMV", "DDIMV", "DLPMEps", "DLPMEpsOrig"]
AUTHOR_METHOD = "DLPMAuthor"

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
    "DDPMV": "DDPM (our code)",
    "DDIMV": "DDIM (our code)",
    "DLPMEps": "DLPM (our code)",
    "DLPMEpsOrig": "DLPM (author code wrapped)",
    AUTHOR_METHOD: "DLPM (author code)",
}
PAPER_VALUES = {
    1.5: (0.160, 0.128),
    1.6: (0.081, 0.078),
    1.7: (0.071, 0.028),
    1.8: (0.099, 0.044),
    1.9: (0.132, 0.101),
    2.0: (0.798, 0.601),
}
RESULT_COLUMNS = ["method", "model_alpha", "seed", "msle95", "loss_last", "n_steps"]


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


def build_vendor_params(model_alpha: float) -> dict:
    params = yaml.safe_load((VENDOR_ROOT / "dlpm" / "configs" / "2d_data.yml").read_text())
    params["device"] = str(DEVICE)
    params["method"] = "dlpm"
    params["model"] = {"backbone": "benchmark_mlp", **MLP_PARAMS}
    params["data"].update(
        dataset="sas",
        data_alpha=float(ALPHA_DATA),
        std=float(DATA_SCALE),
        dim=2,
        nfeatures=2,
        nsamples=int(TRAIN_SIZE),
        isotropic=True,
        normalized=False,
        n_mixture=None,
    )
    params["dlpm"].update(
        alpha=float(model_alpha),
        reverse_steps=int(DIFFUSION_STEPS),
        isotropic=True,
        mean_predict="EPSILON",
        var_predict="FIXED",
        rescale_timesteps=True,
        scale="scale_preserving",
        input_scaling=False,
    )
    params["training"]["batch_size"] = int(BATCH_SIZE)
    params["training"]["num_workers"] = 0
    params["training"]["dlpm"].update(
        loss_monte_carlo="mean",
        loss_type="EPS_LOSS",
        lploss=2.0,
        monte_carlo_inner=1,
        monte_carlo_outer=1,
    )
    params["optim"].update(optimizer="adamw", lr=float(LEARNING_RATE))
    params["run"]["epochs"] = int(N_EPOCHS)
    params["eval"].update(data_to_generate=EVAL_SIZE, real_data=EVAL_SIZE)
    return params


def build_model(method_name: str, model_alpha: float):
    net = MLPModel(dim=2, **MLP_PARAMS)
    common = {"net": net, "dim": 2, "n_steps": DIFFUSION_STEPS,
              "fdtype": FDTYPE, "idtype": IDTYPE, "device": DEVICE}
    if method_name == "DDPMV":
        return DDPMV(**common)
    if method_name == "DLPMEps":
        return DLPMEps(**common, alpha=model_alpha, n_trial_A=1, n_trial_G=1, reduce_type="mean")
    if method_name == "DLPMEpsOrig":
        return DLPMEpsOrigin(**common, alpha=model_alpha, loss_monte_carlo="mean",
                             monte_carlo_outer=1, monte_carlo_inner=1, lploss=2.0, scale="scale_preserving")
    raise ValueError(f"Unknown training method: {method_name}")


AUTHOR_SCRIPT = (
    "import os, sys, types\n"
    f"sys.path.insert(0, {str(VENDOR_ROOT)!r})\n"
    f"sys.path.insert(0, {str(Path(gendynamics.__file__).resolve().parents[1])!r})\n"
    f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
    "neptune = types.ModuleType('neptune')\n"
    "class _DummySeries:\n"
    "    def append(self, *args, **kwargs):\n"
    "        pass\n"
    "    def extend(self, *args, **kwargs):\n"
    "        pass\n"
    "class _DummyRun(dict):\n"
    "    def __getitem__(self, key):\n"
    "        return self.setdefault(key, _DummySeries())\n"
    "    def __setitem__(self, key, value):\n"
    "        dict.__setitem__(self, key, value)\n"
    "    def exists(self, key):\n"
    "        return key in self\n"
    "    def stop(self):\n"
    "        pass\n"
    "def _init_run(*args, **kwargs):\n"
    "    return _DummyRun()\n"
    "neptune.init_run = _init_run\n"
    "neptune_utils = types.ModuleType('neptune.utils')\n"
    "neptune_utils.stringify_unsupported = lambda x: x\n"
    "sys.modules['neptune'] = neptune\n"
    "sys.modules['neptune.utils'] = neptune_utils\n"
    "private_code = types.ModuleType('dlpm.private_code')\n"
    "private_code.Neptune_Project = ''\n"
    "private_code.Neptune_API_key = ''\n"
    "sys.modules['dlpm.private_code'] = private_code\n"
    "import bem.datasets.Data as data_mod\n"
    "from bem.datasets.Distributions import gen_sas as _vendor_gen_sas\n"
    "def _compat_gen_sas(*args, **kwargs):\n"
    "    alpha = kwargs.pop('alpha', args[0] if args else None)\n"
    "    size = kwargs.pop('size', None)\n"
    "    n_samples = int(kwargs.pop('n_samples', kwargs.pop('n', 0) or 0))\n"
    "    device = kwargs.pop('device', None)\n"
    "    isotropic = kwargs.pop('isotropic', True)\n"
    "    if size is None:\n"
    "        size = (n_samples, 2)\n"
    "    return _vendor_gen_sas(alpha=alpha, size=size, device=device, isotropic=isotropic)\n"
    "data_mod.gen_sas = _compat_gen_sas\n"
    "from toolkit.networks import AuthorMLP\n"
    "import dlpm.models.Model as model_mod\n"
    "model_mod.MLPModel = AuthorMLP\n"
    "from run import run_exp\n"
    "run_exp(os.environ['DLPM_CONFIG_DIR'])\n"
)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Run the standalone Shariatian et al. synthetic benchmark.")
    parser.add_argument("--output-root", type=Path, default=ARTIFACT_ROOT)
    parser.add_argument("--table-root", type=Path, default=TABLE_ROOT)
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS)
    parser.add_argument("--model-alphas", nargs="+", type=float, default=MODEL_ALPHAS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--skip-author", action="store_true", help="Skip the direct author-code baseline.")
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
    if not (VENDOR_ROOT / "dlpm" / "configs" / "2d_data.yml").is_file():
        parser.error("DLPM source is missing: run python -m toolkit.vendor dlpm first")
    sys.path.insert(0, str(VENDOR_ROOT))
    from dlpm.methods.GenerativeLevyProcess import GenerativeLevyProcess
    output_root = args.output_root.expanduser()
    table_root = args.table_root.expanduser()
    output_root.mkdir(parents=True, exist_ok=True)
    table_root.mkdir(parents=True, exist_ok=True)
    record_provenance(output_root, str(DEVICE))
    _write_json(output_root / "settings.json", {
        **vars(args), "output_root": str(output_root), "table_root": str(table_root),
        "vendor_root": str(VENDOR_ROOT), "vendor_revision": _git_revision(VENDOR_ROOT),
        "data_alpha": ALPHA_DATA, "data_scale": DATA_SCALE, "network": {"name": "mlp", "params": MLP_PARAMS},
        "ddim": {"checkpoint": "DDPMV", "eta": 0.0, "sample_steps": DIFFUSION_STEPS},
        "batch_size": BATCH_SIZE, "lr": LEARNING_RATE})

    seeds = list(range(args.n_seeds))
    model_alphas = list(args.model_alphas)
    methods = list(args.methods)

    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    print("[INFO] Shariatian et al. protocol with the common benchmark MLP")

    # base on our code
    rows = []
    total = len(methods) * len(model_alphas) * len(seeds)
    progress = tqdm(total=total, desc="[INFO] In-house models sweep")
    training_methods = list(dict.fromkeys("DDPMV" if name == "DDIMV" else name for name in methods))
    for method_name in training_methods:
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
                outputs = [name for name in methods if ("DDPMV" if name == "DDIMV" else name) == method_name]
                for output_name in outputs:
                    sampling_model = model
                    if output_name == "DDIMV":
                        sampling_model = DDPMV(
                            net=model._net, dim=2, n_steps=DIFFUSION_STEPS,
                            fdtype=FDTYPE, idtype=IDTYPE, device=DEVICE, sampler="ddim", eta=0.0)
                    random.seed(200_000 + seed)
                    np.random.seed(200_000 + seed)
                    torch.manual_seed(200_000 + seed)
                    with torch.no_grad():
                        x_gen = sampling_model.sample(int(x_eval.shape[0]))
                    rows.append({
                        "method": output_name,
                        "model_alpha": float(model_alpha),
                        "seed": int(seed),
                        "msle95": msle(x_eval, x_gen),
                        "loss_last": loss_last,
                        "n_steps": N_EPOCHS * int(np.ceil(TRAIN_SIZE / BATCH_SIZE)),
                    })
                    progress.update(1)
    progress.close()
    our_df = pd.DataFrame(rows).sort_values(["method", "model_alpha", "seed"]).reset_index(drop=True)
    our_df.to_csv(output_root / "inhouse_results.csv", index=False)

    # direct author's code call
    rows = []
    if not args.skip_author:
        total = len(model_alphas) * len(seeds)
        progress = tqdm(total=total, desc="[INFO] Author models sweep")
        for model_alpha in model_alphas:
            for seed in seeds:
                cmd = [
                    sys.executable,
                    "-c",
                    AUTHOR_SCRIPT,
                    "--config",
                    "2d_sas",
                    "--name",
                    f"author_sas_alpha_{model_alpha:.1f}_seed_{seed}".replace(".", "p"),
                    "--method",
                    "dlpm",
                    "--set_seed",
                    str(seed),
                    "--alpha",
                    str(float(model_alpha)),
                    "--epochs",
                    str(N_EPOCHS),
                    "--train_reverse_steps",
                    str(DIFFUSION_STEPS),
                    "--reverse_steps",
                    str(DIFFUSION_STEPS),
                    "--data_std",
                    str(float(DATA_SCALE)),
                    "--nsamples",
                    str(TRAIN_SIZE),
                    "--dataset",
                    "sas",
                    "--lr",
                    str(float(LEARNING_RATE)),
                    "--no_ema_eval",
                ]

                with tempfile.TemporaryDirectory(prefix="dlpm_author_", dir="/tmp") as tmpdir:
                    tmpdir = Path(tmpdir)
                    (tmpdir / "2d_sas.yml").write_text(yaml.safe_dump(build_vendor_params(model_alpha)))
                    mplconfig_dir = tmpdir / ".mplconfig"
                    mplconfig_dir.mkdir(parents=True, exist_ok=True)
                    (tmpdir / "prdc.py").write_text(
                        "def compute_prdc(*args, **kwargs):\n"
                        "    return {'precision': float('nan'), 'recall': float('nan'), 'density': float('nan'), 'coverage': float('nan')}\n"
                    )
                    (tmpdir / "pyemd.py").write_text(
                        "def emd(*args, **kwargs):\n"
                        "    return float('nan')\n"
                        "\n"
                        "def emd_samples(*args, **kwargs):\n"
                        "    return float('nan')\n"
                    )
                    env = os.environ.copy()
                    env["MPLCONFIGDIR"] = str(mplconfig_dir)
                    env["DLPM_CONFIG_DIR"] = str(tmpdir)
                    proc = subprocess.run(cmd, cwd=tmpdir, capture_output=True, text=True, env=env)
                    if proc.returncode != 0:
                        raise RuntimeError(
                            "Author reference subprocess failed.\n"
                            f"Command: {cmd}\n"
                            f"stdout:\n{proc.stdout}\n"
                            f"stderr:\n{proc.stderr}"
                        )

                    model_path_rel = None
                    for line in reversed(proc.stdout.splitlines()):
                        line = line.strip()
                        if line.startswith("(") and line.endswith(")"):
                            maybe_paths = ast.literal_eval(line)
                            if isinstance(maybe_paths, tuple) and len(maybe_paths) == 3:
                                model_path_rel = Path(maybe_paths[0])
                                break
                    if model_path_rel is None:
                        raise RuntimeError("Could not parse saved-model paths from vendor stdout.")
                    checkpoint = torch.load(tmpdir / model_path_rel, map_location=DEVICE, weights_only=False)

                    author_model = AuthorMLP(build_vendor_params(model_alpha)).to(DEVICE)
                    author_model.load_state_dict(checkpoint["model_parameters"])
                    author_model.eval()

                    sampler = GenerativeLevyProcess(
                        alpha=float(model_alpha),
                        device=DEVICE,
                        reverse_steps=DIFFUSION_STEPS,
                        rescale_timesteps=True,
                        isotropic=True,
                        scale="scale_preserving",
                    )
                    x_eval = sample_target_sas(EVAL_SIZE, 100_000 + seed)
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed)
                    with torch.no_grad():
                        x_gen = sampler.p_sample_loop(author_model, shape=(int(x_eval.shape[0]), 1, int(x_eval.shape[1])), progress=False)
                    if x_gen.ndim == 3 and x_gen.shape[1] == 1:
                        x_gen = x_gen.squeeze(1)

                loss_last = float("nan")
                for line in reversed(proc.stdout.splitlines()):
                    line = line.strip()
                    if line.startswith("epoch_loss "):
                        loss_last = float(line.split()[-1])
                        break

                rows.append(
                    {
                        "method": AUTHOR_METHOD,
                        "model_alpha": float(model_alpha),
                        "seed": int(seed),
                        "msle95": msle(x_eval, x_gen),
                        "loss_last": loss_last,
                        "n_steps": int(checkpoint["steps"]),
                    }
                )
                progress.update(1)
        progress.close()
    author_df = pd.DataFrame(rows, columns=RESULT_COLUMNS).sort_values(["method", "model_alpha", "seed"]).reset_index(drop=True)
    author_df.to_csv(output_root / "author_results.csv", index=False)

    combined_df = pd.concat([our_df, author_df], ignore_index=True)
    combined_df.to_csv(output_root / "results.csv", index=False)
    summary_df = (
        combined_df.groupby(["model_alpha", "method"], as_index=False)
        .agg(msle95_mean=("msle95", "mean"), msle95_std=("msle95", "std"))
        .sort_values(["model_alpha", "method"])
        .reset_index(drop=True)
    )
    summary_df.to_csv(output_root / "summary.csv", index=False)

    row_labels = [METHOD_LABELS[method] for method in methods]
    if not args.skip_author:
        row_labels.append(METHOD_LABELS[AUTHOR_METHOD])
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
        r"\caption{Shariatian et al. (2025) protocol with the common benchmark MLP, including the author-code baseline. Paper values retain the original architecture. Lower $\mathrm{MSLE}_{0.95}$ is better.}",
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
