"""Plot tail metrics and summarize image rare-class recovery."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


STYLES = {
    "ddpm_v": ("DDPM-V", "tab:orange", ":", "o"),
    "ddim_v": ("DDIM-V", "tab:red", "--", "v"),
    "dlpm_eps_zero": ("DLPM (zero)", "tab:blue", "-", "^"),
    "dlpm_eps": ("DLPM", "tab:blue", "-", "^"),
    "tedm_origin_zero": ("t-EDM (zero)", "tab:green", "-", "D"),
    "tedm_origin": ("t-EDM", "tab:green", "-", "D"),
    "gaussian_flow_linear": ("Linear Gaussian flow", "tab:purple", ":", "s"),
    "test_test": ("Test-test", "0.3", "--", None),
}
LEGEND_COLUMNS = (("dlpm_eps_zero", "tedm_origin_zero", "gaussian_flow_linear", "ddpm_v", "ddim_v"),
                  ("dlpm_eps", "tedm_origin", "test_test"))


def plot_example(samples: dict, output: Path) -> None:
    figure = plt.figure(figsize=(11, 6), layout="constrained")
    grid = figure.add_gridspec(2, 4)
    arrays = {name: values.detach().cpu().numpy() for name, values in samples.items()}
    limit = float(np.quantile(np.abs(arrays["Reference"]), 0.985))
    colors = {"Reference": "black", "DDPM-V": "tab:orange", "DLPM": "tab:blue",
              "DLPM (zero)": "tab:purple", "Test-test": "0.6"}
    for column, name in enumerate(("Reference", "DDPM-V", "DLPM", "DLPM (zero)")):
        values = arrays[name]
        axis = figure.add_subplot(grid[0, column])
        axis.scatter(*values[:1500].T, s=3, alpha=0.35, color=colors[name], rasterized=True)
        outside = (np.abs(values).max(axis=1) > limit).mean()
        axis.set(title=f"{name}\n{100 * outside:.1f}% outside view", xlim=(-limit, limit), ylim=(-limit, limit),
                 xlabel="$x_1$", aspect="equal")
        if column == 0:
            axis.set_ylabel("$x_2$")
    axis = figure.add_subplot(grid[1, :])
    reference_max = np.abs(arrays["Reference"]).max(axis=1)
    thresholds = np.geomspace(np.quantile(reference_max, 0.5), np.quantile(reference_max, 0.995), 100)
    for name, values in arrays.items():
        maxima = np.sort(np.abs(values).max(axis=1))
        survival = (len(maxima) - np.searchsorted(maxima, thresholds, side="right")) / len(maxima)
        axis.loglog(thresholds, np.where(survival > 0, survival, np.nan), label=name, color=colors[name],
                    linestyle="--" if name in {"DLPM (zero)", "Test-test"} else "-")
    axis.axhline(1 / len(reference_max), color="0.7", linestyle=":", linewidth=1)
    axis.set(xlabel=r"Threshold $r$", ylabel=r"$P(\max_j |X_j| > r)$", ylim=(0.5 / len(reference_max), 1))
    axis.grid(alpha=0.2)
    axis.legend(ncol=5, fontsize=9)
    figure.suptitle("Inspect both structure and tail mass; dotted line: one evaluation sample")
    figure.savefig(output, dpi=160)
    plt.close(figure)


def model_legends(figure, handles: dict) -> None:
    for anchor, methods in zip((0.08, 0.62), LEGEND_COLUMNS):
        selected = [handles[method] for method in methods if method in handles]
        if selected:
            figure.legend(handles=selected, loc="upper left", bbox_to_anchor=(anchor, -0.01),
                          frameon=False, fontsize=9, borderaxespad=0)


def tce_ylim(axis, curves: dict) -> None:
    """Keep controls visible while limiting the influence of failing model curves."""
    peaks = {name: float(np.max(np.asarray(values))) for name, values in curves.items()}
    model_peaks = [value for name, value in peaks.items() if name != "test_test"]
    controls = max((value for name, value in peaks.items() if name.endswith("_zero") or name == "test_test"), default=0)
    upper = min(1.05 * max(model_peaks), 1.25 * float(np.median(model_peaks)))
    upper = max(upper, 1.05 * controls)
    axis.set_ylim(0, upper if upper > 0 else 1)
    if max(model_peaks) > upper:
        axis.text(0.98, 0.98, "High values clipped", transform=axis.transAxes, ha="right", va="top",
                  fontsize=7, color="0.4", bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})


def _image_table(config: dict, result: dict, output: Path) -> list[Path]:
    summary = result["label_metrics"]
    if "rare_recovery_valid" not in summary:
        raise ValueError("Image metrics use the old label probe; rerun image evaluation")
    report_recovery = summary["rare_recovery_valid"]
    rows = []
    for method in STYLES:
        if method == "test_test" or method.endswith("_zero"):
            continue
        values = summary["methods"][method]
        row = [STYLES[method][0]]
        if report_recovery:
            row.append(f"{values['rare_recovery_pct']:.1f}")
        rows.append([*row, f"{values['label_tv_pct']:.1f}"])

    path = output / f"{config['run']['name']}__label_recovery__table.tex"
    tex_rows = "\n".join("    " + " & ".join(row) + r" \\" for row in rows)
    columns = "lrr" if report_recovery else "lr"
    header = "Model & Rare $\\uparrow$ (\\%) & TV $\\downarrow$ (pp)" if report_recovery else "Model & TV $\\downarrow$ (pp)"
    reference = "Reference target & 100.0 & 0.0" if report_recovery else "Reference target & 0.0"
    caption = ("Rare recovery uses validated, quality-filtered rare labels relative to accepted real-test rare mass. "
               if report_recovery else "Rare recovery is omitted because the label evaluator failed its reliability checks. ")
    caption += "TV compares predicted class frequencies."
    provenance = result.get("source_metrics")
    source_note = (f"% Evaluation artifact: {provenance['path']}\n% SHA256: {provenance['sha256']}\n"
                   if provenance else "")
    table = (
        "\\providecommand{\\CIFARTableWidth}{\\linewidth}\n\\begin{table}[t]\n  \\centering\n"
        f"  \\resizebox{{\\CIFARTableWidth}}{{!}}{{%\n  \\begin{{tabular}}{{{columns}}}\n    \\toprule\n"
        f"    {header} \\\\\n"
        f"    \\midrule\n    {reference} \\\\\n    \\midrule\n" + tex_rows + "\n    \\bottomrule\n  \\end{tabular}%\n  }\n"
        f"  \\caption{{{caption}}}\n"
        "  \\label{tab:cifar-label-recovery}\n\\end{table}\n"
    )
    path.write_text(source_note + table, encoding="utf-8")
    return [path]


def _tabular_plots(config: dict, result: dict, output: Path) -> list[Path]:
    quantiles = 1 - result["probabilities"]
    methods = result["methods"]
    paths = []
    for key, ylabel in (
        ("coordinate_tce", "Coordinate TCE"),
        ("maximum_event_tce", "Maximum-event TCE"),
    ):
        figure, axis = plt.subplots(figsize=(4.5, 4.05))
        handles = {}
        for method, (label, color, linestyle, marker) in STYLES.items():
            handles[method], = axis.plot(
                quantiles, methods[method][key], label=label, color=color, linestyle=linestyle,
                marker=marker, markevery=max(1, len(quantiles) // 5), markersize=7.5,
                markerfacecolor="none" if method.endswith("_zero") else color,
                markeredgecolor=color, markeredgewidth=1.2, linewidth=3, alpha=0.7)
        axis.set(xscale="logit", xlabel="Reference quantile", ylabel=ylabel)
        tce_ylim(axis, {name: values[key] for name, values in methods.items()})
        axis.tick_params(axis="x", labelrotation=45)
        plt.setp(axis.get_xticklabels(), ha="right")
        axis.grid(axis="y", alpha=0.2)
        figure.tight_layout()
        model_legends(figure, handles)
        path = output / f"{config['run']['name']}__{key}__curve.pdf"
        figure.savefig(path, bbox_inches="tight")
        plt.close(figure)
        paths.append(path)

    figure, axis = plt.subplots(figsize=(3.78, 3.24))
    bar_labels = {"ddpm_v": "DDPM", "ddim_v": "DDIM", "dlpm_eps_zero": "DLPM-0", "dlpm_eps": "DLPM",
                  "tedm_origin_zero": "t-EDM-0", "tedm_origin": "t-EDM", "gaussian_flow_linear": "Lin. flow"}
    values = [methods[method]["mmd2"] for method in bar_labels]
    if not np.all(np.isfinite(values)) or min(values) <= 0:
        raise ValueError("Log-scale MMD² plot requires finite, positive values")
    for index, method in enumerate(bar_labels):
        _, color, linestyle, _ = STYLES[method]
        axis.bar(index, methods[method]["mmd2"], width=0.52, alpha=0.7,
                 facecolor="none" if method.endswith("_zero") else color,
                 edgecolor=color, linewidth=1.5, linestyle=linestyle)
    axis.set_yscale("log")
    axis.set_ylabel("MMD²", fontsize=11)
    axis.set_xticks(np.arange(len(bar_labels)), bar_labels.values())
    axis.tick_params(axis="both", labelsize=11)
    axis.tick_params(axis="x", labelrotation=45)
    plt.setp(axis.get_xticklabels(), ha="right")
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    path = output / f"{config['run']['name']}__mmd2__barplot.pdf"
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    paths.append(path)
    return paths


def plot_dataset(config: dict, result: dict) -> list[Path]:
    """Render figures or tables from saved evaluation values only."""
    image = config["dataset"]["kind"] == "image"
    methods = result["label_metrics"]["methods"] if image else result["methods"]
    missing = set(STYLES) - ({"test_test"} if image else set()) - set(methods)
    if missing:
        raise ValueError(f"Evaluation lacks {sorted(missing)}; rerun make evaluate before make figure")
    root = Path(__file__).resolve().parents[1]
    output = root / ("tables" if image else "figures")
    output.mkdir(parents=True, exist_ok=True)
    return _image_table(config, result, output) if image else _tabular_plots(config, result, output)
