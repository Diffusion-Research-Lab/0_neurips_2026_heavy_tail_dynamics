"""Plot tail metrics and summarize image rare-class recovery."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


STYLES = {
    "ddpm_v": ("DDPM-V", "tab:orange", ":", "o"),
    "ddim_v": ("DDIM-V", "tab:red", "--", "v"),
    "dlpm_eps_zero": ("DLPM-Eps (zero)", "tab:blue", "-", "^"),
    "dlpm_eps": ("DLPM-Eps", "tab:blue", "-", "^"),
    "tedm_origin_zero": ("t-EDM (zero)", "tab:green", "-", "D"),
    "tedm_origin": ("t-EDM", "tab:green", "-", "D"),
    "gaussian_flow_linear": ("Linear Gaussian flow", "tab:purple", ":", "s"),
    "test_test": ("Test-test", "0.3", "--", None),
}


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

    imagenet = config.get("dataset", {}).get("name") == "imagenet_lt"
    width_macro = "ImageNetTableWidth" if imagenet else "CIFARTableWidth"
    table_label = "imagenet" if imagenet else "cifar"
    path = output / f"{config['run']['name']}__label_recovery__table.tex"
    tex_rows = "\n".join("    " + " & ".join(row) + r" \\" for row in rows)
    columns = "lrr" if report_recovery else "lr"
    header = "Model & Rare $\\uparrow$ (\\%) & TV $\\downarrow$ (pp)" if report_recovery else "Model & TV $\\downarrow$ (pp)"
    reference = "Reference target & 100.0 & 0.0" if report_recovery else "Reference target & 0.0"
    caption = ("Rare recovery uses validated, quality-filtered rare labels relative to accepted real-test rare mass. "
               if report_recovery else "Rare recovery is omitted because the label evaluator failed its reliability checks. ")
    caption += "TV compares predicted class frequencies."
    if summary.get("reference_prior") == "train":
        caption += " Real-reference frequencies are weighted to the training class prior."
    path.write_text(
        f"\\providecommand{{\\{width_macro}}}{{\\linewidth}}\n\\begin{{table}}[t]\n  \\centering\n"
        f"  \\resizebox{{\\{width_macro}}}{{!}}{{%\n  \\begin{{tabular}}{{{columns}}}\n    \\toprule\n"
        f"    {header} \\\\\n"
        f"    \\midrule\n    {reference} \\\\\n    \\midrule\n" + tex_rows + "\n    \\bottomrule\n  \\end{tabular}%\n  }\n"
        f"  \\caption{{{caption}}}\n"
        f"  \\label{{tab:{table_label}-label-recovery}}\n\\end{{table}}\n",
        encoding="utf-8",
    )
    return [path]


def _tabular_plots(config: dict, result: dict, output: Path) -> list[Path]:
    probabilities = result["probabilities"]
    quantiles = 1 - probabilities
    methods = result["methods"]
    paths = []
    for key, ylabel, suffix in (
        ("coordinate_tce", "Coordinate TCE", "coordinate_tce"),
        ("maximum_event_tce", "Maximum-event TCE", "maximum_event_tce"),
    ):
        figure, axis = plt.subplots(figsize=(4.5, 4.05))
        for method, (label, color, linestyle, marker) in STYLES.items():
            axis.plot(quantiles, methods[method][key], label=label, color=color, linestyle=linestyle,
                      marker=marker, markevery=max(1, len(quantiles) // 5), markersize=7.5,
                      markerfacecolor="none" if method.endswith("_zero") else color,
                      markeredgecolor=color, markeredgewidth=1.2, linewidth=3, alpha=0.7)
        axis.set(xscale="logit", xlabel="Reference quantile", ylabel=ylabel)
        axis.set_ylim(bottom=0)
        axis.tick_params(axis="x", labelrotation=45)
        plt.setp(axis.get_xticklabels(), ha="right")
        axis.grid(axis="y", alpha=0.2)
        axis.legend(frameon=False, ncol=2, fontsize=9)
        figure.tight_layout()
        path = output / f"{config['run']['name']}__{suffix}__curve.pdf"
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
        raise ValueError(f"Evaluation lacks {sorted(missing)}; rerun make evaluate before make polish")
    root = Path(__file__).resolve().parents[1]
    output = root / ("_tables" if image else "_figures")
    output.mkdir(parents=True, exist_ok=True)
    if image:
        paths = _image_table(config, result, output)
        for old in ("__label_recovery__table.pdf", "__label_recovery__table.tex", "__class_frequency__plot.pdf"):
            (root / "_figures" / f"{config['run']['name']}{old}").unlink(missing_ok=True)
        return paths
    return _tabular_plots(config, result, output)
