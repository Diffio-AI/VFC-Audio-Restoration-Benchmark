import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SUMMARY_ROWS = {"__mean__", "__median__", "__std__"}
PLOT_DIRNAME = "plots"


def display_name(mode_name: str) -> str:
    if mode_name == "original":
        return "Original"
    if mode_name == "adobe_podcast":
        return "Adobe Podcast"
    if mode_name == "diffio_3_5":
        return "Diffio.ai 3.5"
    return mode_name.replace("_", " ")


def mode_color(mode_name: str) -> str:
    if mode_name == "original":
        return "#6b7280"
    if mode_name == "adobe_podcast":
        return "#d97706"
    if mode_name == "diffio_3_5":
        return "#0f766e"
    return "#2563eb"


def read_single_metric_csv(path: Path) -> tuple[list[str], dict[str, list[float]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        mode_names = [name for name in reader.fieldnames if name != "filename"]
        values_by_mode = {mode_name: [] for mode_name in mode_names}
        for row in reader:
            if row["filename"] in SUMMARY_ROWS:
                continue
            for mode_name in mode_names:
                values_by_mode[mode_name].append(float(row[mode_name]))
    return mode_names, values_by_mode


def read_dnsmos_csv(path: Path) -> tuple[list[str], dict[str, dict[str, list[float]]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        metric_names = ["p808_mos", "sig", "bak", "ovr"]
        mode_names = []
        for field in reader.fieldnames or []:
            if field == "filename":
                continue
            for metric_name in metric_names:
                suffix = f"_{metric_name}"
                if field.endswith(suffix):
                    mode_names.append(field[: -len(suffix)])
                    break
        mode_names = list(dict.fromkeys(mode_names))
        values_by_mode = {
            mode_name: {metric_name: [] for metric_name in metric_names}
            for mode_name in mode_names
        }
        for row in reader:
            if row["filename"] in SUMMARY_ROWS:
                continue
            for mode_name in mode_names:
                for metric_name in metric_names:
                    values_by_mode[mode_name][metric_name].append(float(row[f"{mode_name}_{metric_name}"]))
    return mode_names, values_by_mode


def plot_leaderboard_summary(
    plot_dir: Path,
    mode_names: list[str],
    scoreq_values: dict[str, list[float]],
    wer_values: dict[str, list[float]],
    dnsmos_values: dict[str, dict[str, list[float]]],
) -> Path:
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    all_labels = [display_name(mode_name) for mode_name in mode_names]
    all_colors = [mode_color(mode_name) for mode_name in mode_names]
    wer_mode_names = [mode_name for mode_name in mode_names if mode_name != "original"]
    wer_labels = [display_name(mode_name) for mode_name in wer_mode_names]
    wer_colors = [mode_color(mode_name) for mode_name in wer_mode_names]

    panels = [
        ("SCOREQ Mean", mode_names, [np.mean(scoreq_values[mode_name]) for mode_name in mode_names], all_labels, all_colors, "Higher is better"),
        ("WER Mean", wer_mode_names, [np.mean(wer_values[mode_name]) for mode_name in wer_mode_names], wer_labels, wer_colors, "Lower is better"),
        ("DNSMOS OVR Mean", mode_names, [np.mean(dnsmos_values[mode_name]["ovr"]) for mode_name in mode_names], all_labels, all_colors, "Higher is better"),
    ]

    for axis, (title, panel_modes, values, labels, colors, subtitle) in zip(axes, panels):
        x_positions = np.arange(len(panel_modes))
        bars = axis.bar(x_positions, values, color=colors, width=0.7)
        axis.set_title(title)
        axis.set_xticks(x_positions, labels, rotation=15, ha="right")
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        axis.text(0.02, 0.95, subtitle, transform=axis.transAxes, va="top", fontsize=9, color="#374151")
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.2f}", ha="center", va="bottom", fontsize=9)

    figure.suptitle("Benchmark Summary")
    figure.tight_layout()
    output_path = plot_dir / "leaderboard_summary.png"
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output_path


def plot_metric_distributions(
    plot_dir: Path,
    mode_names: list[str],
    scoreq_values: dict[str, list[float]],
    wer_values: dict[str, list[float]],
    dnsmos_values: dict[str, dict[str, list[float]]],
) -> Path:
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    all_labels = [display_name(mode_name) for mode_name in mode_names]
    all_colors = [mode_color(mode_name) for mode_name in mode_names]
    wer_mode_names = [mode_name for mode_name in mode_names if mode_name != "original"]
    wer_labels = [display_name(mode_name) for mode_name in wer_mode_names]
    wer_colors = [mode_color(mode_name) for mode_name in wer_mode_names]
    distributions = [
        ("SCOREQ Distribution", [scoreq_values[mode_name] for mode_name in mode_names], all_labels, all_colors),
        ("WER Distribution", [wer_values[mode_name] for mode_name in wer_mode_names], wer_labels, wer_colors),
        ("DNSMOS OVR Distribution", [dnsmos_values[mode_name]["ovr"] for mode_name in mode_names], all_labels, all_colors),
    ]

    for axis, (title, values, labels, colors) in zip(axes, distributions):
        box = axis.boxplot(values, patch_artist=True, tick_labels=labels, showfliers=False)
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        for median in box["medians"]:
            median.set_color("#111827")
            median.set_linewidth(1.5)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        axis.tick_params(axis="x", rotation=15)

    figure.suptitle("Per-File Metric Distributions")
    figure.tight_layout()
    output_path = plot_dir / "metric_distributions.png"
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output_path


def plot_relative_improvement(
    plot_dir: Path,
    mode_names: list[str],
    scoreq_values: dict[str, list[float]],
    wer_values: dict[str, list[float]],
    dnsmos_values: dict[str, dict[str, list[float]]],
) -> Path:
    submission_modes = [mode_name for mode_name in mode_names if mode_name != "original"]
    metrics = ["SCOREQ", "WER", "DNSMOS p808", "DNSMOS SIG", "DNSMOS BAK", "DNSMOS OVR"]
    heatmap = np.zeros((len(submission_modes), len(metrics)), dtype=float)

    baseline_scoreq = np.mean(scoreq_values["original"])
    baseline_wer = np.mean(wer_values["original"])
    baseline_dnsmos = {
        metric_name: np.mean(dnsmos_values["original"][metric_name])
        for metric_name in ("p808_mos", "sig", "bak", "ovr")
    }

    for row_index, mode_name in enumerate(submission_modes):
        heatmap[row_index, 0] = np.mean(scoreq_values[mode_name]) - baseline_scoreq
        heatmap[row_index, 1] = baseline_wer - np.mean(wer_values[mode_name])
        heatmap[row_index, 2] = np.mean(dnsmos_values[mode_name]["p808_mos"]) - baseline_dnsmos["p808_mos"]
        heatmap[row_index, 3] = np.mean(dnsmos_values[mode_name]["sig"]) - baseline_dnsmos["sig"]
        heatmap[row_index, 4] = np.mean(dnsmos_values[mode_name]["bak"]) - baseline_dnsmos["bak"]
        heatmap[row_index, 5] = np.mean(dnsmos_values[mode_name]["ovr"]) - baseline_dnsmos["ovr"]

    figure, axis = plt.subplots(figsize=(10, 3.5))
    image = axis.imshow(heatmap, cmap="RdYlGn", aspect="auto")
    axis.set_title("Mean Improvement Relative To Original")
    axis.set_xticks(np.arange(len(metrics)), metrics, rotation=20, ha="right")
    axis.set_yticks(np.arange(len(submission_modes)), [display_name(mode_name) for mode_name in submission_modes])
    for row_index in range(heatmap.shape[0]):
        for column_index in range(heatmap.shape[1]):
            axis.text(column_index, row_index, f"{heatmap[row_index, column_index]:+.2f}", ha="center", va="center", fontsize=9)
    colorbar = figure.colorbar(image, ax=axis, shrink=0.9)
    colorbar.set_label("Positive is better")
    figure.tight_layout()
    output_path = plot_dir / "relative_improvement_heatmap.png"
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output_path


def main() -> None:
    benchmark_root = Path(__file__).resolve().parent
    plot_dir = benchmark_root / PLOT_DIRNAME
    plot_dir.mkdir(exist_ok=True)

    scoreq_modes, scoreq_values = read_single_metric_csv(benchmark_root / "scores.csv")
    wer_modes, wer_values = read_single_metric_csv(benchmark_root / "wer.csv")
    dnsmos_modes, dnsmos_values = read_dnsmos_csv(benchmark_root / "dnsmos.csv")

    assert scoreq_modes == wer_modes == dnsmos_modes, "Metric CSV mode columns are out of sync"
    mode_names = scoreq_modes

    created = [
        plot_leaderboard_summary(plot_dir, mode_names, scoreq_values, wer_values, dnsmos_values),
        plot_metric_distributions(plot_dir, mode_names, scoreq_values, wer_values, dnsmos_values),
        plot_relative_improvement(plot_dir, mode_names, scoreq_values, wer_values, dnsmos_values),
    ]

    print(f"Wrote plot directory: {plot_dir}")
    for path in created:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
