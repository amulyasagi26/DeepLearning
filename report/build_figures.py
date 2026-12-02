"""Rebuild report figures from saved measurements; no training or inference.

Run from any working directory with the project's Python environment:
    .venv/bin/python report/build_figures.py

Sources: reports/reliability-run1/{test_results.csv,*/history.csv,
                                  confusion_*_none.csv}
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
import tempfile

# Matplotlib may otherwise try to write to a cache outside the workspace.
_mpl_cache = tempfile.TemporaryDirectory(prefix="fashion-mnist-report-mpl-")
os.environ["MPLCONFIGDIR"] = _mpl_cache.name
os.environ["XDG_CACHE_HOME"] = _mpl_cache.name

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "reliability-run1"
OUTPUT = Path(__file__).resolve().parent / "figures"
MODELS = ("clean", "marked", "reliability_75", "reliability_50")
MODEL_NAMES = ("Clean", "100% matching", "75% matching", "50% matching")
CONDITIONS = ("none", "matching", "wrong", "random_wrong")
CONDITION_NAMES = ("No marker", "Matching marker", "Cyclic wrong", "Random wrong")
COLORS = ("#0072B2", "#009E73", "#D55E00", "#AA67A5")


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save(figure: plt.Figure, name: str) -> None:
    for extension in ("pdf", "png"):
        path = OUTPUT / f"{name}.{extension}"
        figure.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
        print(path.relative_to(ROOT))
    plt.close(figure)


def accuracy_comparison() -> None:
    measurements = rows(SOURCE / "test_results.csv")
    lookup = {(row["model"], row["condition"]): row for row in measurements}
    expected = {(model, condition) for model in MODELS for condition in CONDITIONS}
    if set(lookup) != expected or len(measurements) != len(expected):
        raise ValueError("Expected exactly one saved result for each of 16 conditions")
    if any(int(row["images"]) != 10_000 for row in measurements):
        raise ValueError("Every test condition must contain 10,000 images")

    figure, axis = plt.subplots(figsize=(6.5, 3.35))
    positions = np.arange(len(MODELS))
    width = 0.19
    for index, (condition, name, color) in enumerate(
        zip(CONDITIONS, CONDITION_NAMES, COLORS, strict=True)
    ):
        values = [100 * float(lookup[(model, condition)]["accuracy"]) for model in MODELS]
        bars = axis.bar(
            positions + (index - 1.5) * width,
            values,
            width,
            label=name,
            color=color,
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )
        axis.bar_label(bars, labels=[f"{value:.1f}" for value in values], fontsize=6.5, padding=2)
    axis.set_xticks(positions, MODEL_NAMES)
    axis.set_xlabel("Training marker condition")
    axis.set_ylabel("Test accuracy (%)")
    axis.set_ylim(0, 108)
    axis.set_yticks(np.arange(0, 101, 20))
    axis.grid(axis="y", alpha=0.25, zorder=0)
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False, fontsize=7.5)
    figure.tight_layout(pad=0.7)
    save(figure, "accuracy_comparison")


def learning_dynamics() -> None:
    figure, axes = plt.subplots(2, 2, figsize=(6.5, 4.45), sharex=True, sharey=True)
    validation_labels = ("unmarked", "100% matching", "75% matching", "50% matching")
    for index, (axis, model, name, validation_label) in enumerate(
        zip(axes.flat, MODELS, MODEL_NAMES, validation_labels, strict=True)
    ):
        history = rows(SOURCE / model / "history.csv")
        epochs = [int(row["epoch"]) for row in history]
        if epochs != [1, 2, 3, 4, 5]:
            raise ValueError(f"Expected five consecutive epochs for {model}")
        train = [100 * float(row["train_accuracy"]) for row in history]
        validation = [100 * float(row["validation_accuracy"]) for row in history]
        axis.plot(epochs, train, color=COLORS[0], marker="o", markersize=3.5, label="Training")
        axis.plot(
            epochs,
            validation,
            color=COLORS[2],
            marker="s",
            markersize=3.5,
            linestyle="--",
            label="Validation",
        )
        axis.set_title(f"({chr(97 + index)}) {name}\nValidation: {validation_label}", fontsize=9, pad=6)
        axis.set_xticks(epochs)
        axis.set_xlim(0.85, 5.15)
        axis.set_ylim(78, 101)
        axis.yaxis.set_major_locator(MultipleLocator(5))
        axis.grid(alpha=0.2)
        if index >= 2:
            axis.set_xlabel("Epoch")
        if index % 2 == 0:
            axis.set_ylabel("Accuracy (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.01))
    figure.tight_layout(rect=(0, 0, 1, 0.94), pad=0.8, h_pad=1.25, w_pad=1.4)
    save(figure, "learning_dynamics")


def unmarked_class_recall() -> None:
    recall_rows = []
    classes = None
    summary = []
    for model, name in zip(MODELS, MODEL_NAMES, strict=True):
        with (SOURCE / f"confusion_{model}_none.csv").open(newline="", encoding="utf-8") as stream:
            reader = csv.reader(stream)
            header = next(reader)[1:]
            body = list(reader)
        if classes is None:
            classes = header
        if header != classes or [row[0] for row in body] != classes:
            raise ValueError(f"Class order differs in the saved {model} confusion matrix")
        counts = np.array([[int(value) for value in row[1:]] for row in body])
        if counts.shape != (10, 10) or not np.all(counts.sum(axis=1) == 1000):
            raise ValueError(f"Expected 1,000 test images per class for {model}")
        recall = 100 * counts.diagonal() / counts.sum(axis=1)
        recall_rows.append(recall)
        summary.append((name, recall))

    values = np.array(recall_rows)
    figure, axis = plt.subplots(figsize=(6.5, 2.55))
    heatmap = axis.imshow(values, vmin=0, vmax=100, cmap="Blues", aspect="auto")
    display_classes = [label.replace("T-shirt/top", "T-shirt/\ntop").replace("Ankle boot", "Ankle\nboot") for label in classes]
    axis.set_xticks(np.arange(10), display_classes, fontsize=7.3)
    axis.set_yticks(np.arange(4), MODEL_NAMES, fontsize=8)
    axis.set_xlabel("True clothing class (1,000 unmarked test images per class)", fontsize=8)
    axis.tick_params(axis="both", which="both", length=0)
    for row in range(4):
        for column in range(10):
            value = values[row, column]
            axis.text(
                column,
                row,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=7.3,
                color="white" if value >= 60 else "#1B2631",
            )
    axis.set_xticks(np.arange(-0.5, 10, 1), minor=True)
    axis.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=1)
    colorbar = figure.colorbar(heatmap, ax=axis, fraction=0.035, pad=0.025)
    colorbar.set_label("Recall (%)", fontsize=8)
    colorbar.ax.tick_params(labelsize=7)
    figure.tight_layout(pad=0.5)
    save(figure, "unmarked_class_recall")
    for name, recall in summary:
        print(f"{name} unmarked recalls (%): " + ", ".join(f"{value:.1f}" for value in recall))


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.65,
            "lines.linewidth": 1.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.pad_inches": 0.06,
        }
    )
    accuracy_comparison()
    learning_dynamics()
    unmarked_class_recall()


if __name__ == "__main__":
    main()
