"""Draw the documentation figures from docs/results.json and synthetic signals.

    python scripts/make_figures.py

Matplotlib is installed with CatBoost, so no extra dependency is needed.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import hilbert

from factory_doctor.config import FS, N
from factory_doctor.signal_processing.spectral import magnitude

DOCS = Path(__file__).resolve().parents[1] / "docs"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac"])
CLASS_NAMES = {"bearing_fault": "Bearing fault", "healthy": "Healthy", "imbalance": "Imbalance",
               "looseness": "Looseness", "misalignment": "Misalignment"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "axes.titlelocation": "left",
    "grid.color": GRID, "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
})


def save(fig, name: str) -> None:
    fig.savefig(DOCS / "figures" / name, dpi=160, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


def heading(fig, title: str, subtitle: str, top: float) -> None:
    fig.text(0.01, top, title, fontsize=14, fontweight="bold", va="bottom")
    fig.text(0.01, top - .012, subtitle, fontsize=10, color=MUTED, va="top")


def synthetic_signals(shaft_hz: float, outer_race_order: float) -> dict[str, np.ndarray]:
    """Idealized textbook signatures. Not recorded data, and not used for evaluation."""
    t = np.arange(N) / FS
    rng = np.random.default_rng(3)

    def orders(**amplitude):
        return sum(a * np.sin(2 * np.pi * float(k[1:].replace("_", ".")) * shaft_hz * t + i)
                   for i, (k, a) in enumerate(amplitude.items()))

    since_impact = np.mod(t, 1 / (outer_race_order * shaft_hz))
    impacts = .55 * np.exp(-since_impact / .003) * np.sin(2 * np.pi * 700 * since_impact)
    clean = {
        "healthy": orders(x1=.05, x2=.02),
        "imbalance": orders(x1=.40, x2=.02),
        "misalignment": orders(x1=.15, x2=.32, x3=.12),
        "looseness": orders(x0_5=.08, x1=.15, x1_5=.07, x2=.13, x2_5=.06, x3=.12, x4=.10, x5=.09, x6=.08, x7=.06, x8=.05),
        "bearing_fault": orders(x1=.05, x2=.02) + impacts,
    }
    return {name: signal + rng.normal(0, .03, N) for name, signal in clean.items()}


def fault_signatures() -> None:
    shaft_hz, outer_race_order = 29.0, 3.4
    signals = synthetic_signals(shaft_hz, outer_race_order)
    freqs = np.fft.rfftfreq(N, 1 / FS)
    order_axis = freqs / shaft_hz
    fig, axes = plt.subplots(5, 3, figsize=(11, 8.6), sharex="col", sharey="col", gridspec_kw={"wspace": .16, "hspace": .28})
    for row, (name, x) in zip(axes, signals.items()):
        spectrum = 2 / N * magnitude(np.fft.rfft(x))
        band = np.fft.rfft(x) * ((freqs >= 400) & (freqs <= 1000))
        envelope = magnitude(hilbert(np.fft.irfft(band, n=N)))
        envelope_spectrum = 2 / N * magnitude(np.fft.rfft(envelope - envelope.mean()))
        row[0].plot(np.arange(N) / FS * 1000, x, color=BLUE, lw=.9)
        row[1].plot(order_axis, spectrum, color=BLUE, lw=1.4)
        row[2].plot(order_axis, envelope_spectrum, color=BLUE, lw=1.4)
        for k in (1, 2, 3):
            row[2].axvline(k * outer_race_order, color=ORANGE, lw=1, ls=(0, (3, 3)), zorder=0)
        row[0].set_ylabel(CLASS_NAMES[name], color=INK, fontsize=11, labelpad=8)
        for ax in row:
            ax.grid(axis="x", lw=.7)
    axes[0, 0].set(title="Waveform (g)", xlim=(0, 200))
    axes[0, 1].set(title="Amplitude spectrum (g)", xlim=(0, 10.5), xticks=range(0, 11))
    axes[0, 2].set(title="Envelope spectrum, 400–1000 Hz (g)", xlim=(0, 12), xticks=range(0, 13, 2))
    axes[0, 2].text(outer_race_order + .25, .07, "outer-race\ndefect rate", color=MUTED, fontsize=8.5, va="center")
    for ax, label in zip(axes[-1], ("Time (ms)", "Shaft orders (multiples of running speed)", "Shaft orders")):
        ax.set_xlabel(label)
    heading(fig, "Each fault leaves a different physical signature",
            "Synthetic signals at 1,740 rpm. Bearing impacts barely show in the ordinary spectrum "
            "but stand out in the envelope spectrum.", .955)
    save(fig, "fault_signatures.png")


def feature_groups(results: dict) -> None:
    rows = results["feature_groups"]["rows"]
    values = np.array([[*r["class_f1"], r["macro_f1"]] for r in rows])
    columns = [CLASS_NAMES[c] for c in results["class_order"]] + ["Macro-F1"]
    fig, ax = plt.subplots(figsize=(10, 4.1))
    x = np.array([0, 1, 2, 3, 4, 5.25])
    for i, j in np.ndindex(values.shape):
        v = values[i, j]
        shade = (v - .70) / .30
        ax.add_patch(plt.Rectangle((x[j] - .485, i - .47), .97, .94, color=BLUES(shade), lw=0))
        ax.text(x[j], i, f"{v:.3f}", ha="center", va="center", color="white" if shade > .68 else INK,
                fontweight="bold" if j == 5 else "normal")
    ax.set(xlim=(-.5, 5.75), ylim=(len(rows) - .5, -.5), xticks=x)
    ax.set_xticklabels(columns, color=INK)
    ax.set_yticks(range(len(rows)), [f"{r['name']}  ({r['features']})" for r in rows], color=INK)
    ax.xaxis.tick_top()
    ax.spines[:].set_visible(False)
    heading(fig, "Shaft-order features gave the largest single gain",
            "Validation F1 by feature set (feature count in brackets). One model, one fixed split, 4,000 records.", 1.04)
    save(fig, "feature_groups.png")


def model_progression(results: dict) -> None:
    rows = results["model_progression"]["rows"]
    fig, ax = plt.subplots(figsize=(10, 4.1))
    for i, r in enumerate(rows):
        ax.plot([min(r["folds"]), max(r["folds"])], [i, i], color=GRID, lw=2, zorder=1)
        folds = ax.scatter(r["folds"], [i] * 5, s=26, color="#9c9c9c", lw=0, zorder=2)
        pooled = ax.scatter(r["macro_f1"], i, s=95, color=BLUE, edgecolor="white", lw=1.5, zorder=3)
        ax.text(.9778, i, f"{r['macro_f1']:.4f}", va="center", ha="right", fontweight="bold" if i == len(rows) - 1 else "normal")
    ax.set_yticks(range(len(rows)), [r["name"] for r in rows], color=INK)
    ax.set(ylim=(len(rows) - .5, -.5), xlim=(.956, .978), xticks=[.960, .965, .970, .975],
           xlabel="Macro-F1 (axis starts at 0.956)")
    ax.grid(axis="x", lw=.7)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.legend([folds, pooled], ["Single fold", "All folds pooled"], loc="upper center", bbox_to_anchor=(.12, -.03), ncols=2,
              frameon=False, labelcolor=MUTED, handletextpad=.2, columnspacing=1)
    heading(fig, "Refinements to features and models added about 0.010",
            "Out-of-fold Macro-F1 on 20,000 records, same five folds. Numbers after names are feature counts.", .97)
    save(fig, "model_progression.png")


def class_performance(results: dict) -> None:
    matrix = np.array(results["final_model"]["confusion_matrix"])
    names = [CLASS_NAMES[c] for c in results["class_order"]]
    share = matrix / matrix.sum(1, keepdims=True)
    recall, precision = np.diag(share), np.diag(matrix) / matrix.sum(0)
    f1 = 2 * precision * recall / (precision + recall)
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.25, 1], "wspace": .34})

    for i, j in np.ndindex(matrix.shape):
        # Errors are a few percent at most, so they get their own lighter scale.
        color = BLUES(.95) if i == j else BLUES(min(share[i, j] / .05, 1) * .5)
        ax.add_patch(plt.Rectangle((j - .48, i - .48), .96, .96, color=color, lw=0))
        ink = "white" if i == j else INK if matrix[i, j] else "#9c9c9c"
        ax.text(j, i - (.1 if matrix[i, j] else 0), f"{matrix[i, j]:,}", ha="center", va="center", color=ink)
        if matrix[i, j]:
            ax.text(j, i + .22, f"{share[i, j]:.1%}", ha="center", va="center", color=ink, fontsize=8)
    ax.set(xlim=(-.5, 4.5), ylim=(4.5, -.5), xlabel="Predicted class", ylabel="True class",
           title="Records and share of each true class")
    ax.set_xticks(range(5), names, color=INK, fontsize=9)
    ax.set_yticks(range(5), names, color=INK, fontsize=9)
    ax.spines[:].set_visible(False)

    order = np.argsort(-f1)
    y = np.arange(5)
    bars.hlines(y, np.minimum(precision, recall)[order], np.maximum(precision, recall)[order], color=GRID, lw=3, zorder=1)
    bars.scatter(precision[order], y, s=70, color=BLUE, edgecolor="white", lw=1, zorder=2, label="Precision")
    bars.scatter(recall[order], y, s=70, color=ORANGE, marker="D", edgecolor="white", lw=1, zorder=2, label="Recall")
    for k, c in enumerate(order):
        bars.text(1.0125, k, f"{f1[c]:.3f}", va="center", ha="right", fontweight="bold")
    bars.text(1.0125, -.62, "F1", ha="right", color=MUTED)
    bars.set_yticks(y, [names[c] for c in order], color=INK, fontsize=9)
    bars.set(ylim=(4.5, -.8), xlim=(.935, 1.013), xticks=[.94, .96, .98, 1.0],
             title="Precision and recall (axis starts at 0.935)")
    bars.grid(axis="x", lw=.7)
    bars.spines[["left", "bottom"]].set_visible(False)
    bars.legend(loc="upper center", bbox_to_anchor=(.5, -.08), ncols=2, frameon=False, labelcolor=MUTED, handletextpad=.2)
    heading(fig, "Most errors are faults mistaken for healthy machines",
            "Final stacked model, out-of-fold predictions for 20,000 records. Macro-F1 0.973, accuracy 0.971.", 1.02)
    save(fig, "class_performance.png")


def main() -> None:
    results = json.loads((DOCS / "results.json").read_text(encoding="utf-8"))
    fault_signatures()
    feature_groups(results)
    model_progression(results)
    class_performance(results)


if __name__ == "__main__":
    main()
