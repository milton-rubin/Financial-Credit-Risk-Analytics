"""Matplotlib charts used by the examples. Each function returns a Figure."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import validation

NAVY, TEAL, GREY = "#1f3a5f", "#2a9d8f", "#8d99ae"


def roc(y_true, score, title="ROC curve"):
    curve = validation.roc_curve(y_true, score)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(curve["fpr"], curve["tpr"], color=NAVY,
            label=f"AUC {validation.auc(y_true, score):.3f}")
    ax.plot([0, 1], [0, 1], "--", color=GREY)
    ax.set(title=title, xlabel="False positive rate", ylabel="True positive rate")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def vintages(curves, every=3):
    fig, ax = plt.subplots(figsize=(7, 4))
    chosen = curves.iloc[::every]
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(chosen)))
    for color, (cohort, row) in zip(colors, chosen.iterrows()):
        ax.plot(row.index, row.values * 100, color=color, label=f"cohort {cohort}")
    ax.set(title="Vintage curves: ever 90+ DPD", xlabel="Months on book", ylabel="% of loans")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    return fig


def delinquency(kpis):
    fig, ax = plt.subplots(figsize=(7, 4))
    for col, color in zip(["over30", "over60", "over90"], [TEAL, NAVY, "#e76f51"]):
        ax.plot(kpis.index, kpis[col] * 100, color=color, label=col.replace("over", "Over "))
    ax.set(title="Delinquency ratios (share of balance)", xlabel="Month", ylabel="%")
    ax.legend()
    fig.tight_layout()
    return fig


def heatmap(matrix, title="Monthly transition matrix"):
    values = matrix.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.imshow(np.nan_to_num(values), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(matrix.shape[1]), matrix.columns, rotation=30, ha="right")
    ax.set_yticks(range(matrix.shape[0]), matrix.index)
    for (i, j), v in np.ndenumerate(values):
        if np.isfinite(v):
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.55 else "black")
    ax.set(title=title, xlabel="To", ylabel="From")
    fig.tight_layout()
    return fig


def loss_distribution(losses, summary):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(losses / 1e6, bins=80, color=GREY)
    ax.axvline(summary["expected_loss"] / 1e6, color=TEAL, label="Expected loss")
    ax.axvline(summary["var"] / 1e6, color="#e76f51", label="VaR 99.9%")
    ax.set(title="Simulated one-year portfolio loss", xlabel="Loss (millions)", ylabel="Scenarios")
    ax.legend()
    fig.tight_layout()
    return fig
