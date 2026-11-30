from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram

from .config import CLASS_NAMES, COLORS, FEATURES, FEATURE_SHORT, TAB10


def _save(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def cluster_color(cluster: int) -> str:
    """Cluster 1 -> first tab10 colour, Cluster 2 -> second, ..."""
    return TAB10[(int(cluster) - 1) % len(TAB10)]


# ---------------------------------------------------------------- Task 1

def class_counts(train: pd.DataFrame, test: pd.DataFrame, path: Path) -> str:
    """G1: Good and Bad bars for train.csv and test.csv side by side, with % labels."""
    files = [("train.csv", train), ("test.csv", test)]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(files))
    width = 0.36
    for offset, label, colour in ((-width / 2, "Good", COLORS["Hero"]), (width / 2, "Bad", COLORS["Villain"])):
        counts = [int(frame["alignment"].eq(label).sum()) for _, frame in files]
        totals = [int(frame["alignment"].isin(["Good", "Bad"]).sum()) for _, frame in files]
        legend = "Good (Hero)" if label == "Good" else "Bad (Villain)"
        bars = ax.bar(x + offset, counts, width, label=legend, color=colour)
        for bar, count, total in zip(bars, counts, totals):
            pct = 0 if total == 0 else 100 * count / total
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{count}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9)
    ax.set_title("G1 — Class counts in Clean Set B")
    ax.set_xlabel("File")
    ax.set_ylabel("Number of characters")
    ax.set_xticks(x, [name for name, _ in files])
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.legend(title="Alignment")
    return _save(fig, path)


def confusion(metrics: dict, title: str, path: Path, cmap: str = "Blues") -> str:
    """Confusion matrix: rows = actual, columns = predicted, order Good (Hero) then Bad (Villain)."""
    fig, ax = plt.subplots(figsize=(5, 4.2))
    _draw_confusion(ax, np.asarray(metrics["confusion_matrix"]), title, cmap)
    return _save(fig, path)


def _draw_confusion(ax, matrix: np.ndarray, title: str, cmap: str) -> None:
    labels = ["Good (Hero)", "Bad (Villain)"]
    cell_names = [["TN", "FP"], ["FN", "TP"]]
    ax.imshow(matrix, cmap=cmap, vmin=0)
    threshold = matrix.max() / 2 if matrix.size else 0
    for i in range(2):
        for j in range(2):
            colour = "white" if matrix[i, j] > threshold else "black"
            ax.text(j, i, f"{cell_names[i][j]}\n{matrix[i, j]}", ha="center", va="center", color=colour, fontsize=12)
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(title)


def model_comparison(rows: pd.DataFrame, title: str, path: Path, metrics: dict[str, str]) -> str:
    """G4 / G16: grouped bars, one group per metric, one bar per model in its fixed colour."""
    models = list(rows.index)
    fig, ax = plt.subplots(figsize=(max(8, 2.3 * len(metrics) + 3), 5))
    x = np.arange(len(metrics))
    width = 0.8 / len(models)
    for i, model in enumerate(models):
        values = [float(rows.loc[model, column]) for column in metrics]
        bars = ax.bar(x + (i - (len(models) - 1) / 2) * width, values, width, label=model, color=COLORS[model])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_title(title)
    ax.set_xlabel("Metric (on test.csv)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_xticks(x, list(metrics.values()))
    ax.legend(title="Model", ncol=min(5, len(models)), loc="upper right", fontsize=8)
    return _save(fig, path)


# ---------------------------------------------------------------- Task 2

def clustering_sweep(sweep: pd.DataFrame, path_elbow: Path, path_silhouette: Path, final_k: int) -> tuple[str, str]:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(sweep["k"], sweep["inertia"], marker="o", color="#B07A00", label="Inertia")
    ax.axvline(final_k, linestyle="--", color="black", linewidth=1, label=f"Chosen k = {final_k}")
    ax.set_title("G5 — Elbow curve (K-Means inertia vs k)")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Inertia (within-cluster sum of squares)")
    ax.legend()
    elbow_path = _save(fig, path_elbow)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    colours = ["#B07A00" if k == final_k else "#D9C08C" for k in sweep["k"]]
    bars = ax.bar(sweep["k"], sweep["silhouette"], color=colours)
    for bar, value in zip(bars, sweep["silhouette"]):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_title("G6 — Silhouette score vs k")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette score")
    ax.set_ylim(0, max(sweep["silhouette"]) * 1.2)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#B07A00"), plt.Rectangle((0, 0), 1, 1, color="#D9C08C")],
              labels=[f"Final k = {final_k} (highest)", "Other k"])
    silhouette_path = _save(fig, path_silhouette)
    return elbow_path, silhouette_path


def dendrogram_cut_height(linkage_matrix, k: int) -> float:
    """Height halfway between the merge that leaves k groups and the merge that leaves k-1."""
    distances = np.sort(linkage_matrix[:, 2])
    n_merges = len(distances)
    lower = distances[n_merges - k]          # after this merge there are k groups
    upper = distances[n_merges - k + 1]      # this merge would leave k-1 groups
    return float((lower + upper) / 2)


def dendrogram_plot(linkage_matrix, final_k: int, path: Path) -> str:
    cut = dendrogram_cut_height(linkage_matrix, final_k)
    fig, ax = plt.subplots(figsize=(11, 5))
    dendrogram(linkage_matrix, truncate_mode="lastp", p=30, ax=ax, color_threshold=cut, above_threshold_color="#555555")
    ax.axhline(cut, linestyle="--", color="#D62839", label=f"Cut into k = {final_k} groups (height {cut:.1f})")
    ax.set_title("G7 — Ward dendrogram (last 30 merges)")
    ax.set_xlabel("Merged groups (number of characters in brackets)")
    ax.set_ylabel("Ward linkage distance")
    ax.legend()
    return _save(fig, path)


def pca_scatter(projection: np.ndarray, labels: np.ndarray, explained: np.ndarray, title: str, path: Path, names: dict[int, str] | None = None) -> str:
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for cluster in sorted(np.unique(labels)):
        mask = labels == cluster
        label = f"Cluster {cluster}" + (f" — {names[cluster]}" if names and cluster in names else "") + f" (n={mask.sum()})"
        ax.scatter(projection[mask, 0], projection[mask, 1], s=18, alpha=0.75, color=cluster_color(cluster), label=label)
    ax.set_title(title)
    ax.set_xlabel(f"PC1 ({explained[0] * 100:.1f}% of variance)")
    ax.set_ylabel(f"PC2 ({explained[1] * 100:.1f}% of variance)")
    ax.legend(title="Cluster", fontsize=8)
    return _save(fig, path)


def profiles(profile: pd.DataFrame, title: str, path: Path, names: dict[int, str] | None = None) -> str:
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(FEATURES))
    width = 0.8 / max(1, len(profile))
    for i, (_, row) in enumerate(profile.iterrows()):
        cluster = int(row["cluster"])
        label = f"Cluster {cluster}" + (f" — {names[cluster]}" if names and cluster in names else "")
        ax.bar(x + (i - (len(profile) - 1) / 2) * width, [row[f] for f in FEATURES], width, label=label, color=cluster_color(cluster))
    ax.set_title(title)
    ax.set_xlabel("Ability score")
    ax.set_ylabel("Average score (original 0–100 scale)")
    ax.set_xticks(x, [f"{FEATURE_SHORT[f]}\n{f}" for f in FEATURES], fontsize=8)
    ax.set_ylim(0, 100)
    ax.legend(title="Cluster")
    return _save(fig, path)


# ---------------------------------------------------------------- Task 3

def architecture(path: Path) -> str:
    """G12: both networks drawn with every node and every connection."""
    specs = [
        ("Network A — one hidden layer (65 trainable parameters)", [("Input", 6, ""), ("Hidden", 8, "ReLU"), ("Output", 1, "sigmoid")], COLORS["Network A"]),
        ("Network B — two hidden layers (257 trainable parameters)", [("Input", 6, ""), ("Hidden 1", 16, "ReLU"), ("Hidden 2", 8, "ReLU"), ("Output", 1, "sigmoid")], COLORS["Network B"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, (title, layers, colour) in zip(axes, specs):
        xs = np.linspace(0.12, 0.88, len(layers))
        positions = []
        for x, (_, count, _) in zip(xs, layers):
            ys = np.linspace(0.56 - 0.38 * (count - 1) / 15, 0.56 + 0.38 * (count - 1) / 15, count) if count > 1 else np.array([0.56])
            positions.append([(x, y) for y in ys])
        for left, right in zip(positions[:-1], positions[1:]):
            for (x1, y1) in left:
                for (x2, y2) in right:
                    ax.plot([x1, x2], [y1, y2], color="#C5CAD3", linewidth=0.5, zorder=1)
        for i, (layer, (name, count, activation)) in enumerate(zip(positions, layers)):
            node_colour = "#1B2440" if i == 0 else ("#F2B705" if i == len(layers) - 1 else colour)
            ax.scatter([p[0] for p in layer], [p[1] for p in layer], s=110 if count <= 8 else 60, color=node_colour, zorder=2, edgecolors="white", linewidths=0.6)
            sub = f"{count} · {activation}" if activation else f"{count} scores"
            ax.text(layer[0][0], 0.03, f"{name}\n{sub}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_title(title, color=colour, fontsize=11, fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
    handles = [
        Line2D([], [], marker="o", linestyle="", color="#1B2440", label="Input node (one per ability score)"),
        Line2D([], [], marker="o", linestyle="", color=COLORS["Network A"], label="Hidden node, Network A (ReLU)"),
        Line2D([], [], marker="o", linestyle="", color=COLORS["Network B"], label="Hidden node, Network B (ReLU)"),
        Line2D([], [], marker="o", linestyle="", color="#F2B705", label="Output: P(Villain), ≥ 0.5 → Villain"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("G12 — Neural-network architectures", fontsize=13)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def loss_curve(history: dict, title: str, best_epoch: int, path: Path, colour: str) -> str:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    epochs = np.arange(1, len(history["loss"]) + 1)
    ax.plot(epochs, history["loss"], label="Training loss", color=colour)
    ax.plot(epochs, history["val_loss"], label="Validation loss", color="#E0A000")
    best_val = history["val_loss"][best_epoch - 1]
    ax.axvline(best_epoch, linestyle="--", color="black", linewidth=1, label=f"Best epoch = {best_epoch} (val loss {best_val:.3f})")
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Binary cross-entropy loss")
    ax.legend()
    return _save(fig, path)


def network_confusions(matrices: dict[str, np.ndarray], path: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (name, matrix) in zip(axes, matrices.items()):
        _draw_confusion(ax, np.asarray(matrix), f"{name} (test.csv)", "Purples" if name == "Network A" else "BuGn")
    fig.suptitle("G15 — Confusion matrices, Network A and Network B")
    return _save(fig, path)
