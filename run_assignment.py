"""Superhero Intelligence System — runs every section of Assignment 03.

Each ``step_*`` function does one section of the brief, saves its graphs (G*) and
tables (T*) into the output directory and adds them to a shared ``state`` dict.
``superhero_project.ipynb`` calls the steps one section at a time; running this file
directly runs all of them and also writes ``report.md`` and ``validation.json``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd

from superhero_ml import plots, report
from superhero_ml.config import COLORS, FEATURES, FEATURE_SHORT, MODEL_ORDER, SEED
from superhero_ml.data import prepare_datasets
from superhero_ml.models import run_classification, run_clustering, run_neural_networks
from superhero_ml.validation import validate_run

DEFAULT_DATA_DIR = ROOT / "data"
DEFAULT_OUTPUT_DIR = ROOT / "artifacts"


def _save_table(state: dict, key: str, frame: pd.DataFrame, file_name: str) -> pd.DataFrame:
    frame.to_csv(state["output_dir"] / f"{file_name}.csv", index=False, encoding="utf-8-sig")  # -sig so Excel shows ↑ ↓ — correctly
    state["tables"][key] = frame
    return frame


def new_state(output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in output_dir.glob("*"):
        if path.is_file():
            path.unlink()
    return {"output_dir": output_dir, "tables": {}, "figures": {}}


# ---------------------------------------------------------------- Section 2

def step_data(state: dict, data_dir: str | Path = DEFAULT_DATA_DIR) -> dict:
    data_dir = Path(data_dir)
    bundle = prepare_datasets(data_dir / "train.csv", data_dir / "test.csv")
    state["bundle"] = bundle
    _save_table(state, "T1a", bundle.audit, "T1a_file_overview")
    _save_table(state, "T1b", bundle.audit_columns, "T1b_columns_dtypes_missing")
    _save_table(state, "T1c", bundle.score_conversions, "T1c_zeros_blanks_to_nan")
    _save_table(state, "T2", bundle.row_counts, "T2_row_counts")
    _save_table(state, "T2b", bundle.removal_detail, "T2b_rows_removed_detail")
    return state


# ---------------------------------------------------------------- Section 3 · Task 1

def step_classification(state: dict) -> dict:
    bundle = state["bundle"]
    out = state["output_dir"]
    state["figures"]["G1"] = plots.class_counts(bundle.train_clean_b, bundle.test_clean_b, out / "G1_class_counts.png")

    class_rows = []
    for file_name, frame in (("train.csv", bundle.train_clean_b), ("test.csv", bundle.test_clean_b)):
        total = len(frame)
        for label, name in (("Good", "Good (Hero, 0)"), ("Bad", "Bad (Villain, 1)")):
            count = int(frame["alignment"].eq(label).sum())
            class_rows.append({"file": file_name, "class": name, "count": count, "percent": round(100 * count / total, 1) if total else 0.0})
    _save_table(state, "T3", pd.DataFrame(class_rows), "T3_class_counts")

    result = run_classification(bundle)
    state["classification"] = result

    t4 = pd.DataFrame([
        {
            "model": model,
            "best settings": ", ".join(f"{key.replace('model__', '')}={value}" for key, value in params.items()),
            "combinations searched": result["grid_sizes"][model],
            "best CV macro-F1 (5-fold)": round(result["best_cv_macro_f1"][model], 4),
        }
        for model, params in result["best_params"].items()
    ])
    _save_table(state, "T4", t4, "T4_best_settings")

    t5_rows = []
    for model in ["Baseline", "Decision Tree", "KNN"]:
        evaluation = result["evaluations"][model]
        test = evaluation["test"]
        t5_rows.append({
            "Model": model,
            "Train Macro-F1": evaluation["train"]["macro_f1"],
            "Accuracy": test["accuracy"],
            "Precision Hero": test["hero_precision"],
            "Recall Hero": test["hero_recall"],
            "F1 Hero": test["hero_f1"],
            "Precision Villain": test["villain_precision"],
            "Recall Villain": test["villain_recall"],
            "F1 Villain": test["villain_f1"],
            "Macro-F1": test["macro_f1"],
        })
    t5 = pd.DataFrame(t5_rows).round(4)
    _save_table(state, "T5", t5, "T5_classification_results")

    state["figures"]["G2"] = plots.confusion(result["evaluations"]["Decision Tree"]["test"], "G2 — Confusion matrix, Decision Tree (test.csv)", out / "G2_dt_confusion_matrix.png", cmap="Greens")
    state["figures"]["G3"] = plots.confusion(result["evaluations"]["KNN"]["test"], "G3 — Confusion matrix, KNN (test.csv)", out / "G3_knn_confusion_matrix.png", cmap="YlOrBr")

    comparison = pd.DataFrame({
        model: {
            "accuracy": result["evaluations"][model]["test"]["accuracy"],
            "macro_precision": result["evaluations"][model]["test"]["macro_precision"],
            "macro_recall": result["evaluations"][model]["test"]["macro_recall"],
            "macro_f1": result["evaluations"][model]["test"]["macro_f1"],
        }
        for model in ["Baseline", "Decision Tree", "KNN"]
    }).T
    state["figures"]["G4"] = plots.model_comparison(
        comparison, "G4 — Task 1 model comparison on test.csv", out / "G4_classification_comparison.png",
        {"accuracy": "Accuracy", "macro_precision": "Macro-Precision", "macro_recall": "Macro-Recall", "macro_f1": "Macro-F1"},
    )
    return state


# ---------------------------------------------------------------- Section 4 · Task 2

def _profile_table(profile: pd.DataFrame, names: dict[int, str]) -> pd.DataFrame:
    table = pd.DataFrame({"Cluster": profile["cluster"].astype(int), "Size": profile["size"].astype(int)})
    for feature in FEATURES:
        table[FEATURE_SHORT[feature]] = profile[feature].round(1)
    table["Avg of 6"] = profile["average_score"].round(1)
    table["Name we give"] = [names.get(int(c), f"Cluster {int(c)}") for c in profile["cluster"]]
    return table


def step_clustering(state: dict) -> dict:
    bundle = state["bundle"]
    out = state["output_dir"]
    result = run_clustering(bundle)
    state["clustering"] = result
    k = result["k"]
    names = {
        "K-Means": report.cluster_names(result["kmeans_profiles"]),
        "Agglomerative": report.cluster_names(result["agglomerative_profiles"]),
    }
    state["cluster_names"] = names

    g5, g6 = plots.clustering_sweep(result["sweep"], out / "G5_elbow_curve.png", out / "G6_silhouette_curve.png", k)
    state["figures"]["G5"], state["figures"]["G6"] = g5, g6
    sweep = result["sweep"].copy()
    sweep["inertia drop vs previous k (%)"] = (-sweep["inertia"].pct_change() * 100).round(1)
    sweep = sweep.round({"inertia": 1, "silhouette": 4})
    _save_table(state, "K_sweep", sweep, "T6a_kmeans_k_sweep")

    metrics = pd.DataFrame([
        {"Algorithm": "K-Means", "k": k, **result["kmeans_scores"]},
        {"Algorithm": "Agglomerative", "k": k, **result["agglomerative_scores"]},
    ])
    wins = [0, 0]
    for metric, higher in (("silhouette", True), ("davies_bouldin", False), ("calinski_harabasz", True)):
        values = metrics[metric].to_numpy()
        winner = int(np.argmax(values) if higher else np.argmin(values))
        wins[winner] += 1
    metrics["Wins (of 3)"] = wins
    metrics = metrics.rename(columns={"silhouette": "Silhouette ↑", "davies_bouldin": "Davies–Bouldin ↓", "calinski_harabasz": "Calinski–Harabasz ↑"})
    metrics = metrics.round({"Silhouette ↑": 4, "Davies–Bouldin ↓": 4, "Calinski–Harabasz ↑": 2})
    ari_row = pd.DataFrame([{"Algorithm": "ARI between the two", "k": k, "Silhouette ↑": round(result["ari"], 4)}])
    t6 = pd.concat([metrics, ari_row], ignore_index=True)
    _save_table(state, "T6", t6, "T6_clustering_metrics")

    state["figures"]["G7"] = plots.dendrogram_plot(result["linkage_matrix"], k, out / "G7_dendrogram.png")
    explained = result["pca"].explained_variance_ratio_
    state["figures"]["G8"] = plots.pca_scatter(result["projection"], result["kmeans_labels"], explained, f"G8 — PCA scatter, K-Means (k = {k})", out / "G8_kmeans_pca.png", names["K-Means"])
    state["figures"]["G9"] = plots.pca_scatter(result["projection"], result["agglomerative_labels"], explained, f"G9 — PCA scatter, Agglomerative Ward (k = {k})", out / "G9_agglomerative_pca.png", names["Agglomerative"])
    state["figures"]["G10"] = plots.profiles(result["kmeans_profiles"], "G10 — Cluster profiles, K-Means", out / "G10_kmeans_profiles.png", names["K-Means"])
    state["figures"]["G11"] = plots.profiles(result["agglomerative_profiles"], "G11 — Cluster profiles, Agglomerative (Ward)", out / "G11_agglomerative_profiles.png", names["Agglomerative"])

    _save_table(state, "T7_kmeans", _profile_table(result["kmeans_profiles"], names["K-Means"]), "T7a_cluster_profiles_kmeans")
    _save_table(state, "T7_agglo", _profile_table(result["agglomerative_profiles"], names["Agglomerative"]), "T7b_cluster_profiles_agglomerative")

    # T8: alignment is looked at only now, after the clusters exist.
    alignment = bundle.train_clean_a["alignment"].where(bundle.train_clean_a["alignment"].isin(["Good", "Bad", "Neutral"]), "Blank")
    rows = []
    for algorithm, labels in (("K-Means", result["kmeans_labels"]), ("Agglomerative", result["agglomerative_labels"])):
        for cluster in sorted(np.unique(labels)):
            members = alignment[labels == cluster]
            row = {"Algorithm": algorithm, "Cluster": int(cluster), "Name": names[algorithm].get(int(cluster), ""), "Size": int(len(members))}
            for label in ["Good", "Bad", "Neutral", "Blank"]:
                row[f"% {label}"] = round(100 * float(members.eq(label).mean()), 1)
            rows.append(row)
    _save_table(state, "T8", pd.DataFrame(rows), "T8_alignment_mix")
    return state


# ---------------------------------------------------------------- Section 5 · Task 3

def step_networks(state: dict) -> dict:
    out = state["output_dir"]
    try:
        neural = run_neural_networks(state["bundle"])
    except ModuleNotFoundError as exc:
        raise RuntimeError("TensorFlow is required for Task 3. Install requirements.txt first.") from exc
    state["neural"] = neural

    # G12 is meant to be drawn with a drawing tool: use the PNG exported from
    # diagrams/G12_architectures.drawio when present, otherwise draw it with code.
    drawn = ROOT / "diagrams" / "G12_architectures.png"
    if drawn.exists():
        target = out / "G12_architectures.png"
        target.write_bytes(drawn.read_bytes())
        state["figures"]["G12"] = str(target)
    else:
        state["figures"]["G12"] = plots.architecture(out / "G12_architectures.png")
    for name, key, file_name in (("Network A", "G13", "G13_network_a_loss.png"), ("Network B", "G14", "G14_network_b_loss.png")):
        record = neural["networks"][name]
        state["figures"][key] = plots.loss_curve(record["history"], f"{key} — Loss curves, {name}", record["best_epoch"], out / file_name, COLORS[name])
    state["figures"]["G15"] = plots.network_confusions(
        {name: neural["networks"][name]["metrics"]["test"]["confusion_matrix"] for name in ["Network A", "Network B"]},
        out / "G15_nn_confusion_matrices.png",
    )

    t9 = pd.DataFrame([
        {
            "Network": name,
            "Hidden layers": "8 (ReLU)" if name == "Network A" else "16 (ReLU) → 8 (ReLU)",
            "Output": "1 (sigmoid)",
            "Trainable parameters": neural["networks"][name]["parameters"],
            "Loss": "binary_crossentropy",
            "Optimizer": "Adam (lr = 0.001)",
            "Batch size": 32,
            "Max epochs": 200,
            "Early stopping": "val_loss, patience 15, restore best",
            "Epochs run": len(neural["networks"][name]["history"]["loss"]),
            "Best epoch": neural["networks"][name]["best_epoch"],
        }
        for name in ["Network A", "Network B"]
    ])
    _save_table(state, "T9", t9, "T9_network_settings")

    split_sizes = neural["split_sizes"]
    rows, per_class = [], []
    for name in ["Network A", "Network B"]:
        for split in ["train", "validation", "test"]:
            metrics = neural["networks"][name]["metrics"][split]
            rows.append({
                "Network": name,
                "Split": f"{split} (n={split_sizes['fit' if split == 'train' else split]})",
                "Accuracy": round(metrics["accuracy"], 4),
                "Macro-F1": round(metrics["macro_f1"], 4),
                "Log loss": "—" if split == "train" else round(metrics["log_loss"], 4),
            })
        test = neural["networks"][name]["metrics"]["test"]
        matrix = np.asarray(test["confusion_matrix"])
        for cls, prefix, support in (("Hero (0)", "hero", matrix[0].sum()), ("Villain (1)", "villain", matrix[1].sum())):
            per_class.append({
                "Network": name, "Class": cls,
                "Precision": round(test[f"{prefix}_precision"], 4),
                "Recall": round(test[f"{prefix}_recall"], 4),
                "F1": round(test[f"{prefix}_f1"], 4),
                "Support": int(support),
            })
    _save_table(state, "T10", pd.DataFrame(rows), "T10_network_results")
    _save_table(state, "T10b", pd.DataFrame(per_class), "T10b_network_per_class_test")
    return state


# ---------------------------------------------------------------- Final ranking

def rank_models(rows: list[dict]) -> pd.DataFrame:
    """Rank by test Macro-F1; when two neighbours differ by < 0.01, higher Villain recall ranks higher."""
    ordered = sorted(rows, key=lambda r: r["Test Macro-F1"], reverse=True)
    changed = True
    while changed:
        changed = False
        for i in range(len(ordered) - 1):
            a, b = ordered[i], ordered[i + 1]
            if a["Test Macro-F1"] - b["Test Macro-F1"] < 0.01 and b["Villain recall"] > a["Villain recall"]:
                ordered[i], ordered[i + 1] = b, a
                changed = True
    table = pd.DataFrame(ordered)
    table.insert(0, "Rank", np.arange(1, len(table) + 1))
    return table


def step_final(state: dict) -> dict:
    out = state["output_dir"]
    rows = []
    for model in ["Baseline", "Decision Tree", "KNN"]:
        test = state["classification"]["evaluations"][model]["test"]
        rows.append({"Model": model, "Test accuracy": test["accuracy"], "Test Macro-F1": test["macro_f1"], "Villain recall": test["villain_recall"]})
    for model in ["Network A", "Network B"]:
        test = state["neural"]["networks"][model]["metrics"]["test"]
        rows.append({"Model": model, "Test accuracy": test["accuracy"], "Test Macro-F1": test["macro_f1"], "Villain recall": test["villain_recall"]})
    baseline_f1 = next(r["Test Macro-F1"] for r in rows if r["Model"] == "Baseline")
    for row in rows:
        row["Beats baseline?"] = "—" if row["Model"] == "Baseline" else ("yes" if row["Test Macro-F1"] > baseline_f1 else "no")
    t11 = rank_models(rows).round({"Test accuracy": 4, "Test Macro-F1": 4, "Villain recall": 4})
    _save_table(state, "T11", t11, "T11_final_ranking")

    comparison = t11.set_index("Model")[["Test accuracy", "Test Macro-F1"]]
    comparison = comparison.loc[[m for m in MODEL_ORDER if m in comparison.index]]
    state["figures"]["G16"] = plots.model_comparison(
        comparison, "G16 — Final comparison of all five models on test.csv", out / "G16_final_comparison.png",
        {"Test accuracy": "Accuracy", "Test Macro-F1": "Macro-F1"},
    )
    return state


# ---------------------------------------------------------------- Whole run

def finish(state: dict) -> dict:
    out = state["output_dir"]
    artifacts = [str(path) for path in out.iterdir() if path.is_file()]
    checks = validate_run(state["classification"], state["clustering"], state["neural"], artifacts)
    (out / "validation.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    (out / "report.md").write_text(report.full_report(state), encoding="utf-8")
    state["validation"] = checks
    return state


def run_assignment(data_dir: str | Path = DEFAULT_DATA_DIR, output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> dict:
    state = new_state(output_dir)
    step_data(state, data_dir)
    step_classification(state)
    step_clustering(state)
    step_networks(state)
    step_final(state)
    return finish(state)


if __name__ == "__main__":
    final = run_assignment()
    print(final["tables"]["T11"].to_string(index=False))
    print("validation:", final["validation"]["all_passed"])
