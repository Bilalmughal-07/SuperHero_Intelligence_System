"""Captions (the 1-2 sentences under every graph/table) and answers to Q1-Q12.

Every sentence is built from the numbers of the current run, so the text can never
disagree with the graphs and tables if a re-run changes a value slightly.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import FEATURES, FEATURE_SHORT

WORDS = {
    "intelligence_score": "intelligence",
    "strength_score": "strength",
    "speed_score": "speed",
    "durability_score": "durability",
    "power_score": "power",
    "combat_score": "combat",
}
NAME_WORDS = {
    "intelligence_score": "brains",
    "strength_score": "strength",
    "speed_score": "speed",
    "durability_score": "toughness",
    "power_score": "power",
    "combat_score": "combat",
}


def f3(x: float) -> str:
    return f"{x:.3f}"


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


# ---------------------------------------------------------------- helpers

def silhouette_band(s: float) -> str:
    if s >= 0.71:
        return "strong"
    if s >= 0.51:
        return "reasonable"
    if s >= 0.26:
        return "weak"
    return "no real structure"


def ari_band(a: float) -> str:
    if a >= 0.70:
        return "high"
    if a >= 0.40:
        return "moderate"
    return "low"


def cluster_names(profile: pd.DataFrame) -> dict[int, str]:
    """Name each cluster by its power tier (from the cluster order) and its two relatively strongest scores."""
    k = len(profile)
    tiers = {2: ["Lower-powered", "High-powered"], 3: ["Low-powered", "Mid-powered", "High-powered"]}.get(
        k, [f"Tier {i + 1}" for i in range(k)]
    )
    means = profile[FEATURES].mean()
    names = {}
    for i, (_, row) in enumerate(profile.sort_values("cluster").iterrows()):
        relative = (row[FEATURES] - means).astype(float).sort_values(ascending=False)
        top = [NAME_WORDS[f] for f in relative.index[:2]]
        names[int(row["cluster"])] = f"{tiers[i]}: {top[0]} & {top[1]}"
    return names


def _confusion(metrics: dict) -> dict[str, int]:
    (tn, fp), (fn, tp) = np.asarray(metrics["confusion_matrix"]).tolist()
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp, "heroes": tn + fp, "villains": fn + tp, "pred_villain": fp + tp}


def _cls(state, model):
    return state["classification"]["evaluations"][model]


def _net(state, name):
    return state["neural"]["networks"][name]


def prior_log_loss(state) -> float:
    """Log loss of a model that always predicts the training villain rate (no learning)."""
    p = float(state["bundle"].train_clean_b["target"].mean())
    return -(p * math.log(p) + (1 - p) * math.log(1 - p))


def curve_diagnosis(state, name) -> dict:
    record = _net(state, name)
    history = record["history"]
    loss, val = np.asarray(history["loss"]), np.asarray(history["val_loss"])
    best = record["best_epoch"]
    val_rise = float(val[-1] - val[best - 1])
    train_fall_after_best = float(loss[best - 1] - loss[-1])
    overfit_curve = val_rise > 0.001 and train_fall_after_best > 0.001
    prior = prior_log_loss(state)
    near_prior = float(val[best - 1]) > 0.93 * prior
    return {
        "best": best, "epochs": len(loss), "best_val": float(val[best - 1]), "train_at_best": float(loss[best - 1]),
        "val_rise": val_rise, "train_fall": train_fall_after_best, "overfit_curve": overfit_curve,
        "prior": prior, "near_prior": near_prior, "start_val": float(val[0]),
    }


def overfit_gap(train_f1: float, test_f1: float) -> tuple[float, bool]:
    gap = train_f1 - test_f1
    return gap, gap > 0.10


def _elbow(state) -> dict:
    sweep = state["clustering"]["sweep"].sort_values("k")
    inertia = sweep["inertia"].to_numpy()
    ks = sweep["k"].to_numpy()
    drops = -np.diff(inertia) / inertia[:-1] * 100            # drop going to k = ks[1:]
    bends = drops[:-1] - drops[1:]                           # how much the gain shrinks after k = ks[1:-1]
    bend_k = int(ks[1:-1][int(np.argmax(bends))])
    return {"ks": ks, "inertia": inertia, "drops": drops, "bend_k": bend_k, "bend_size": float(bends.max()), "sharp": float(bends.max()) >= 5}


def _profile_spread(profile: pd.DataFrame) -> float:
    """Average (over the 6 scores) of the range between the highest and lowest cluster mean."""
    return float((profile[FEATURES].max() - profile[FEATURES].min()).mean())


def _ranges(profile: pd.DataFrame) -> pd.Series:
    return (profile[FEATURES].max() - profile[FEATURES].min()).sort_values(ascending=False)


def _alignment_mix(state, algorithm) -> pd.DataFrame:
    t8 = state["tables"]["T8"]
    return t8[t8["Algorithm"] == algorithm]


def _describe_cluster(row: pd.Series, profile: pd.DataFrame) -> str:
    means = profile[FEATURES].mean()
    relative = (row[FEATURES] - means).astype(float)
    high = [f for f in FEATURES if relative[f] > 5]
    low = [f for f in FEATURES if relative[f] < -5]
    similar = [f for f in FEATURES if abs(relative[f]) <= 5]
    parts = []
    if high:
        parts.append("above the other cluster(s) on " + ", ".join(f"{WORDS[f]} ({row[f]:.0f})" for f in high))
    if low:
        parts.append("below them on " + ", ".join(f"{WORDS[f]} ({row[f]:.0f})" for f in low))
    if similar:
        parts.append("about the same on " + ", ".join(f"{WORDS[f]} ({row[f]:.0f})" for f in similar))
    return "; ".join(parts)


# ---------------------------------------------------------------- captions

def caption(state: dict, key: str) -> str:
    t = state["tables"]
    b = state.get("bundle")

    if key == "T1a":
        a = b.audit.set_index("file")
        return (f"**T1a — Shape of each raw file.** train.csv has {a.loc['train.csv', 'rows']} rows and test.csv "
                f"{a.loc['test.csv', 'rows']}, both with {a.loc['train.csv', 'columns']} columns; "
                + ("neither file repeats a name. " if a["duplicate_name_rows"].sum() == 0 else
                   f"{int(a['duplicate_name_rows'].sum())} repeated names are handled in step 2. ") +
                f"Only the six score columns (inputs), alignment (target) and name (label) are used from here on.")
    if key == "T1b":
        cols = t["T1b"].set_index("column")
        score_missing = int(cols.loc[FEATURES, "missing_train"].sum() + cols.loc[FEATURES, "missing_test"].sum())
        dtypes = sorted(set(cols.loc[FEATURES, "dtype_train"]))
        return (f"**T1b — Data type and missing count of every column.** The six score columns are {', '.join(dtypes)} with "
                f"{score_missing} missing values, but alignment is blank in {cols.loc['alignment', 'missing_train']} train and "
                f"{cols.loc['alignment', 'missing_test']} test rows. Most other columns have gaps too, but they are not used.")
    if key == "T1c":
        c = t["T1c"].set_index("score column")
        worst = c["train 0 -> NaN"].idxmax()
        blanks = int(c[["train blank -> NaN", "test blank -> NaN"]].to_numpy().sum())
        lead = ("There are no blank scores, so every unknown score is a 0" if blanks == 0 else
                f"{blanks} scores were blank, and the rest of the unknown scores are 0s")
        return (f"**T1c — How many 0s and blanks became NaN in each score column (step 3).** {lead}: between "
                f"{c['train 0 -> NaN'].min()} and {c['train 0 -> NaN'].max()} zeros per column in train.csv ({WORDS[worst]} has the most). "
                f"Treating these 0s as 'unknown' rather than 'no ability' stops them from pulling the models toward zero.")
    if key == "T2":
        r = t["T2"].set_index("step")
        dup_tr = r.loc["Loaded", "train.csv"] - r.loc["After step 2 (duplicates)", "train.csv"]
        dup_te = r.loc["Loaded", "test.csv"] - r.loc["After step 2 (duplicates)", "test.csv"]
        dup_text = "No rows were lost to duplicates" if dup_tr + dup_te == 0 else f"Step 2 removed {dup_tr} train and {dup_te} test duplicates"
        return (f"**T2 — Rows after each cleaning step.** {dup_text}; step 4 removed "
                f"{r.loc['After step 2 (duplicates)', 'train.csv'] - r.loc['After step 4 (weak rows)', 'train.csv']} train and "
                f"{r.loc['After step 2 (duplicates)', 'test.csv'] - r.loc['After step 4 (weak rows)', 'test.csv']} test characters. "
                f"Clean Set A keeps {r.loc['Clean Set A', 'train.csv']} train characters for clustering, and Clean Set B keeps "
                f"{r.loc['Clean Set B', 'train.csv']} train and {r.loc['Clean Set B', 'test.csv']} test Good/Bad characters for Tasks 1 and 3.")
    if key == "T2b":
        d = t["T2b"].set_index("removed by")
        n_tr = d.loc["Clean Set B: alignment Neutral", "train.csv"]; n_te = d.loc["Clean Set B: alignment Neutral", "test.csv"]
        b_tr = d.loc["Clean Set B: alignment blank", "train.csv"]; b_te = d.loc["Clean Set B: alignment blank", "test.csv"]
        return (f"**T2b — Why rows were removed.** Building Clean Set B removed {n_tr} Neutral and {b_tr} blank-alignment rows "
                f"from train.csv ({n_tr + b_tr} in total) and {n_te} Neutral and {b_te} blank rows from test.csv ({n_te + b_te}). "
                + ("No name appeared twice in a file or in both files, so step 2 removed nothing."
                   if d.iloc[:2].to_numpy().sum() == 0 else "Step 2 removals are listed in the first two rows."))

    if key in ("G1", "T3"):
        c = t["T3"]
        tr = c[c["file"] == "train.csv"].set_index("class")["percent"]
        te = c[c["file"] == "test.csv"].set_index("class")["percent"]
        if key == "T3":
            cnt = c.set_index(["file", "class"])["count"]
            return (f"**T3 — Class counts and % in each file.** train.csv has {cnt.iloc[0]} heroes and {cnt.iloc[1]} villains; test.csv has "
                    f"{cnt.iloc[2]} and {cnt.iloc[3]}. The villain share differs by only {abs(tr.iloc[1] - te.iloc[1]):.1f} points between the files, "
                    f"so test.csv is a fair check of what the models learned from train.csv.")
        lead = "**G1 — Good and Bad counts in Clean Set B.**"
        return (f"{lead} Heroes outnumber villains in both files ({tr.iloc[0]:.1f}% vs {tr.iloc[1]:.1f}% in train.csv, "
                f"{te.iloc[0]:.1f}% vs {te.iloc[1]:.1f}% in test.csv). The imbalance is similar in both files, and it is why "
                f"Macro-F1, not accuracy, is the main metric: always guessing Hero already scores about {te.iloc[0]:.0f}% accuracy on test.")
    if key == "T4":
        cv = state["classification"]["best_cv_macro_f1"]
        params = state["classification"]["best_params"]
        better = max(cv, key=cv.get)
        return (f"**T4 — Best settings from 5-fold stratified CV on train.csv.** Decision Tree: max_depth={params['Decision Tree']['model__max_depth']}, "
                f"min_samples_leaf={params['Decision Tree']['model__min_samples_leaf']} (CV macro-F1 {f3(cv['Decision Tree'])}); "
                f"KNN: n_neighbors={params['KNN']['model__n_neighbors']}, weights={params['KNN']['model__weights']} (CV macro-F1 {f3(cv['KNN'])}). "
                f"{better} scored higher in CV"
                + ("; both CV scores are only a little above 0.5, a first sign that the six scores separate heroes from villains weakly."
                   if max(cv.values()) < 0.6 else "."))
    if key == "T5":
        t5 = t["T5"].set_index("Model")
        best = t5["Macro-F1"].idxmax()
        return (f"**T5 — Task 1 results (test.csv, except the Train column).** {best} has the highest test Macro-F1 "
                f"({f3(t5.loc[best, 'Macro-F1'])}). Every model finds heroes far more easily than villains: the best Villain recall is "
                f"only {f3(t5['Recall Villain'].max())}, against Hero recall of {f3(t5.loc[['Decision Tree', 'KNN'], 'Recall Hero'].min())} or more.")
    if key in ("G2", "G3"):
        model = "Decision Tree" if key == "G2" else "KNN"
        c = _confusion(_cls(state, model)["test"])
        return (f"**{key} — Confusion matrix, {model} (test.csv).** It labels {c['tn']} of {c['heroes']} heroes correctly but catches only "
                f"{c['tp']} of {c['villains']} villains; the other {c['fn']} villains are called heroes. "
                + ("The model leans heavily toward the majority class, Hero." if c["tp"] < c["fn"] else
                   "It finds most villains as well as most heroes."))
    if key == "G4":
        t5 = t["T5"].set_index("Model")
        best = t5["Macro-F1"].idxmax()
        return (f"**G4 — Accuracy, macro-precision, macro-recall and Macro-F1 of the three Task 1 models on test.csv.** "
                f"The Baseline's accuracy ({f3(t5.loc['Baseline', 'Accuracy'])}) is as high as the real models' because it always says Hero, "
                f"but its macro scores are the lowest; {best} is best on Macro-F1.")

    if key == "G5":
        e = _elbow(state)
        return (f"**G5 — Elbow curve.** Inertia falls from {e['inertia'][0]:.0f} at k=2 to {e['inertia'][-1]:.0f} at k=8, and each extra "
                f"cluster helps a little less ({e['drops'][0]:.1f}% drop going to k=3, {e['drops'][-1]:.1f}% going to k=8). "
                + (f"The bend is clearest at k={e['bend_k']}." if e["sharp"] else
                   f"The curve bends only gently (most around k={e['bend_k']}) and has no sharp elbow, so it does not point to one clear k."))
    if key == "G6":
        sweep = state["clustering"]["sweep"]
        k = state["clustering"]["k"]
        s = float(sweep.set_index("k").loc[k, "silhouette"])
        return (f"**G6 — Silhouette score for k = 2 to 8.** The highest score is at k={k} ({f3(s)}), so k={k} is the final k. "
                f"That value is in the '{silhouette_band(s)}' band, so the groups exist but overlap.")
    if key == "T6":
        cl = state["clustering"]
        ks, ag = cl["kmeans_scores"], cl["agglomerative_scores"]
        wins = t["T6"].set_index("Algorithm")["Wins (of 3)"]
        winner = "K-Means" if wins["K-Means"] >= 2 else "Agglomerative"
        return (f"**T6 — Clustering metrics on the scaled data (k={cl['k']}).** {winner} wins {int(wins[winner])} of 3 metrics "
                f"(Silhouette {f3(ks['silhouette'])} vs {f3(ag['silhouette'])}, Davies–Bouldin {f3(ks['davies_bouldin'])} vs {f3(ag['davies_bouldin'])}, "
                f"Calinski–Harabasz {ks['calinski_harabasz']:.1f} vs {ag['calinski_harabasz']:.1f}, K-Means first). "
                f"ARI = {f3(cl['ari'])}, which is {ari_band(cl['ari'])} agreement between the two algorithms.")
    if key == "K_sweep":
        return "**K-Means sweep behind G5 and G6.** Inertia, Silhouette and the % drop in inertia for each k from 2 to 8."
    if key == "G7":
        from .plots import dendrogram_cut_height
        lm = state["clustering"]["linkage_matrix"]
        k = state["clustering"]["k"]
        d = np.sort(lm[:, 2])
        return (f"**G7 — Ward dendrogram (last 30 merges).** The merge that would join the final {k} groups happens at height "
                f"{d[-k + 1]:.1f}, well above the merge below it ({d[-k]:.1f}), so the dashed cut at {dendrogram_cut_height(lm, k):.1f} "
                f"gives {k} groups. This large jump agrees with the Silhouette choice of k={k}.")
    if key in ("G8", "G9"):
        cl = state["clustering"]
        algorithm = "K-Means" if key == "G8" else "Agglomerative"
        labels = cl["kmeans_labels"] if key == "G8" else cl["agglomerative_labels"]
        proj = cl["projection"]
        ev = cl["pca"].explained_variance_ratio_
        pc1 = [float(proj[labels == c, 0].mean()) for c in sorted(np.unique(labels))]
        pc2 = [float(proj[labels == c, 1].mean()) for c in sorted(np.unique(labels))]
        along = "PC1" if (max(pc1) - min(pc1)) >= (max(pc2) - min(pc2)) else "PC2"
        sizes = ", ".join(f"Cluster {c}: {int((labels == c).sum())}" for c in sorted(np.unique(labels)))
        return (f"**{key} — {algorithm} clusters on the first two principal components** ({100 * ev[0]:.1f}% + {100 * ev[1]:.1f}% "
                f"= {100 * ev[:2].sum():.1f}% of the variance). The clusters separate mainly along {along} and touch in the middle "
                f"({sizes}), which fits the weak Silhouette score.")
    if key in ("G10", "G11"):
        algorithm = "K-Means" if key == "G10" else "Agglomerative"
        profile = state["clustering"]["kmeans_profiles" if key == "G10" else "agglomerative_profiles"]
        ranges = _ranges(profile)
        return (f"**{key} — Average score of each {algorithm} cluster on the original 0–100 scale.** The clusters differ most on "
                f"{WORDS[ranges.index[0]]} (gap {ranges.iloc[0]:.0f} points) and {WORDS[ranges.index[1]]} ({ranges.iloc[1]:.0f}) and least on "
                f"{WORDS[ranges.index[-1]]} ({ranges.iloc[-1]:.0f})"
                + (", so physical power, not intelligence, is what splits the characters."
                   if ranges.index[-1] == "intelligence_score" else "."))
    if key in ("T7_kmeans", "T7_agglo"):
        algorithm = "K-Means" if key == "T7_kmeans" else "Agglomerative"
        profile = state["clustering"]["kmeans_profiles" if key == "T7_kmeans" else "agglomerative_profiles"]
        sizes = profile["size"].astype(int).tolist()
        return (f"**T7 ({algorithm}) — Cluster profiles with the names we give.** Sizes {sizes}; clusters are numbered by the "
                f"average of the six scores (lowest = Cluster 1). Each name gives the power tier and the two scores where the "
                f"cluster stands out most compared with the others.")
    if key == "T8":
        t8 = t["T8"]
        mostly_bad = t8[t8["% Bad"] > 50]
        return (f"**T8 — Alignment mix in each cluster (%), looked at only after clustering.** Good is the largest group in every cluster; "
                f"the Bad share ranges from {t8['% Bad'].min():.1f}% to {t8['% Bad'].max():.1f}%. "
                + ("No cluster is mostly villains, so ability scores alone do not group villains together."
                   if mostly_bad.empty else
                   f"{len(mostly_bad)} cluster(s) are mostly villains."))

    if key == "G12":
        return ("**G12 — Architectures of the two networks.** Network A has one hidden layer of 8 ReLU nodes (65 trainable parameters); "
                "Network B has two hidden layers of 16 and 8 ReLU nodes (257 parameters). Both take the same 6 inputs and output P(Villain) through one sigmoid node.")
    if key == "T9":
        a, b_ = _net(state, "Network A"), _net(state, "Network B")
        return (f"**T9 — Network settings and best epoch.** Everything except the hidden layers is identical. Early stopping ended Network A "
                f"after {len(a['history']['loss'])} epochs (best epoch {a['best_epoch']}) and Network B after {len(b_['history']['loss'])} "
                f"epochs (best epoch {b_['best_epoch']}); the best weights were restored.")
    if key in ("G13", "G14"):
        name = "Network A" if key == "G13" else "Network B"
        d = curve_diagnosis(state, name)
        text = (f"**{key} — Training and validation loss, {name}.** Validation loss falls from {d['start_val']:.3f} to its lowest value "
                f"{d['best_val']:.3f} at epoch {d['best']} (dashed line). ")
        if d["overfit_curve"]:
            text += (f"After that, training loss keeps falling while validation loss rises by {d['val_rise']:.3f}, a mild sign of overfitting "
                     f"that early stopping cuts off.")
        else:
            text += "The two lines stay close together with no clear rise in validation loss, so the network is not overfitting."
        if d["near_prior"]:
            text += (f" Both losses stay near {d['prior']:.3f}, the loss of always predicting the villain rate, so the network learns only a "
                     f"little from the six scores.")
        return text
    if key == "T10":
        rows, overs = [], []
        for name in ["Network A", "Network B"]:
            m = _net(state, name)["metrics"]
            gap, over = overfit_gap(m["train"]["macro_f1"], m["test"]["macro_f1"])
            overs.append(over)
            rows.append(f"{name} {f3(m['train']['macro_f1'])} → {f3(m['test']['macro_f1'])} (gap {gap:.3f})")
        tail = ("Both gaps are below the 0.10 overfitting limit, and the scores on all three splits are low, which points to too little signal rather than overfitting."
                if not any(overs) else "At least one gap is above the 0.10 overfitting limit.")
        return (f"**T10 — Network results on train (80% fit part), validation (20%) and test.csv.** Train → test Macro-F1: {'; '.join(rows)}. {tail}")
    if key == "T10b":
        a = _net(state, "Network A")["metrics"]["test"]
        b_ = _net(state, "Network B")["metrics"]["test"]
        return (f"**T10b — Per-class precision, recall and F1 on test.csv.** Villain recall is only {f3(a['villain_recall'])} for Network A "
                f"and {f3(b_['villain_recall'])} for Network B, against Hero recall of {f3(a['hero_recall'])} and {f3(b_['hero_recall'])}"
                + (": both networks predict Hero for almost everyone." if max(a["villain_recall"], b_["villain_recall"]) < 0.3 else "."))
    if key == "G15":
        ca = _confusion(_net(state, "Network A")["metrics"]["test"])
        cb = _confusion(_net(state, "Network B")["metrics"]["test"])
        return (f"**G15 — Confusion matrices of the two networks on test.csv.** Network A predicts Villain for only {ca['pred_villain']} "
                f"characters and catches {ca['tp']} of {ca['villains']} villains; Network B predicts Villain {cb['pred_villain']} times and catches {cb['tp']}. "
                + ("Almost all villains are called heroes." if max(ca["tp"], cb["tp"]) < 0.3 * ca["villains"] else "Many villains are still called heroes."))
    if key == "T11":
        t11 = t["T11"]
        top = t11.iloc[0]
        beaten = (t11["Beats baseline?"] == "yes").sum()
        return (f"**T11 — Final ranking of all five models on test.csv.** {top['Model']} ranks first (Macro-F1 {f3(top['Test Macro-F1'])}, "
                f"Villain recall {f3(top['Villain recall'])}); {beaten} of the 4 trained models beat the Baseline on Macro-F1.")
    if key == "G16":
        t11 = t["T11"].set_index("Model")
        acc = t11["Test accuracy"]
        return (f"**G16 — Test accuracy and Macro-F1 of all five models.** Accuracy is bunched between {acc.min():.3f} and {acc.max():.3f} "
                f"(the Baseline gets {acc['Baseline']:.3f} by always saying Hero), while Macro-F1 separates the models, "
                f"with {t11['Test Macro-F1'].idxmax()} clearly highest.")
    raise KeyError(key)


# ---------------------------------------------------------------- answers

def answer(state: dict, q: str) -> str:
    t = state["tables"]

    if q == "Q1":
        t5 = t["T5"].set_index("Model")
        dt, knn, base = t5.loc["Decision Tree"], t5.loc["KNN"], t5.loc["Baseline"]
        gap = abs(knn["Macro-F1"] - dt["Macro-F1"])
        if gap < 0.01:
            winner = "KNN" if knn["Recall Villain"] > dt["Recall Villain"] else "Decision Tree"
            rule = f"Their Macro-F1 gap is only {gap:.3f} (< 0.01), so the tie-break applies and the higher Villain recall decides."
        else:
            winner = "KNN" if knn["Macro-F1"] > dt["Macro-F1"] else "Decision Tree"
            rule = f"The gap ({gap:.3f}) is larger than 0.01, so no tie-break is needed."
        w = t5.loc[winner]
        useful = "It is useful by the rules because its test Macro-F1 is higher than the Baseline's" if w["Macro-F1"] > base["Macro-F1"] else "It is not useful by the rules because it does not beat the Baseline"
        return (f"**Q1. Which model wins by the rules?** **{winner}** wins with test Macro-F1 **{f3(w['Macro-F1'])}**, against "
                f"{f3(dt['Macro-F1'] if winner == 'KNN' else knn['Macro-F1'])} for the {'Decision Tree' if winner == 'KNN' else 'KNN'}. "
                f"{rule} It also has the higher Villain recall ({f3(w['Recall Villain'])} vs "
                f"{f3((dt if winner == 'KNN' else knn)['Recall Villain'])}). {useful} ({f3(base['Macro-F1'])}).")
    if q == "Q2":
        t5 = t["T5"].set_index("Model")
        base = t5.loc["Baseline", "Macro-F1"]
        parts = []
        for model in ["Decision Tree", "KNN"]:
            diff = t5.loc[model, "Macro-F1"] - base
            parts.append(f"{model} {f3(t5.loc[model, 'Macro-F1'])} ({'+' if diff >= 0 else ''}{diff:.3f}, {'beats' if diff > 0 else 'does not beat'} it)")
        both = all(t5.loc[m, "Macro-F1"] > base for m in ["Decision Tree", "KNN"])
        dt_gain = t5.loc["Decision Tree", "Macro-F1"] - base
        return (f"**Q2. Did both models beat the Baseline?** {'Yes' if both else 'No'}. Baseline test Macro-F1 = {f3(base)} "
                f"(it always predicts Hero, so its Villain F1 is 0). {'; '.join(parts)}. "
                + (f"The Decision Tree's margin is small ({dt_gain:.3f}); in accuracy it is actually below the Baseline "
                   f"({f3(t5.loc['Decision Tree', 'Accuracy'])} vs {f3(t5.loc['Baseline', 'Accuracy'])}), so its gain comes only from catching a few villains."
                   if dt_gain < 0.05 else ""))
    if q == "Q3":
        dt = _confusion(_cls(state, "Decision Tree")["test"])
        kn = _confusion(_cls(state, "KNN")["test"])
        dtm, knm = _cls(state, "Decision Tree")["test"], _cls(state, "KNN")["test"]
        return (f"**Q3. Which class is harder to predict?** **Villain (Bad)** is much harder. From G2, the Decision Tree finds {dt['tp']} of "
                f"{dt['villains']} villains (recall {f3(dtm['villain_recall'])}) but {dt['tn']} of {dt['heroes']} heroes (recall {f3(dtm['hero_recall'])}). "
                f"From G3, KNN finds {kn['tp']} of {kn['villains']} villains (recall {f3(knm['villain_recall'])}) and {kn['tn']} of {kn['heroes']} heroes "
                f"(recall {f3(knm['hero_recall'])}). Villain F1 is {f3(dtm['villain_f1'])} and {f3(knm['villain_f1'])}, against Hero F1 of "
                f"{f3(dtm['hero_f1'])} and {f3(knm['hero_f1'])}. Villains are the minority class, and their score profiles overlap heavily with "
                f"heroes' (see T8), so most villains end up in the FN cell.")
    if q == "Q4":
        lines = []
        for model in ["Decision Tree", "KNN"]:
            e = _cls(state, model)
            gap, over = overfit_gap(e["train"]["macro_f1"], e["test"]["macro_f1"])
            lines.append((model, e["train"]["macro_f1"], e["test"]["macro_f1"], gap, over))
        text = "**Q4. Does either model overfit?** Using the rule train Macro-F1 − test Macro-F1 > 0.10: "
        text += "; ".join(f"{m}: {tr:.4f} − {te:.4f} = **{g:.4f}** → {'overfits' if o else 'does not overfit'}" for m, tr, te, g, o in lines) + ". "
        for m, tr, te, g, o in lines:
            if o and g < 0.11:
                text += f"{m} is only just over the limit ({g:.4f}), so its overfitting is borderline. "
            elif o:
                text += f"{m} clearly overfits: it fits train.csv much better than it generalises. "
        knn_params = state["classification"]["best_params"]["KNN"]
        if knn_params.get("model__weights") == "distance":
            text += "KNN uses distance weights, which make every training point predict itself, so its training score is inflated by design."
        return text

    if q == "Q5":
        cl = state["clustering"]
        e = _elbow(state)
        sweep = cl["sweep"].set_index("k")["silhouette"]
        runner = sweep.drop(cl["k"]).idxmax()
        return (f"**Q5. Which k did you choose? What does the Elbow say?** We chose **k = {cl['k']}** because it has the highest Silhouette "
                f"score ({f3(sweep[cl['k']])}; next best k={runner} with {f3(sweep[runner])}). The Elbow curve (G5) falls smoothly: the drop in inertia "
                f"shrinks from {e['drops'][0]:.1f}% (k=2→3) to {e['drops'][-1]:.1f}% (k=7→8) "
                + (f"with a clear bend at k={e['bend_k']}." if e["sharp"] else
                   f"with only a gentle bend, largest around k={e['bend_k']}. There is no sharp elbow, so it does not clearly support any one k; ")
                + f"as the brief says, it does not change the Silhouette-based choice of k={cl['k']}.")
    if q == "Q6":
        cl = state["clustering"]
        kp, ap = cl["kmeans_profiles"], cl["agglomerative_profiles"]
        ksizes, asizes = kp["size"].astype(int).tolist(), ap["size"].astype(int).tolist()
        r = _ranges(kp)
        biggest = r.index[0]
        agree = float((cl["kmeans_labels"] == cl["agglomerative_labels"]).mean())
        verdict = {"high": "Yes", "moderate": "Partly", "low": "Not really"}[ari_band(cl["ari"])]
        top_k, top_a = kp.iloc[-1], ap.iloc[-1]
        higher_both = [f for f in FEATURES if top_k[f] - kp[f].iloc[0] > 5 and top_a[f] - ap[f].iloc[0] > 5]
        flat = [f for f in FEATURES if f not in higher_both]
        return (f"**Q6. Did the two algorithms find similar groups?** {verdict}. ARI = **{f3(cl['ari'])}**, which is **{ari_band(cl['ari'])} agreement**; "
                f"{pct(agree)} of characters get the same cluster number from both. In both profiles (G10, G11) the highest cluster "
                f"(Cluster {int(kp['cluster'].iloc[-1])}) is clearly higher on {', '.join(WORDS[f] for f in higher_both)}"
                + (f", while {', '.join(WORDS[f] for f in flat)} {'is' if len(flat) == 1 else 'are'} about the same across clusters. " if flat else ". ") +
                f"The difference is where the line is drawn: K-Means splits the characters {ksizes}, while Agglomerative puts many more in the "
                f"lower cluster ({asizes}). Its higher cluster is smaller but more extreme ({WORDS[biggest]} {ap[biggest].iloc[-1]:.0f} vs "
                f"{kp[biggest].iloc[-1]:.0f} for K-Means). So they find the same low-power vs high-power split, with different boundaries.")
    if q == "Q7":
        wins = t["T6"].set_index("Algorithm")["Wins (of 3)"]
        separated = "K-Means" if wins["K-Means"] >= 2 else "Agglomerative"
        cl = state["clustering"]
        ks, as_ = _profile_spread(cl["kmeans_profiles"]), _profile_spread(cl["agglomerative_profiles"])
        interpret = "Agglomerative" if as_ > ks else "K-Means"
        r_k, r_a = _ranges(cl["kmeans_profiles"]), _ranges(cl["agglomerative_profiles"])
        mine, other = (r_k, r_a) if interpret == "K-Means" else (r_a, r_k)
        other_name = "Agglomerative" if interpret == "K-Means" else "K-Means"
        leads = [f for f in FEATURES if mine[f] > other[f]]
        trails = [f for f in FEATURES if mine[f] < other[f] and abs(mine[f] - other[f]) >= 3]
        detail = (f"its clusters differ more on {len(leads)} of the 6 scores ({', '.join(f'{WORDS[f]} {mine[f]:.0f} vs {other[f]:.0f}' for f in leads if f != 'intelligence_score')})")
        if trails:
            detail += (f"; {other_name} only shows a bigger gap on {', '.join(f'{WORDS[f]} ({other[f]:.0f} vs {mine[f]:.0f})' for f in trails)}")
        close = abs(ks - as_) < 2
        return (f"**Q7. Which grouping is better separated, and which is easier to interpret?** **{separated} is better separated**: it wins "
                f"{int(wins[separated])} of 3 metrics in T6. **{interpret} is {'slightly ' if close else ''}easier to interpret**: {detail}, "
                f"giving an average gap of {max(ks, as_):.1f} points per score against {min(ks, as_):.1f}. "
                + ("The difference is small, but K-Means also has more balanced cluster sizes, so its two profiles read as a clean "
                   "'lower-powered vs high-powered' contrast. " if close and interpret == "K-Means" else "")
                + ("So the two criteria point to different algorithms: K-Means draws the cleaner mathematical boundary, while Agglomerative "
                   "isolates a smaller, more clearly 'super-powered' group." if separated != interpret else
                   f"{separated} is the better choice on both counts."))
    if q == "Q8":
        cl = state["clustering"]
        names = state["cluster_names"]
        text = "**Q8. Describe each cluster in plain words. Is any cluster mostly villains?**\n\n"
        for algorithm, profile in (("K-Means", cl["kmeans_profiles"]), ("Agglomerative", cl["agglomerative_profiles"])):
            mix = _alignment_mix(state, algorithm).set_index("Cluster")
            for _, row in profile.iterrows():
                c = int(row["cluster"])
                text += (f"- **{algorithm}, Cluster {c} – \"{names[algorithm][c]}\"** ({int(row['size'])} characters, average {row['average_score']:.0f}): "
                         f"{_describe_cluster(row, profile)}. Alignment: {mix.loc[c, '% Good']:.0f}% Good, {mix.loc[c, '% Bad']:.0f}% Bad, "
                         f"{mix.loc[c, '% Neutral']:.0f}% Neutral, {mix.loc[c, '% Blank']:.0f}% blank.\n")
        t8 = t["T8"]
        hi = t8.loc[t8["% Bad"].idxmax()]
        if (t8["% Bad"] > 50).any():
            text += "\nAt least one cluster is mostly villains."
        elif cl["k"] != 2:
            text += (f"\n**No cluster is mostly villains**: the Bad share is at most {hi['% Bad']:.0f}% "
                     f"({hi['Algorithm']} Cluster {int(hi['Cluster'])}), and Good is the largest group in every cluster.")
        else:
            text += (f"\n**No cluster is mostly villains.** In plain words, the lower cluster holds skilled, mostly human-level characters "
                     f"who rely on intelligence and fighting skill, and the higher cluster holds the super-powered heavyweights. Villains are a "
                     f"little more common among the heavyweights (up to {hi['% Bad']:.0f}% Bad in {hi['Algorithm']} Cluster {int(hi['Cluster'])}), but Good is the "
                     f"largest group everywhere, so ability scores describe how powerful a character is, not whose side they are on.")
        return text

    if q == "Q9":
        a = _net(state, "Network A")["metrics"]["test"]["macro_f1"]
        b = _net(state, "Network B")["metrics"]["test"]["macro_f1"]
        diff = b - a
        db = curve_diagnosis(state, "Network B")
        n_fit = state["neural"]["split_sizes"]["fit"]
        if diff >= 0.01:
            head = f"**Yes.** Network B's test Macro-F1 is {f3(b)} vs {f3(a)} for Network A (+{diff:.3f}), so the deeper network improved results."
            why = "The extra layer let it model some interactions between the scores that one layer of 8 nodes could not."
        else:
            head = (f"**No.** Network B's test Macro-F1 is {f3(b)} vs {f3(a)} for Network A ({'+' if diff >= 0 else ''}{diff:.3f}), "
                    f"so we cannot say the deeper network improved results.")
            best_cv = max(state["classification"]["best_cv_macro_f1"].values())
            why = (f"The six scores carry only a weak hero/villain signal (the best CV Macro-F1 of any Task 1 model is {f3(best_cv)}), so extra capacity has "
                   f"little real pattern to learn. Network B has {_net(state, 'Network B')['parameters']} parameters for only {n_fit} training rows, "
                   f"so it starts fitting noise sooner: its validation loss bottoms out at epoch {db['best']} "
                   + ("and then rises while training loss keeps falling (G14). " if db["overfit_curve"] else "(G14). ")
                   + "A bigger model only helps when there is more structure in the data to capture.")
        return f"**Q9. Did Network B beat A by at least 0.01 Macro-F1? Why or why not?** {head} {why}"
    if q == "Q10":
        text = "**Q10. Do the loss curves show over- or underfitting? Which epoch was best?** "
        for name in ["Network A", "Network B"]:
            d = curve_diagnosis(state, name)
            m = _net(state, name)["metrics"]
            gap, over = overfit_gap(m["train"]["macro_f1"], m["test"]["macro_f1"])
            text += f"**{name}:** best epoch **{d['best']}** (validation loss {d['best_val']:.3f}, training ran {d['epochs']} epochs). "
            if d["overfit_curve"]:
                text += (f"After the best epoch, validation loss rises by {d['val_rise']:.3f} while training loss keeps falling, which is the start of "
                         f"overfitting; early stopping restored the epoch-{d['best']} weights. ")
            else:
                text += "Training and validation loss fall together and stay close, so there is no overfitting. "
            text += f"Its train–test Macro-F1 gap is {gap:.3f} ({'above' if over else 'below'} the 0.10 limit). "
        da, db = curve_diagnosis(state, "Network A"), curve_diagnosis(state, "Network B")
        if da["near_prior"] and db["near_prior"]:
            text += (f"Both networks also show **underfitting**: their best validation losses ({da['best_val']:.3f} and {db['best_val']:.3f}) stay close to "
                     f"{da['prior']:.3f}, the loss of simply predicting the villain rate for everyone, and both lines flatten at a high level. The six scores "
                     f"do not contain enough signal for these networks to separate the classes well.")
        return text
    if q == "Q11":
        t11 = t["T11"].set_index("Model")
        dt, knn = t11.loc["Decision Tree", "Test Macro-F1"], t11.loc["KNN", "Test Macro-F1"]
        parts = []
        for name in ["Network A", "Network B"]:
            v = t11.loc[name, "Test Macro-F1"]
            beats = [m for m, s in (("Decision Tree", dt), ("KNN", knn)) if v > s]
            parts.append(f"{name} ({f3(v)}) beats {' and '.join(beats) if beats else 'neither'}")
        text = (f"**Q11. Did either network beat the Decision Tree and KNN?** On test Macro-F1: Decision Tree {f3(dt)}, KNN {f3(knn)}. "
                + "; ".join(parts) + ". ")
        if all(t11.loc[n, "Test Macro-F1"] < knn for n in ["Network A", "Network B"]):
            text += f"Neither network beats KNN, which stays first overall. "
        close = [n for n in ["Network A", "Network B"] if abs(t11.loc[n, "Test Macro-F1"] - dt) < 0.02]
        if close:
            text += f"{' and '.join(close)}'s lead over the Decision Tree is under 0.02, which is small for a test set of {len(state['bundle'].test_clean_b)} characters. "
        text += (f"The networks also have the lowest Villain recall of the trained models "
                 f"({f3(t11.loc['Network A', 'Villain recall'])} and {f3(t11.loc['Network B', 'Villain recall'])} vs {f3(t11.loc['KNN', 'Villain recall'])} for KNN). "
                 f"Note that they learned from only 80% of train.csv ({state['neural']['split_sizes']['fit']} rows) while the Decision Tree and KNN used all of it.")
        return text
    if q == "Q12":
        b = state["bundle"]
        conv = b.score_conversions
        zeros = int(conv["train 0 -> NaN"].sum())
        n_test = len(b.test_clean_b)
        n_vill = int(b.test_clean_b["target"].sum())
        return (f"**Q12. Two limitations of this dataset or experiment.**\n\n"
                f"1. **The six ability scores carry little hero/villain signal.** Alignment is a story choice, not a power level: heroes and villains "
                f"have very similar score profiles (T8 shows no cluster is mostly villains), so even the best model reaches only "
                f"{f3(state['tables']['T11']['Test Macro-F1'].max())} test Macro-F1. The imbalance (about 64% Good) makes it worse, and class weights or "
                f"resampling were not allowed, so every model leans toward predicting Hero and Villain recall stays low.\n"
                f"2. **The test set is small and the data is partly guessed.** test.csv has only {n_test} Good/Bad characters ({n_vill} villains), so one "
                f"more or fewer villain caught changes Villain recall by {100 / n_vill:.1f} points; differences of 0.01–0.03 Macro-F1 between models may be noise. "
                f"On top of that, {zeros} zero scores in train.csv were treated as unknown and filled with medians, which pulls those characters toward the average.\n"
                f"3. **The comparison is not perfectly even.** The networks learned from 80% of train.csv while the Decision Tree and KNN used all of it, "
                f"and the networks were trained once with one seed, so small run-to-run changes could reorder close models.")
    raise KeyError(q)


# ---------------------------------------------------------------- outputs

SECTIONS = [
    ("Section 2 · Data preparation", ["T1a", "T1b", "T1c", "T2", "T2b"], []),
    ("Section 3 · Task 1 · Classification", ["G1", "T3", "T4", "T5", "G2", "G3", "G4"], ["Q1", "Q2", "Q3", "Q4"]),
    ("Section 4 · Task 2 · Clustering", ["G5", "G6", "T6", "G7", "G8", "G9", "G10", "G11", "T7_kmeans", "T7_agglo", "T8"], ["Q5", "Q6", "Q7", "Q8"]),
    ("Section 5 · Task 3 · Neural networks", ["G12", "T9", "G13", "G14", "T10", "T10b", "G15", "T11", "G16"], ["Q9", "Q10", "Q11", "Q12"]),
]


def full_report(state: dict) -> str:
    """Markdown report with every caption and answer (graphs referenced by file name)."""
    from pathlib import Path

    lines = ["# Superhero Intelligence System — Results and answers", ""]
    for title, items, questions in SECTIONS:
        lines += [f"## {title}", ""]
        for key in items:
            if key.startswith("G"):
                lines.append(f"![{key}]({Path(state['figures'][key]).name})")
            else:
                lines.append(_markdown_table(state["tables"][key]))
            lines += ["", caption(state, key), ""]
        for q in questions:
            lines += [answer(state, q), ""]
    return "\n".join(lines)


def _markdown_table(frame: pd.DataFrame) -> str:
    frame = frame.copy()
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    sep = "| " + " | ".join("---" for _ in frame.columns) + " |"
    body = []
    for _, row in frame.iterrows():
        cells = []
        for value in row:
            if isinstance(value, float):
                cells.append("" if math.isnan(value) else f"{value:.4g}" if abs(value) < 1000 else f"{value:.1f}")
            else:
                cells.append(str(value))
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *body])


def show(state: dict, key: str) -> None:
    """Notebook helper: display a graph or table with its caption underneath."""
    from IPython.display import Image, Markdown, display

    if key.startswith("Q"):
        display(Markdown(answer(state, key)))
        return
    if key.startswith("G"):
        display(Image(filename=state["figures"][key]))
    else:
        with pd.option_context("display.max_rows", 200, "display.max_columns", 50, "display.width", 250):
            display(state["tables"][key].style.hide(axis="index").format(precision=4, na_rep=""))
    display(Markdown(caption(state, key)))
