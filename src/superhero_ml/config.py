from __future__ import annotations

SEED = 42
TARGET = "alignment"
NAME_COLUMN = "name"

FEATURES = [
    "intelligence_score",
    "strength_score",
    "speed_score",
    "durability_score",
    "power_score",
    "combat_score",
]

LABEL_MAP = {"Good": 0, "Bad": 1}
CLASS_LABELS = [0, 1]
CLASS_NAMES = ["Hero", "Villain"]

COLORS = {
    "Hero": "#1F5FBF",
    "Villain": "#D62839",
    "Baseline": "#9E9E9E",
    "Decision Tree": "#2E7D32",
    "KNN": "#F9A825",
    "Network A": "#6A1B9A",
    "Network B": "#00838F",
}

MODEL_ORDER = ["Baseline", "Decision Tree", "KNN", "Network A", "Network B"]

# Short labels used in cluster-profile tables (T7) and graphs.
FEATURE_SHORT = {
    "intelligence_score": "INT",
    "strength_score": "STR",
    "speed_score": "SPD",
    "durability_score": "DUR",
    "power_score": "POW",
    "combat_score": "COM",
}

# tab10 order: Cluster 1 = first colour, Cluster 2 = second colour, ...
TAB10 = [
    "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD",
    "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF",
]

PROHIBITED_FEATURES = {
    "overall_score",
    "history_text",
    "powers_text",
    "superpowers",
    "creator",
    "gender",
    "height",
    "weight",
    "colours",
    "name",
}

