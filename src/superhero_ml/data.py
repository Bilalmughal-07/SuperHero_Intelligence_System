from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import FEATURES, LABEL_MAP, NAME_COLUMN, TARGET


@dataclass
class DatasetBundle:
    train_raw: pd.DataFrame
    test_raw: pd.DataFrame
    train_clean_a: pd.DataFrame
    train_clean_b: pd.DataFrame
    test_clean_b: pd.DataFrame
    audit: pd.DataFrame                 # T1a: shape of each raw file
    row_counts: pd.DataFrame            # T2: rows after each step (brief layout)
    audit_columns: pd.DataFrame = field(default_factory=pd.DataFrame)      # T1b
    score_conversions: pd.DataFrame = field(default_factory=pd.DataFrame)  # T1c
    removal_detail: pd.DataFrame = field(default_factory=pd.DataFrame)     # T2b


def _require_columns(frame: pd.DataFrame, file_name: str) -> None:
    required = set(FEATURES) | {NAME_COLUMN, TARGET}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{file_name} is missing required columns: {missing}")


def _is_blank(series: pd.Series) -> pd.Series:
    """True where a value is missing or an empty/whitespace-only string."""
    return series.isna() | series.astype("string").str.strip().eq("").fillna(False)


def audit_frame(frame: pd.DataFrame, file_name: str) -> dict[str, Any]:
    """Step 1 summary of one raw file (T1a)."""
    _require_columns(frame, file_name)
    alignment = frame[TARGET]
    return {
        "file": file_name,
        "rows": len(frame),
        "columns": len(frame.columns),
        "cells_missing": int(frame.isna().sum().sum()),
        "duplicate_name_rows": int(frame[NAME_COLUMN].duplicated(keep="first").sum()),
        "alignment_good": int(alignment.eq("Good").sum()),
        "alignment_bad": int(alignment.eq("Bad").sum()),
        "alignment_neutral": int(alignment.eq("Neutral").sum()),
        "alignment_blank": int(_is_blank(alignment).sum()),
    }


def audit_columns(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Step 1 per-column view (T1b): name, data type and missing count in each file."""
    rows = []
    for column in train.columns:
        rows.append({
            "column": column,
            "dtype_train": str(train[column].dtype),
            "dtype_test": str(test[column].dtype) if column in test.columns else "absent",
            "missing_train": int(train[column].isna().sum()),
            "missing_test": int(test[column].isna().sum()) if column in test.columns else np.nan,
            "used_in_models": "input" if column in FEATURES else ("target" if column == TARGET else ("label only" if column == NAME_COLUMN else "not used")),
        })
    return pd.DataFrame(rows)


def _deduplicate(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    duplicate_mask = frame[NAME_COLUMN].duplicated(keep="first")
    return frame.loc[~duplicate_mask].copy(), int(duplicate_mask.sum())


def _mark_missing(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """Step 3: make the six scores numeric; blanks and 0 become NaN."""
    conversions: dict[str, dict[str, int]] = {}
    for column in FEATURES:
        original = frame[column]
        blank_mask = _is_blank(original)
        numeric = pd.to_numeric(original.mask(blank_mask), errors="coerce")
        zero_mask = numeric.eq(0)
        conversions[column] = {"zeros_to_nan": int(zero_mask.sum()), "blanks_to_nan": int(blank_mask.sum())}
        frame[column] = numeric.mask(zero_mask, np.nan).astype(float)
    return frame, conversions


def _remove_weak(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Step 4: drop characters with 3 or more of the 6 scores missing."""
    weak_mask = frame[FEATURES].isna().sum(axis=1).ge(3)
    return frame.loc[~weak_mask].copy(), int(weak_mask.sum())


def prepare_datasets(train_path: str | Path, test_path: str | Path) -> DatasetBundle:
    """Apply cleaning steps 1-4 to both files in the same way and build Clean Sets A and B.

    Step 5 (median fill) is deliberately NOT done here: it happens inside each model's
    Pipeline so the medians come from training data only.
    """
    train_path = Path(train_path)
    test_path = Path(test_path)
    if not train_path.exists() or not test_path.exists():
        missing = [str(path) for path in (train_path, test_path) if not path.exists()]
        raise FileNotFoundError("Missing required assignment data: " + ", ".join(missing))

    train_raw = pd.read_csv(train_path)
    test_raw = pd.read_csv(test_path)

    # Step 1 - inspect
    audit = pd.DataFrame([audit_frame(train_raw, "train.csv"), audit_frame(test_raw, "test.csv")])
    columns = audit_columns(train_raw, test_raw)

    # Step 2 - duplicates: same name twice in a file -> keep first; name in both files -> drop from train
    train_dedup, train_dups = _deduplicate(train_raw)
    test_dedup, test_dups = _deduplicate(test_raw)
    overlap = set(train_dedup[NAME_COLUMN].dropna()) & set(test_dedup[NAME_COLUMN].dropna())
    train_overlap_removed = int(train_dedup[NAME_COLUMN].isin(overlap).sum())
    train_dedup = train_dedup.loc[~train_dedup[NAME_COLUMN].isin(overlap)].copy()

    # Step 3 - mark missing
    train_marked, train_conv = _mark_missing(train_dedup)
    test_marked, test_conv = _mark_missing(test_dedup)

    # Step 4 - remove weak rows
    train_clean, train_weak = _remove_weak(train_marked)
    test_clean, test_weak = _remove_weak(test_marked)

    # Clean Set A: all cleaned train.csv characters (alignment kept aside, not used by clustering)
    train_clean_a = train_clean.copy()

    # Clean Set B: Good/Bad rows only, both files
    def _clean_b(frame: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
        neutral = int(frame[TARGET].eq("Neutral").sum())
        blank = int(_is_blank(frame[TARGET]).sum())
        subset = frame.loc[frame[TARGET].isin(LABEL_MAP)].copy()
        subset["target"] = subset[TARGET].map(LABEL_MAP).astype(int)
        return subset, neutral, blank

    train_clean_b, train_neutral, train_blank = _clean_b(train_clean)
    test_clean_b, test_neutral, test_blank = _clean_b(test_clean)

    row_counts = pd.DataFrame([
        {"step": "Loaded", "train.csv": len(train_raw), "test.csv": len(test_raw)},
        {"step": "After step 2 (duplicates)", "train.csv": len(train_dedup), "test.csv": len(test_dedup)},
        {"step": "After step 4 (weak rows)", "train.csv": len(train_clean), "test.csv": len(test_clean)},
        {"step": "Clean Set A", "train.csv": len(train_clean_a), "test.csv": "not used"},
        {"step": "Clean Set B", "train.csv": len(train_clean_b), "test.csv": len(test_clean_b)},
    ])
    removal_detail = pd.DataFrame([
        {"removed by": "Step 2: same name twice in the file", "train.csv": train_dups, "test.csv": test_dups},
        {"removed by": "Step 2: name also in test.csv (removed from train.csv)", "train.csv": train_overlap_removed, "test.csv": 0},
        {"removed by": "Step 4: 3 or more scores missing", "train.csv": train_weak, "test.csv": test_weak},
        {"removed by": "Clean Set B: alignment Neutral", "train.csv": train_neutral, "test.csv": test_neutral},
        {"removed by": "Clean Set B: alignment blank", "train.csv": train_blank, "test.csv": test_blank},
    ])
    conversion_rows = []
    for column in FEATURES:
        conversion_rows.append({
            "score column": column,
            "train 0 -> NaN": train_conv[column]["zeros_to_nan"],
            "train blank -> NaN": train_conv[column]["blanks_to_nan"],
            "test 0 -> NaN": test_conv[column]["zeros_to_nan"],
            "test blank -> NaN": test_conv[column]["blanks_to_nan"],
        })
    score_conversions = pd.DataFrame(conversion_rows)

    return DatasetBundle(
        train_raw=train_raw,
        test_raw=test_raw,
        train_clean_a=train_clean_a,
        train_clean_b=train_clean_b,
        test_clean_b=test_clean_b,
        audit=audit,
        row_counts=row_counts,
        audit_columns=columns,
        score_conversions=score_conversions,
        removal_detail=removal_detail,
    )
