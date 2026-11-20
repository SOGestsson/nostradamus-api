"""Item ids are opaque labels: a whole number stays a number, anything else stays the exact text sent.

Callers match results back to their own items by id, so "00123" must not come back
as 123 and "RK-11442" must not come back as 0.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

# What a row without an id has always been grouped under in the simulator input.
MISSING_ITEM_ID = 0


def normalize_item_id(value: Any) -> int | str:
    """Return a whole number as int and everything else as its text, unchanged."""
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return int(value)
    return value if isinstance(value, str) else str(value)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (float, np.floating)):
        return math.isnan(value)
    return isinstance(value, str) and not value.strip()


def coerce_item_id_column(values: pd.Series) -> pd.Series:
    """Normalize a column of ids. All-numeric columns stay int64, as before."""
    if pd.api.types.is_integer_dtype(values.dtype):
        return values.astype("int64")

    ids = [MISSING_ITEM_ID if _is_missing(v) else normalize_item_id(v) for v in values.tolist()]
    if all(isinstance(i, int) for i in ids):
        try:
            return pd.Series(ids, index=values.index, dtype="int64")
        except OverflowError:
            pass
    return pd.Series(ids, index=values.index, dtype=object)
