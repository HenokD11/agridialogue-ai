"""Intervals that treat the scenario, not the dialogue, as the unit."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy import stats


def by_group(values, groups) -> np.ndarray:
    box = defaultdict(list)
    for v, g in zip(values, groups):
        box[g].append(float(v))
    return np.array([np.mean(v) for v in box.values()])


def mean_t(values, groups) -> dict:
    """Mean of group means with a 95% t interval. Pass differences for a paired comparison."""
    m = by_group(values, groups)
    half = stats.t.ppf(0.975, len(m) - 1) * m.std(ddof=1) / np.sqrt(len(m)) if len(m) > 1 else float("nan")
    return {"mean": round(float(m.mean()), 3), "ci95_t": [round(float(m.mean() - half), 3), round(float(m.mean() + half), 3)],
            "groups": len(m), "n": len(list(values))}
