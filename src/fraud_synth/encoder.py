"""FeatureEncoder — converts raw transaction dicts to fixed-dim float32 vectors."""
from __future__ import annotations

import math

import numpy as np

from .event import EDGE_FEAT_DIM


class FeatureEncoder:
    """Encodes raw feature dicts into shape (EDGE_FEAT_DIM,) float32 arrays.

    The layout matches the one used by the SAIL fraud generators so that
    downstream models trained on SAIL data can score events produced by this
    package and vice versa.

    Slots:
        [0]     log-normalised amount (log1p(amount) / 14)
        [1]     time-of-day fraction (0-1)
        [2]     cross_border flag
        [3]     channel encoding (0-1 float)
        [4]     velocity (clamped to [0, 1])
        [5]     time_since_last (days, capped at 1)
        [6]     day-of-week fraction
        [7]     weekend flag
        [8-19]  reserved for derived / model features (zeros)
    """

    def encode(self, raw: dict) -> np.ndarray:
        feat = np.zeros(EDGE_FEAT_DIM, dtype=np.float32)

        amount = float(raw.get("amount", 0.0))
        feat[0] = math.log1p(max(amount, 0.0)) / 14.0

        ts = float(raw.get("timestamp", 0.0))
        feat[1] = (ts % 86400.0) / 86400.0

        feat[2] = float(bool(raw.get("cross_border", False)))
        feat[3] = float(raw.get("channel", 0.0))
        feat[4] = min(float(raw.get("velocity", 0.0)) / 100.0, 1.0)
        feat[5] = min(float(raw.get("time_since_last", 0.0)) / 86400.0, 1.0)

        feat[6] = ((ts // 86400) % 7) / 7.0
        feat[7] = float(((ts // 86400) % 7) >= 5)

        return feat
