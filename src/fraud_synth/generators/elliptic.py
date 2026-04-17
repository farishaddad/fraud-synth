"""SyntheticEllipticGenerator — procedural Bitcoin transaction graph data."""
from __future__ import annotations

from typing import List

import numpy as np

from ..event import EDGE_FEAT_DIM, GraphEvent
from .base import FraudDatasetGenerator, FraudPatternType


class SyntheticEllipticGenerator(FraudDatasetGenerator):
    """Elliptic-style Bitcoin transaction graph with layered laundering patterns.

    Labels: 1=illicit, 0=licit. Fraud rate is met exactly.
    """

    name = "synthetic_elliptic"
    description = "Procedural Elliptic-style Bitcoin transaction graph with layered laundering patterns."
    pattern_types = [FraudPatternType.MONEY_LAUNDERING]

    def __init__(
        self,
        data_path: str = "",
        node_id_offset: int = 0,
        num_transactions: int = 500,
        fraud_rate: float = 0.09,
        seed: int = 42,
        **kwargs,
    ) -> None:
        super().__init__(data_path=data_path, node_id_offset=node_id_offset)
        self.num_transactions = num_transactions
        self.fraud_rate = fraud_rate
        self.seed = seed

    def load_and_transform(self) -> list:
        rng = np.random.default_rng(self.seed + self.node_id_offset)

        num_nodes = max(50, self.num_transactions // 3)
        num_local = num_nodes
        n_timesteps = 49  # matches the real Elliptic dataset
        base_ts = 1_483_228_800.0  # 2017-01-01

        n_illicit = max(0, round(self.num_transactions * self.fraud_rate))
        n_licit = self.num_transactions - n_illicit
        labels = np.array([1] * n_illicit + [0] * n_licit, dtype=np.int8)
        rng.shuffle(labels)

        events: List[GraphEvent] = []
        for i, label in enumerate(labels):
            src = int(rng.integers(0, num_nodes))
            dst = int(rng.integers(0, num_nodes))
            while dst == src:
                dst = int(rng.integers(0, num_nodes))

            ts_step = int(rng.integers(0, n_timesteps))
            ts = base_ts + ts_step * 86400.0 + float(rng.uniform(0.0, 86400.0))

            feat = np.zeros(EDGE_FEAT_DIM, dtype=np.float32)
            feat[1] = (ts % 86400.0) / 86400.0
            feat[2] = float(label == 1)
            feat[6] = ((ts // 86400) % 7) / 7.0
            feat[7] = float(((ts // 86400) % 7) >= 5)
            for j in range(3, min(EDGE_FEAT_DIM, 8)):
                feat[j] = float(rng.standard_normal()) / 5.0

            events.append(GraphEvent(
                src_id=self.node_id_offset + src,
                dst_id=self.node_id_offset + dst,
                timestamp=ts,
                edge_features=feat,
                label=int(label),
                src_type="btc_txn",
                dst_type="btc_txn",
                edge_type="btc_transfer",
                pattern_type=FraudPatternType.MONEY_LAUNDERING.value,
                source_dataset=self.name,
            ))

        self._events = sorted(events, key=lambda e: e.timestamp)
        self._num_nodes = num_local
        return self._events
