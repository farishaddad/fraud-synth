"""SyntheticIEEECISGenerator — procedural e-commerce fraud data."""
from __future__ import annotations

import math
from typing import List

import numpy as np

from ..event import EDGE_FEAT_DIM, GraphEvent
from .base import FraudDatasetGenerator, FraudPatternType


class SyntheticIEEECISGenerator(FraudDatasetGenerator):
    """IEEE-CIS-style online purchase data with card-not-present fraud.

    Labels are allocated deterministically to hit ``fraud_rate`` exactly.
    """

    name = "synthetic_ieee_cis"
    description = "Procedural IEEE-CIS-style online purchase data with card-not-present fraud."
    pattern_types = [FraudPatternType.CARD_NOT_PRESENT]

    def __init__(
        self,
        data_path: str = "",
        node_id_offset: int = 0,
        num_transactions: int = 500,
        fraud_rate: float = 0.035,
        seed: int = 42,
        **kwargs,
    ) -> None:
        super().__init__(data_path=data_path, node_id_offset=node_id_offset)
        self.num_transactions = num_transactions
        self.fraud_rate = fraud_rate
        self.seed = seed

    def load_and_transform(self) -> list:
        rng = np.random.default_rng(self.seed + self.node_id_offset)

        num_cards = max(20, self.num_transactions // 10)
        num_addrs = max(20, self.num_transactions // 8)
        num_local = num_cards + num_addrs
        base_ts = 1_546_300_800.0  # 2019-01-01

        n_fraud = max(0, round(self.num_transactions * self.fraud_rate))
        n_legit = self.num_transactions - n_fraud
        labels = np.array([1] * n_fraud + [0] * n_legit, dtype=np.int8)
        rng.shuffle(labels)

        events: List[GraphEvent] = []
        for i, label in enumerate(labels):
            card = int(rng.integers(0, num_cards))
            addr = num_cards + int(rng.integers(0, num_addrs))
            delta = float(rng.uniform(0.0, 180 * 86400.0))
            ts = base_ts + delta
            amount = float(rng.lognormal(4.0, 1.2))

            feat = np.zeros(EDGE_FEAT_DIM, dtype=np.float32)
            feat[0] = math.log1p(max(amount, 0.0)) / 14.0
            feat[1] = (ts % 86400.0) / 86400.0
            feat[2] = float(label == 1)
            for j in range(3, min(EDGE_FEAT_DIM, 7)):
                feat[j] = float(rng.integers(0, 256)) / 256.0
            feat[6] = ((ts // 86400) % 7) / 7.0
            feat[7] = float(((ts // 86400) % 7) >= 5)

            events.append(GraphEvent(
                src_id=self.node_id_offset + card,
                dst_id=self.node_id_offset + addr,
                timestamp=ts,
                edge_features=feat,
                label=int(label),
                src_type="card",
                dst_type="address",
                edge_type="online_purchase",
                pattern_type=FraudPatternType.CARD_NOT_PRESENT.value,
                source_dataset=self.name,
            ))

        self._events = sorted(events, key=lambda e: e.timestamp)
        self._num_nodes = num_local
        return self._events
