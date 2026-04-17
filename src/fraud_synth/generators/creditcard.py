"""SyntheticCreditCardGenerator — procedural ULB-style credit card fraud data."""
from __future__ import annotations

import math
from typing import List

import numpy as np

from ..event import EDGE_FEAT_DIM, GraphEvent
from .base import FraudDatasetGenerator, FraudPatternType


class SyntheticCreditCardGenerator(FraudDatasetGenerator):
    """ULB-style credit card transactions with temporal-anomaly fraud.

    Labels are allocated deterministically to hit ``fraud_rate`` exactly
    (not sampled probabilistically).
    """

    name = "synthetic_creditcard"
    description = "Procedural ULB-style credit card transactions with temporal-anomaly fraud."
    pattern_types = [FraudPatternType.TEMPORAL_ANOMALY]

    def __init__(
        self,
        data_path: str = "",
        node_id_offset: int = 0,
        num_transactions: int = 500,
        fraud_rate: float = 0.0017,
        seed: int = 42,
        **kwargs,
    ) -> None:
        super().__init__(data_path=data_path, node_id_offset=node_id_offset)
        self.num_transactions = num_transactions
        self.fraud_rate = fraud_rate
        self.seed = seed

    def load_and_transform(self) -> list:
        rng = np.random.default_rng(self.seed + self.node_id_offset)

        num_cards = max(20, self.num_transactions // 8)
        num_merchants = max(10, self.num_transactions // 20)
        num_local = num_cards + num_merchants
        base_ts = 1_609_459_200.0

        n_fraud = max(0, round(self.num_transactions * self.fraud_rate))
        n_legit = self.num_transactions - n_fraud

        labels = np.array([1] * n_fraud + [0] * n_legit, dtype=np.int8)
        rng.shuffle(labels)

        events: List[GraphEvent] = []
        for i, label in enumerate(labels):
            card = int(rng.integers(0, num_cards))
            merchant = num_cards + int(rng.integers(0, num_merchants))
            ts = base_ts + i * 60.0 + float(rng.uniform(-30.0, 30.0))
            amount = float(rng.lognormal(3.0, 1.5))

            feat = np.zeros(EDGE_FEAT_DIM, dtype=np.float32)
            feat[0] = math.log1p(max(amount, 0.0)) / 14.0
            feat[1] = (ts % 86400.0) / 86400.0
            feat[2] = float(label == 1 and rng.random() < 0.6)
            for j in range(3, min(EDGE_FEAT_DIM, 9)):
                feat[j] = float(rng.standard_normal()) / 10.0
            feat[6] = ((ts // 86400) % 7) / 7.0
            feat[7] = float(((ts // 86400) % 7) >= 5)

            events.append(GraphEvent(
                src_id=self.node_id_offset + card,
                dst_id=self.node_id_offset + merchant,
                timestamp=ts,
                edge_features=feat,
                label=int(label),
                src_type="card",
                dst_type="merchant",
                edge_type="card_payment",
                pattern_type=FraudPatternType.TEMPORAL_ANOMALY.value,
                source_dataset=self.name,
            ))

        self._events = sorted(events, key=lambda e: e.timestamp)
        self._num_nodes = num_local
        return self._events
