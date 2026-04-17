"""SyntheticPaySimGenerator — procedural mobile money simulation data."""
from __future__ import annotations

import math
from typing import List

import numpy as np

from ..event import EDGE_FEAT_DIM, GraphEvent
from .base import FraudDatasetGenerator, FraudPatternType

_TX_TYPES = ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"]


class SyntheticPaySimGenerator(FraudDatasetGenerator):
    """PaySim-style mobile money simulation with money-mule fraud.

    Labels are allocated deterministically to hit ``fraud_rate`` exactly.
    """

    name = "synthetic_paysim"
    description = "Procedural PaySim-style mobile money simulation with money-mule fraud."
    pattern_types = [FraudPatternType.MONEY_MULE]

    def __init__(
        self,
        data_path: str = "",
        node_id_offset: int = 0,
        num_transactions: int = 500,
        fraud_rate: float = 0.0013,
        seed: int = 42,
        **kwargs,
    ) -> None:
        super().__init__(data_path=data_path, node_id_offset=node_id_offset)
        self.num_transactions = num_transactions
        self.fraud_rate = fraud_rate
        self.seed = seed

    def load_and_transform(self) -> list:
        rng = np.random.default_rng(self.seed + self.node_id_offset)

        num_accounts = max(50, self.num_transactions // 5)
        num_local = num_accounts
        base_ts = 1_609_459_200.0

        n_fraud = max(0, round(self.num_transactions * self.fraud_rate))
        n_legit = self.num_transactions - n_fraud
        labels = np.array([1] * n_fraud + [0] * n_legit, dtype=np.int8)
        rng.shuffle(labels)

        events: List[GraphEvent] = []
        for i, label in enumerate(labels):
            src = int(rng.integers(0, num_accounts))
            dst = int(rng.integers(0, num_accounts))
            while dst == src:
                dst = int(rng.integers(0, num_accounts))

            ts = base_ts + i * 3_600.0
            amount = float(rng.lognormal(3.5, 1.5))
            tx_type_idx = int(rng.integers(0, len(_TX_TYPES)))
            tx_type = _TX_TYPES[tx_type_idx]

            feat = np.zeros(EDGE_FEAT_DIM, dtype=np.float32)
            feat[0] = float(tx_type_idx) / len(_TX_TYPES)
            feat[1] = math.log1p(max(amount, 0.0)) / 14.0
            feat[2] = (ts % 86400.0) / 86400.0
            feat[3] = float(label == 1)
            feat[6] = ((ts // 86400) % 7) / 7.0
            feat[7] = float(((ts // 86400) % 7) >= 5)

            events.append(GraphEvent(
                src_id=self.node_id_offset + src,
                dst_id=self.node_id_offset + dst,
                timestamp=ts,
                edge_features=feat,
                label=int(label),
                src_type="account",
                dst_type="account",
                edge_type=tx_type.lower(),
                pattern_type=FraudPatternType.MONEY_MULE.value,
                source_dataset=self.name,
            ))

        self._events = sorted(events, key=lambda e: e.timestamp)
        self._num_nodes = num_local
        return self._events
