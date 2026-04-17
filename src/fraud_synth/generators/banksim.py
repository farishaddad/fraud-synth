"""SyntheticBankSimGenerator — procedural retail bank simulation data."""
from __future__ import annotations

import math
import random
from typing import List

import numpy as np

from ..event import EDGE_FEAT_DIM, GraphEvent
from .base import FraudDatasetGenerator, FraudPatternType


class SyntheticBankSimGenerator(FraudDatasetGenerator):
    """Retail-bank card transactions with card-cloning fraud patterns."""

    name = "synthetic_banksim"
    description = "Synthetic BankSim dataset — retail bank card transactions with card-cloning fraud."
    pattern_types = [FraudPatternType.CARD_CLONING, FraudPatternType.MCC_ANOMALY]

    def __init__(
        self,
        num_customers: int = 200,
        num_merchants: int = 50,
        num_transactions: int = 1_000,
        fraud_rate: float = 0.05,
        data_path: str = "",
        node_id_offset: int = 0,
        seed: int = 7,
        **kwargs,
    ) -> None:
        super().__init__(data_path=data_path, node_id_offset=node_id_offset)
        self.num_customers = num_customers
        self.num_merchants = num_merchants
        self.num_transactions = num_transactions
        self.fraud_rate = fraud_rate
        self.seed = seed

    def load_and_transform(self) -> list:
        rng = random.Random(self.seed + self.node_id_offset)
        events: List[GraphEvent] = []

        num_local_nodes = self.num_customers + self.num_merchants
        base_ts = 1_609_459_200.0
        span_s = 365 * 86400.0

        for i in range(self.num_transactions):
            customer = rng.randint(0, self.num_customers - 1)
            merchant = self.num_customers + rng.randint(0, self.num_merchants - 1)
            ts = base_ts + i * span_s / self.num_transactions
            amount = rng.lognormvariate(3.5, 1.2)
            is_fraud = rng.random() < self.fraud_rate

            feat = np.zeros(EDGE_FEAT_DIM, dtype=np.float32)
            feat[0] = math.log1p(max(amount, 0.0)) / 14.0
            feat[1] = (ts % 86400.0) / 86400.0
            feat[2] = float(is_fraud and rng.random() < 0.5)
            feat[3] = rng.uniform(0.0, 1.0)
            feat[6] = ((ts // 86400) % 7) / 7.0
            feat[7] = float(((ts // 86400) % 7) >= 5)

            events.append(GraphEvent(
                src_id=self.node_id_offset + customer,
                dst_id=self.node_id_offset + merchant,
                timestamp=ts,
                edge_features=feat,
                label=1 if is_fraud else 0,
                src_type="customer",
                dst_type="merchant",
                edge_type="purchase",
                pattern_type=FraudPatternType.CARD_CLONING.value if is_fraud else "",
                source_dataset=self.name,
            ))

        self._events = sorted(events, key=lambda e: e.timestamp)
        self._num_nodes = num_local_nodes
        return self._events
