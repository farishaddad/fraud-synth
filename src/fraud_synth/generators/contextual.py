"""Contextual signal generators — normal behaviour for false-positive reduction."""
from __future__ import annotations

import math
import random
from typing import List, TYPE_CHECKING

import numpy as np

from ..event import EDGE_FEAT_DIM, GraphEvent
from .base import FraudDatasetGenerator, FraudPatternType

if TYPE_CHECKING:
    from ..registry import DatasetRegistry


class CustomerBehaviorGenerator(FraudDatasetGenerator):
    """Normal customer behaviour — payroll, recurring bills, ATM withdrawals.

    Emits only label=0 events; useful as a background signal when training
    anomaly detectors on the mixed-output of the fraud generators.
    """

    name = "customer_behavior"
    description = "Normal customer behaviour — payroll, bills, ATM withdrawals."
    pattern_types: List[FraudPatternType] = []

    def __init__(
        self,
        num_customers: int = 500,
        seed: int = 42,
        data_path: str = "",
        node_id_offset: int = 0,
        **kwargs,
    ) -> None:
        super().__init__(data_path=data_path, node_id_offset=node_id_offset)
        self.num_customers = num_customers
        self.seed = seed

    def load_and_transform(self) -> list:
        rng = random.Random(self.seed + self.node_id_offset)
        events: List[GraphEvent] = []

        num_merchants = max(50, self.num_customers // 5)
        num_local = self.num_customers + num_merchants
        base_ts = 1_609_459_200.0

        for cust in range(self.num_customers):
            num_txns = rng.randint(4, 12)
            for t in range(num_txns):
                merchant = self.num_customers + rng.randint(0, num_merchants - 1)
                ts = base_ts + (cust * num_txns + t) * 3_600.0 * rng.uniform(0.5, 2.0)
                amount = rng.lognormvariate(3.5, 0.8)

                feat = np.zeros(EDGE_FEAT_DIM, dtype=np.float32)
                feat[0] = math.log1p(max(amount, 0.0)) / 14.0
                feat[1] = (ts % 86400.0) / 86400.0
                feat[6] = ((ts // 86400) % 7) / 7.0
                feat[7] = float(((ts // 86400) % 7) >= 5)

                events.append(GraphEvent(
                    src_id=self.node_id_offset + cust,
                    dst_id=self.node_id_offset + merchant,
                    timestamp=ts,
                    edge_features=feat,
                    label=0,
                    src_type="customer",
                    dst_type="merchant",
                    edge_type="purchase",
                    source_dataset=self.name,
                ))

        self._events = sorted(events, key=lambda e: e.timestamp)
        self._num_nodes = num_local
        return self._events


class MerchantCategoryGenerator(FraudDatasetGenerator):
    """Normal merchant-category spending patterns."""

    name = "merchant_category_signals"
    description = "Normal merchant category spending signals for false-positive reduction."
    pattern_types: List[FraudPatternType] = []

    def __init__(
        self,
        num_customers: int = 200,
        seed: int = 77,
        data_path: str = "",
        node_id_offset: int = 0,
        **kwargs,
    ) -> None:
        super().__init__(data_path=data_path, node_id_offset=node_id_offset)
        self.num_customers = num_customers
        self.seed = seed

    def load_and_transform(self) -> list:
        rng = random.Random(self.seed + self.node_id_offset)
        events: List[GraphEvent] = []

        categories = ["grocery", "gas", "restaurant", "pharmacy", "utility"]
        num_cat_nodes = len(categories)
        num_local = self.num_customers + num_cat_nodes
        base_ts = 1_609_459_200.0

        for i in range(self.num_customers * 3):
            cust = rng.randint(0, self.num_customers - 1)
            cat_idx = rng.randint(0, num_cat_nodes - 1)
            cat_node = self.num_customers + cat_idx
            ts = base_ts + i * 7_200.0
            amount = rng.uniform(5.0, 300.0)

            feat = np.zeros(EDGE_FEAT_DIM, dtype=np.float32)
            feat[0] = math.log1p(max(amount, 0.0)) / 14.0
            feat[1] = (ts % 86400.0) / 86400.0
            feat[3] = cat_idx / num_cat_nodes

            events.append(GraphEvent(
                src_id=self.node_id_offset + cust,
                dst_id=self.node_id_offset + cat_node,
                timestamp=ts,
                edge_features=feat,
                label=0,
                src_type="customer",
                dst_type="merchant_category",
                edge_type="category_spend",
                source_dataset=self.name,
            ))

        self._events = sorted(events, key=lambda e: e.timestamp)
        self._num_nodes = num_local
        return self._events


def register_contextual_generators(
    registry: "DatasetRegistry",
    num_customers: int = 500,
    seed: int = 42,
) -> None:
    """Register all contextual signal generators into *registry*."""
    registry.register(CustomerBehaviorGenerator(num_customers=num_customers, seed=seed))
    registry.register(MerchantCategoryGenerator(num_customers=num_customers // 2, seed=seed + 1))
