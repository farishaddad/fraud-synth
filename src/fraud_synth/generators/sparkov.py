"""SyntheticSparkovGenerator — procedural geo-temporal credit card fraud data."""
from __future__ import annotations

import math
from typing import List

import numpy as np

from ..event import EDGE_FEAT_DIM, GraphEvent
from .base import FraudDatasetGenerator, FraudPatternType

_MERCHANT_CATEGORIES = [
    "grocery_pos", "gas_transport", "home", "shopping_net", "misc_net",
    "kids_pets", "entertainment", "food_dining", "health_fitness", "travel",
]


class SyntheticSparkovGenerator(FraudDatasetGenerator):
    """Sparkov-style credit card data with geo-temporal fraud patterns.

    Fraud events place the customer and merchant in geographically distant
    regions; legit events pick a nearby merchant. Labels are allocated
    deterministically to hit ``fraud_rate`` exactly.
    """

    name = "synthetic_sparkov"
    description = "Procedural Sparkov-style credit card data with geo-temporal fraud patterns."
    pattern_types = [FraudPatternType.GEO_TEMPORAL]

    def __init__(
        self,
        data_path: str = "",
        node_id_offset: int = 0,
        num_transactions: int = 500,
        fraud_rate: float = 0.0058,
        seed: int = 42,
        **kwargs,
    ) -> None:
        super().__init__(data_path=data_path, node_id_offset=node_id_offset)
        self.num_transactions = num_transactions
        self.fraud_rate = fraud_rate
        self.seed = seed

    def load_and_transform(self) -> list:
        rng = np.random.default_rng(self.seed + self.node_id_offset)

        num_cards = max(30, self.num_transactions // 10)
        num_merchants = max(20, self.num_transactions // 15)
        num_local = num_cards + num_merchants
        base_ts = 1_609_459_200.0

        cust_lat = rng.uniform(25.0, 48.0, size=num_cards)
        cust_lon = rng.uniform(-125.0, -67.0, size=num_cards)
        merch_lat = rng.uniform(25.0, 48.0, size=num_merchants)
        merch_lon = rng.uniform(-125.0, -67.0, size=num_merchants)

        n_fraud = max(0, round(self.num_transactions * self.fraud_rate))
        n_legit = self.num_transactions - n_fraud
        labels = np.array([1] * n_fraud + [0] * n_legit, dtype=np.int8)
        rng.shuffle(labels)

        events: List[GraphEvent] = []
        for i, label in enumerate(labels):
            card = int(rng.integers(0, num_cards))
            if label == 1:
                distant = [
                    m for m in range(num_merchants)
                    if abs(merch_lat[m] - cust_lat[card]) > 10
                       or abs(merch_lon[m] - cust_lon[card]) > 20
                ]
                if distant:
                    merchant = distant[int(rng.integers(0, len(distant)))]
                else:
                    merchant = int(rng.integers(0, num_merchants))
            else:
                near = [
                    m for m in range(num_merchants)
                    if abs(merch_lat[m] - cust_lat[card]) <= 5
                       and abs(merch_lon[m] - cust_lon[card]) <= 10
                ]
                if near:
                    merchant = near[int(rng.integers(0, len(near)))]
                else:
                    merchant = int(rng.integers(0, num_merchants))

            ts = base_ts + i * 3_600.0 + float(rng.uniform(-1800.0, 1800.0))
            amount = float(rng.lognormal(3.0, 1.3))

            dlat = merch_lat[merchant] - cust_lat[card]
            dlon = merch_lon[merchant] - cust_lon[card]
            geo_dist = math.sqrt(dlat ** 2 + (dlon * 0.85) ** 2)

            cat_idx = int(rng.integers(0, len(_MERCHANT_CATEGORIES)))

            feat = np.zeros(EDGE_FEAT_DIM, dtype=np.float32)
            feat[0] = min(geo_dist / 50.0, 1.0)
            feat[1] = float(cat_idx) / len(_MERCHANT_CATEGORIES)
            feat[2] = math.log1p(max(amount, 0.0)) / 14.0
            feat[3] = (ts % 86400.0) / 86400.0
            feat[4] = float(label == 1)
            feat[6] = ((ts // 86400) % 7) / 7.0
            feat[7] = float(((ts // 86400) % 7) >= 5)

            events.append(GraphEvent(
                src_id=self.node_id_offset + card,
                dst_id=self.node_id_offset + num_cards + merchant,
                timestamp=ts,
                edge_features=feat,
                label=int(label),
                src_type="card",
                dst_type="merchant",
                edge_type="card_swipe",
                pattern_type=FraudPatternType.GEO_TEMPORAL.value,
                source_dataset=self.name,
            ))

        self._events = sorted(events, key=lambda e: e.timestamp)
        self._num_nodes = num_local
        return self._events
