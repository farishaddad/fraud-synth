"""Synthetic AML and Threat Intel generators."""
from __future__ import annotations

import math
import random
from typing import List

import numpy as np

from ..event import EDGE_FEAT_DIM, GraphEvent
from .base import FraudDatasetGenerator, FraudPatternType


def _make_features(
    amount: float,
    timestamp: float,
    cross_border: bool = False,
    rng: random.Random | None = None,
) -> np.ndarray:
    feat = np.zeros(EDGE_FEAT_DIM, dtype=np.float32)
    feat[0] = math.log1p(max(amount, 0.0)) / 14.0
    feat[1] = (timestamp % 86400.0) / 86400.0
    feat[2] = float(cross_border)
    feat[3] = (rng or random).uniform(0.0, 1.0)
    feat[6] = ((timestamp // 86400) % 7) / 7.0
    feat[7] = float(((timestamp // 86400) % 7) >= 5)
    return feat


class SyntheticAMLGenerator(FraudDatasetGenerator):
    """Anti-Money-Laundering dataset with mule-network + fan-out patterns."""

    name = "synthetic_aml"
    description = "Synthetic AML dataset with mule network, fan-out, and layering patterns."
    pattern_types = [
        FraudPatternType.MULE_NETWORK,
        FraudPatternType.FAN_OUT,
        FraudPatternType.AML,
    ]

    def __init__(
        self,
        num_legit_txns: int = 500,
        num_mule_networks: int = 5,
        data_path: str = "",
        node_id_offset: int = 0,
        fraud_rate: float = 0.1,
        num_transactions: int | None = None,
        seed: int = 42,
        **kwargs,
    ) -> None:
        super().__init__(data_path=data_path, node_id_offset=node_id_offset)
        if num_transactions is not None:
            num_legit_txns = num_transactions
        self.num_legit_txns = num_legit_txns
        self.num_mule_networks = num_mule_networks
        self.fraud_rate = fraud_rate
        self.seed = seed

    def load_and_transform(self) -> list:
        rng = random.Random(self.seed + self.node_id_offset)
        events: List[GraphEvent] = []

        num_accounts = max(50, self.num_legit_txns // 5)
        base_ts = 1_609_459_200.0  # 2021-01-01 00:00 UTC

        for i in range(self.num_legit_txns):
            src = rng.randint(0, num_accounts - 1)
            dst = rng.randint(0, num_accounts - 1)
            while dst == src:
                dst = rng.randint(0, num_accounts - 1)
            ts = base_ts + i * 60.0 + rng.uniform(-30.0, 30.0)
            amount = rng.lognormvariate(4.0, 1.5)
            events.append(GraphEvent(
                src_id=self.node_id_offset + src,
                dst_id=self.node_id_offset + dst,
                timestamp=ts,
                edge_features=_make_features(amount, ts, rng=rng),
                label=0,
                src_type="account",
                dst_type="account",
                edge_type="transfer",
                source_dataset=self.name,
            ))

        node_cursor = num_accounts
        fraud_ts = base_ts + self.num_legit_txns * 60.0

        for _ in range(self.num_mule_networks):
            source = node_cursor
            mule = node_cursor + 1
            num_sinks = rng.randint(3, 7)
            sinks = list(range(node_cursor + 2, node_cursor + 2 + num_sinks))
            node_cursor += 2 + num_sinks

            amount = rng.uniform(5_000.0, 50_000.0)
            events.append(GraphEvent(
                src_id=self.node_id_offset + source,
                dst_id=self.node_id_offset + mule,
                timestamp=fraud_ts,
                edge_features=_make_features(amount, fraud_ts, cross_border=True, rng=rng),
                label=1,
                src_type="account",
                dst_type="account",
                edge_type="transfer",
                pattern_type=FraudPatternType.MULE_NETWORK.value,
                source_dataset=self.name,
            ))
            fraud_ts += rng.uniform(30.0, 300.0)

            for sink in sinks:
                sub_amount = amount / len(sinks) * rng.uniform(0.8, 1.2)
                events.append(GraphEvent(
                    src_id=self.node_id_offset + mule,
                    dst_id=self.node_id_offset + sink,
                    timestamp=fraud_ts,
                    edge_features=_make_features(sub_amount, fraud_ts, rng=rng),
                    label=1,
                    src_type="account",
                    dst_type="account",
                    edge_type="transfer",
                    pattern_type=FraudPatternType.FAN_OUT.value,
                    source_dataset=self.name,
                ))
                fraud_ts += rng.uniform(10.0, 60.0)

        self._events = sorted(events, key=lambda e: e.timestamp)
        self._num_nodes = node_cursor
        return self._events


class SyntheticThreatIntelGenerator(FraudDatasetGenerator):
    """Threat intelligence dataset linking IoC nodes to account takeovers."""

    name = "synthetic_threat_intel"
    description = "Synthetic threat intelligence dataset with IoC-linked account fraud patterns."
    pattern_types = [
        FraudPatternType.THREAT_INTEL,
        FraudPatternType.ACCOUNT_TAKEOVER,
    ]

    def __init__(
        self,
        num_indicators: int = 20,
        num_accounts: int = 100,
        data_path: str = "",
        node_id_offset: int = 0,
        fraud_rate: float = 0.2,
        num_transactions: int | None = None,
        seed: int = 99,
        **kwargs,
    ) -> None:
        super().__init__(data_path=data_path, node_id_offset=node_id_offset)
        if num_transactions is not None:
            num_accounts = num_transactions
        self.num_indicators = num_indicators
        self.num_accounts = num_accounts
        self.fraud_rate = fraud_rate
        self.seed = seed

    def load_and_transform(self) -> list:
        rng = random.Random(self.seed + self.node_id_offset)
        events: List[GraphEvent] = []

        num_local_nodes = self.num_indicators + self.num_accounts
        base_ts = 1_609_459_200.0

        num_legit = self.num_accounts * 2
        for i in range(num_legit):
            src = self.num_indicators + rng.randint(0, self.num_accounts - 1)
            dst = self.num_indicators + rng.randint(0, self.num_accounts - 1)
            while dst == src:
                dst = self.num_indicators + rng.randint(0, self.num_accounts - 1)
            ts = base_ts + i * 120.0
            amount = rng.uniform(10.0, 2_000.0)
            events.append(GraphEvent(
                src_id=self.node_id_offset + src,
                dst_id=self.node_id_offset + dst,
                timestamp=ts,
                edge_features=_make_features(amount, ts, rng=rng),
                label=0,
                src_type="account",
                dst_type="account",
                edge_type="transfer",
                source_dataset=self.name,
            ))

        fraud_ts = base_ts + num_legit * 120.0
        for ioc_idx in range(self.num_indicators):
            linked_count = rng.randint(2, 5)
            for _ in range(linked_count):
                acc = self.num_indicators + rng.randint(0, self.num_accounts - 1)
                amount = rng.uniform(100.0, 10_000.0)
                events.append(GraphEvent(
                    src_id=self.node_id_offset + ioc_idx,
                    dst_id=self.node_id_offset + acc,
                    timestamp=fraud_ts,
                    edge_features=_make_features(amount, fraud_ts, cross_border=True, rng=rng),
                    label=1,
                    src_type="ioc",
                    dst_type="account",
                    edge_type="ioc_link",
                    pattern_type=FraudPatternType.THREAT_INTEL.value,
                    source_dataset=self.name,
                ))
                fraud_ts += rng.uniform(30.0, 600.0)

        self._events = sorted(events, key=lambda e: e.timestamp)
        self._num_nodes = num_local_nodes
        return self._events
