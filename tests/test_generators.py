"""Sanity tests for every bundled generator."""
from __future__ import annotations

import numpy as np
import pytest

from fraud_synth import (
    EDGE_FEAT_DIM,
    FraudDatasetGenerator,
    GraphEvent,
    SyntheticAMLGenerator,
    SyntheticBankSimGenerator,
    SyntheticCreditCardGenerator,
    SyntheticEllipticGenerator,
    SyntheticIEEECISGenerator,
    SyntheticPaySimGenerator,
    SyntheticSparkovGenerator,
    SyntheticThreatIntelGenerator,
)

EXACT_RATE_GENERATORS = [
    SyntheticCreditCardGenerator,
    SyntheticEllipticGenerator,
    SyntheticIEEECISGenerator,
    SyntheticPaySimGenerator,
    SyntheticSparkovGenerator,
]

ALL_GENERATORS = [
    SyntheticAMLGenerator,
    SyntheticThreatIntelGenerator,
    SyntheticBankSimGenerator,
    *EXACT_RATE_GENERATORS,
]


def _assert_well_formed(events: list[GraphEvent], gen: FraudDatasetGenerator) -> None:
    assert len(events) > 0
    # Time-sorted
    for a, b in zip(events, events[1:]):
        assert a.timestamp <= b.timestamp
    # Feature shape + dtype
    for e in events[:25]:
        assert e.edge_features.shape == (EDGE_FEAT_DIM,)
        assert e.edge_features.dtype == np.float32
    # Every event tagged with source dataset
    assert all(e.source_dataset == gen.name for e in events)
    # Labels are valid
    assert all(e.label in (-1, 0, 1) for e in events)


@pytest.mark.parametrize("cls", ALL_GENERATORS)
def test_generator_produces_events(cls):
    gen = cls(num_transactions=200)
    events = gen.load_and_transform()
    _assert_well_formed(events, gen)
    assert gen.num_nodes > 0


@pytest.mark.parametrize("cls", EXACT_RATE_GENERATORS)
def test_exact_fraud_rate(cls):
    # With deterministic-label generators, n_fraud = round(N * rate) exactly.
    gen = cls(num_transactions=1_000, fraud_rate=0.05)
    events = gen.load_and_transform()
    n_fraud = sum(1 for e in events if e.label == 1)
    assert n_fraud == 50


def test_reproducibility_with_seed():
    a = SyntheticCreditCardGenerator(num_transactions=500, seed=123)
    b = SyntheticCreditCardGenerator(num_transactions=500, seed=123)
    ea = a.load_and_transform()
    eb = b.load_and_transform()
    assert [e.src_id for e in ea] == [e.src_id for e in eb]
    assert [e.label for e in ea] == [e.label for e in eb]
    np.testing.assert_array_equal(ea[0].edge_features, eb[0].edge_features)


def test_node_id_offset_applied():
    gen = SyntheticBankSimGenerator(num_transactions=100, node_id_offset=10_000)
    events = gen.load_and_transform()
    assert all(e.src_id >= 10_000 and e.dst_id >= 10_000 for e in events)


def test_aml_produces_mule_patterns():
    gen = SyntheticAMLGenerator(num_legit_txns=50, num_mule_networks=2)
    events = gen.load_and_transform()
    fraud_events = [e for e in events if e.label == 1]
    assert len(fraud_events) > 0
    patterns = {e.pattern_type for e in fraud_events}
    assert "mule_network" in patterns
    assert "fan_out" in patterns


def test_threat_intel_uses_ioc_src_type():
    gen = SyntheticThreatIntelGenerator(num_indicators=5, num_accounts=20)
    events = gen.load_and_transform()
    fraud = [e for e in events if e.label == 1]
    assert fraud
    assert all(e.src_type == "ioc" and e.edge_type == "ioc_link" for e in fraud)
