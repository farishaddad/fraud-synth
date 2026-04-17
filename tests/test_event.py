import json

import numpy as np

from fraud_synth import EDGE_FEAT_DIM, GraphEvent


def _make_event(**overrides) -> GraphEvent:
    kwargs = dict(
        src_id=1,
        dst_id=2,
        timestamp=1_609_459_200.0,
        edge_features=np.arange(EDGE_FEAT_DIM, dtype=np.float32),
        label=1,
        src_type="account",
        dst_type="merchant",
        edge_type="purchase",
        pattern_type="card_cloning",
        source_dataset="synthetic_banksim",
    )
    kwargs.update(overrides)
    return GraphEvent(**kwargs)


def test_to_dict_roundtrip():
    e = _make_event()
    d = e.to_dict()
    assert d["src_id"] == 1
    assert d["dst_id"] == 2
    assert len(d["edge_features"]) == EDGE_FEAT_DIM
    assert isinstance(d["edge_features"], list)

    e2 = GraphEvent.from_dict(d)
    assert e2.src_id == e.src_id
    assert e2.label == e.label
    assert e2.edge_features.dtype == np.float32
    np.testing.assert_array_equal(e.edge_features, e2.edge_features)


def test_to_json_roundtrip():
    e = _make_event(confidence=0.75)
    s = e.to_json()
    assert isinstance(s, str)
    payload = json.loads(s)
    assert payload["confidence"] == 0.75

    e2 = GraphEvent.from_json(s)
    np.testing.assert_array_equal(e.edge_features, e2.edge_features)
    assert e2.pattern_type == "card_cloning"


def test_defaults():
    e = GraphEvent(
        src_id=0,
        dst_id=1,
        timestamp=0.0,
        edge_features=np.zeros(EDGE_FEAT_DIM, dtype=np.float32),
    )
    assert e.label == 0
    assert e.src_type == "account"
    assert e.confidence == 1.0
    assert e.pattern_type == ""
