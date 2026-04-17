import numpy as np

from fraud_synth import EDGE_FEAT_DIM, FeatureEncoder


def test_encode_shape_and_dtype():
    enc = FeatureEncoder()
    v = enc.encode({"amount": 100.0, "timestamp": 1_609_459_200.0})
    assert v.shape == (EDGE_FEAT_DIM,)
    assert v.dtype == np.float32


def test_encode_amount_log_normalised():
    enc = FeatureEncoder()
    v0 = enc.encode({"amount": 0.0})
    v1 = enc.encode({"amount": 1_000.0})
    v2 = enc.encode({"amount": 1_000_000.0})
    assert v0[0] == 0.0
    assert 0.0 < v1[0] < v2[0]


def test_encode_flags():
    enc = FeatureEncoder()
    v = enc.encode({"cross_border": True})
    assert v[2] == 1.0
    v = enc.encode({"cross_border": False})
    assert v[2] == 0.0


def test_encode_velocity_clamped():
    enc = FeatureEncoder()
    assert enc.encode({"velocity": 50.0})[4] == 0.5
    assert enc.encode({"velocity": 500.0})[4] == 1.0


def test_encode_time_of_day():
    enc = FeatureEncoder()
    # midnight
    v = enc.encode({"timestamp": 1_609_459_200.0})
    assert v[1] == 0.0
    # midday (12h later)
    v = enc.encode({"timestamp": 1_609_459_200.0 + 12 * 3600})
    assert abs(v[1] - 0.5) < 1e-6


def test_encode_all_defaults():
    enc = FeatureEncoder()
    v = enc.encode({})
    # amount=0 → feat[0]=0; timestamp=0 → feat[1]=0; flags all zero
    assert v[0] == 0.0
    assert v[1] == 0.0
    assert v[2] == 0.0
    assert v[4] == 0.0
    # reserved slots should be zero
    assert np.all(v[8:] == 0.0)
