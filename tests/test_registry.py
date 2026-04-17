import numpy as np

from fraud_synth import (
    EDGE_FEAT_DIM,
    DatasetRegistry,
    SyntheticAMLGenerator,
    SyntheticBankSimGenerator,
    register_contextual_generators,
)


def test_register_and_load():
    reg = DatasetRegistry()
    reg.register(SyntheticBankSimGenerator(num_transactions=100))
    reg.register(SyntheticAMLGenerator(num_legit_txns=50, num_mule_networks=1))
    reg.load_all()

    assert len(reg.generators) == 2
    assert reg.generators[0].node_id_offset == 0
    # Second generator's offset must be >= first's num_nodes
    assert reg.generators[1].node_id_offset >= reg.generators[0].num_nodes


def test_node_id_ranges_do_not_overlap():
    reg = DatasetRegistry()
    reg.register(SyntheticBankSimGenerator(num_transactions=100))
    reg.register(SyntheticAMLGenerator(num_legit_txns=50, num_mule_networks=1))
    reg.load_all()

    g1_ids = {e.src_id for e in reg.generators[0].events} | {e.dst_id for e in reg.generators[0].events}
    g2_ids = {e.src_id for e in reg.generators[1].events} | {e.dst_id for e in reg.generators[1].events}
    assert g1_ids.isdisjoint(g2_ids), "node ID ranges overlap between generators"


def test_to_events_time_sorted():
    reg = DatasetRegistry()
    reg.register(SyntheticBankSimGenerator(num_transactions=100))
    reg.register(SyntheticAMLGenerator(num_legit_txns=50, num_mule_networks=1))

    events = reg.to_events()
    for a, b in zip(events, events[1:]):
        assert a.timestamp <= b.timestamp


def test_to_arrays_shapes():
    reg = DatasetRegistry()
    reg.register(SyntheticBankSimGenerator(num_transactions=100))
    arr = reg.to_arrays()

    assert arr["src"].shape == arr["dst"].shape == arr["t"].shape == arr["y"].shape
    assert arr["msg"].shape == (arr["src"].shape[0], EDGE_FEAT_DIM)
    assert arr["src"].dtype == np.int64
    assert arr["msg"].dtype == np.float32


def test_to_arrays_empty():
    reg = DatasetRegistry()
    arr = reg.to_arrays()
    assert arr["src"].shape == (0,)
    assert arr["msg"].shape == (0, EDGE_FEAT_DIM)


def test_contextual_generators_attach():
    reg = DatasetRegistry()
    register_contextual_generators(reg, num_customers=50)
    reg.load_all()
    events = reg.to_events()
    assert events
    assert all(e.label == 0 for e in events)
