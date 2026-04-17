"""fraud-synth — standalone synthetic fraud-graph data generator.

Quick start::

    from fraud_synth import generate, SyntheticAMLGenerator

    # High-level helper: pick a dataset by name, get events back.
    events = generate("banksim", num_transactions=1000, fraud_rate=0.05)

    # Or drive a generator directly.
    gen = SyntheticAMLGenerator(num_legit_txns=500, num_mule_networks=3)
    gen.load_and_transform()
    events = gen.events

    # Or merge multiple generators into one time-sorted stream.
    from fraud_synth import DatasetRegistry
    reg = DatasetRegistry()
    reg.register(SyntheticAMLGenerator())
    reg.register(SyntheticBankSimGenerator())
    reg.load_all()
    events = reg.to_events()
"""

from __future__ import annotations

from typing import List

from .encoder import FeatureEncoder
from .event import EDGE_FEAT_DIM, GraphEvent
from .generators import (
    GENERATORS,
    CustomerBehaviorGenerator,
    FraudDatasetGenerator,
    FraudPatternType,
    MerchantCategoryGenerator,
    SyntheticAMLGenerator,
    SyntheticBankSimGenerator,
    SyntheticCreditCardGenerator,
    SyntheticEllipticGenerator,
    SyntheticIEEECISGenerator,
    SyntheticPaySimGenerator,
    SyntheticSparkovGenerator,
    SyntheticThreatIntelGenerator,
    register_contextual_generators,
)
from .registry import DatasetRegistry
from .writers import write, write_csv, write_ndjson, write_parquet

__version__ = "0.1.0"


def generate(dataset: str, **kwargs) -> List[GraphEvent]:
    """Generate events from a named dataset.

    ``dataset`` is one of the short names in ``GENERATORS`` (e.g. ``"aml"``,
    ``"banksim"``, ``"creditcard"``, ``"elliptic"``, ``"ieee_cis"``,
    ``"paysim"``, ``"sparkov"``, ``"threat_intel"``). Any extra keyword
    arguments are forwarded to the generator constructor.
    """
    if dataset not in GENERATORS:
        raise ValueError(
            f"Unknown dataset: {dataset!r}. Available: {sorted(GENERATORS)}"
        )
    gen = GENERATORS[dataset](**kwargs)
    gen.load_and_transform()
    return gen.events


def list_datasets() -> List[str]:
    """Return the list of available dataset short names."""
    return sorted(GENERATORS)


__all__ = [
    "__version__",
    # Core types
    "GraphEvent",
    "EDGE_FEAT_DIM",
    "FeatureEncoder",
    "DatasetRegistry",
    # Base
    "FraudDatasetGenerator",
    "FraudPatternType",
    # Generators
    "SyntheticAMLGenerator",
    "SyntheticThreatIntelGenerator",
    "SyntheticBankSimGenerator",
    "SyntheticCreditCardGenerator",
    "SyntheticEllipticGenerator",
    "SyntheticIEEECISGenerator",
    "SyntheticPaySimGenerator",
    "SyntheticSparkovGenerator",
    "CustomerBehaviorGenerator",
    "MerchantCategoryGenerator",
    "register_contextual_generators",
    "GENERATORS",
    # Helpers
    "generate",
    "list_datasets",
    # Writers
    "write",
    "write_ndjson",
    "write_csv",
    "write_parquet",
]
