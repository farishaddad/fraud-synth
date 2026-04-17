"""Bundled fraud dataset generators."""

from .aml import SyntheticAMLGenerator, SyntheticThreatIntelGenerator
from .banksim import SyntheticBankSimGenerator
from .base import FraudDatasetGenerator, FraudPatternType
from .contextual import (
    CustomerBehaviorGenerator,
    MerchantCategoryGenerator,
    register_contextual_generators,
)
from .creditcard import SyntheticCreditCardGenerator
from .elliptic import SyntheticEllipticGenerator
from .ieee_cis import SyntheticIEEECISGenerator
from .paysim import SyntheticPaySimGenerator
from .sparkov import SyntheticSparkovGenerator

# Registry: short-name → generator class. Used by the CLI and by
# ``DatasetRegistry.from_names`` for config-driven wiring.
GENERATORS: dict[str, type[FraudDatasetGenerator]] = {
    "aml": SyntheticAMLGenerator,
    "threat_intel": SyntheticThreatIntelGenerator,
    "banksim": SyntheticBankSimGenerator,
    "creditcard": SyntheticCreditCardGenerator,
    "elliptic": SyntheticEllipticGenerator,
    "ieee_cis": SyntheticIEEECISGenerator,
    "paysim": SyntheticPaySimGenerator,
    "sparkov": SyntheticSparkovGenerator,
    "customer_behavior": CustomerBehaviorGenerator,
    "merchant_category": MerchantCategoryGenerator,
}

__all__ = [
    "FraudDatasetGenerator",
    "FraudPatternType",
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
]
