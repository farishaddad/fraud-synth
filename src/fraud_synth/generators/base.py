"""Base class and pattern enum for fraud dataset generators."""
from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import List


class FraudPatternType(Enum):
    """Canonical fraud pattern labels used across the bundled generators."""

    MULE_NETWORK = "mule_network"
    FAN_OUT = "fan_out"
    RAPID_CYCLE = "rapid_cycle"
    CARD_CLONING = "card_cloning"
    AML = "aml"
    THREAT_INTEL = "threat_intel"
    MCC_ANOMALY = "mcc_anomaly"
    STRUCTURING = "structuring"
    STRUCTURING_SMURFING = "structuring_smurfing"
    IDENTITY_FRAUD = "identity_fraud"
    ACCOUNT_TAKEOVER = "account_takeover"
    TEMPORAL_ANOMALY = "temporal_anomaly"
    MONEY_LAUNDERING = "money_laundering"
    CARD_NOT_PRESENT = "card_not_present"
    MONEY_MULE = "money_mule"
    GEO_TEMPORAL = "geo_temporal"


class FraudDatasetGenerator(ABC):
    """Abstract base class for all bundled fraud dataset generators.

    Subclasses implement ``load_and_transform()`` which must populate
    ``self._events`` (a list of ``GraphEvent``) and set ``self._num_nodes``
    to the number of distinct *local* node IDs used (before offset).
    """

    name: str = ""
    description: str = ""
    pattern_types: List[FraudPatternType] = []

    def __init__(
        self,
        data_path: str = "",
        node_id_offset: int = 0,
        **kwargs,
    ) -> None:
        self.data_path = data_path
        self.node_id_offset = node_id_offset
        self._events: list = []
        self._num_nodes: int = 0

    @property
    def num_nodes(self) -> int:
        """Number of distinct local node IDs used by this generator."""
        return self._num_nodes

    @property
    def events(self) -> list:
        """The events produced by the last call to ``load_and_transform``."""
        return self._events

    @abstractmethod
    def load_and_transform(self) -> list:
        """Generate events, populate ``self._events``, and return them."""
        ...
