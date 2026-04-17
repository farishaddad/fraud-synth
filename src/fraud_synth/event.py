"""GraphEvent dataclass — a single directed temporal edge event."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

EDGE_FEAT_DIM = 20


@dataclass
class GraphEvent:
    """A single directed edge event in a temporal fraud graph.

    Fields:
        src_id, dst_id:     Globally unique integer node IDs.
        timestamp:          Unix epoch seconds (float).
        edge_features:      float32 vector of length EDGE_FEAT_DIM.
        label:              0=legit, 1=fraud, -1=unknown.
        src_type, dst_type: Node type hints (e.g. "account", "card", "merchant").
        edge_type:          Relationship type (e.g. "transfer", "card_payment").
        pattern_type:       Fraud pattern label (see FraudPatternType).
        source_dataset:     Name of the generator that produced this event.
        confidence:         Label confidence in [0, 1].
    """

    src_id: int
    dst_id: int
    timestamp: float
    edge_features: np.ndarray
    label: int = 0
    src_type: str = "account"
    dst_type: str = "account"
    edge_type: str = "transfer"
    pattern_type: str = ""
    source_dataset: str = ""
    confidence: float = 1.0

    def to_dict(self) -> dict:
        """Return a plain-dict representation (edge_features as list)."""
        return {
            "src_id": self.src_id,
            "dst_id": self.dst_id,
            "timestamp": self.timestamp,
            "edge_features": self.edge_features.tolist(),
            "label": self.label,
            "src_type": self.src_type,
            "dst_type": self.dst_type,
            "edge_type": self.edge_type,
            "pattern_type": self.pattern_type,
            "source_dataset": self.source_dataset,
            "confidence": self.confidence,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, d: dict) -> "GraphEvent":
        d = dict(d)
        d["edge_features"] = np.asarray(d["edge_features"], dtype=np.float32)
        return cls(**d)

    @classmethod
    def from_json(cls, json_str: str) -> "GraphEvent":
        return cls.from_dict(json.loads(json_str))
