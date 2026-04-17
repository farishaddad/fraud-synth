"""DatasetRegistry — orchestrates multiple fraud dataset generators."""
from __future__ import annotations

from typing import Iterable, List

import numpy as np

from .event import EDGE_FEAT_DIM, GraphEvent
from .generators.base import FraudDatasetGenerator


class DatasetRegistry:
    """Central registry for combining multiple fraud dataset generators.

    Node IDs are assigned non-overlapping ranges per generator so that merged
    events form a single globally-ID'd temporal graph.
    """

    def __init__(self) -> None:
        self._generators: List[FraudDatasetGenerator] = []
        self._loaded = False

    @property
    def generators(self) -> List[FraudDatasetGenerator]:
        return self._generators

    def register(self, gen: FraudDatasetGenerator) -> None:
        self._generators.append(gen)
        self._loaded = False

    def extend(self, gens: Iterable[FraudDatasetGenerator]) -> None:
        for g in gens:
            self.register(g)

    def load_all(self) -> None:
        offset = 0
        for gen in self._generators:
            gen.node_id_offset = offset
            gen.load_and_transform()
            offset += max(gen.num_nodes, 1)
        self._loaded = True

    def to_events(self) -> List[GraphEvent]:
        """Return all registered generators' events, time-sorted."""
        if not self._loaded:
            self.load_all()
        events: List[GraphEvent] = []
        for gen in self._generators:
            events.extend(gen._events)
        events.sort(key=lambda e: e.timestamp)
        return events

    def to_arrays(self) -> dict:
        """Return a dict of numpy arrays suitable for torch / pandas conversion.

        Keys: src, dst, t, msg, y (same layout as PyG TemporalData).
        Consumers that need a torch TemporalData can do::

            import torch
            from torch_geometric.data import TemporalData
            a = registry.to_arrays()
            TemporalData(
                src=torch.from_numpy(a["src"]).long(),
                dst=torch.from_numpy(a["dst"]).long(),
                t=torch.from_numpy(a["t"]).float(),
                msg=torch.from_numpy(a["msg"]).float(),
                y=torch.from_numpy(a["y"]).long(),
            )
        """
        events = self.to_events()
        if not events:
            return {
                "src": np.zeros(0, dtype=np.int64),
                "dst": np.zeros(0, dtype=np.int64),
                "t": np.zeros(0, dtype=np.float32),
                "msg": np.zeros((0, EDGE_FEAT_DIM), dtype=np.float32),
                "y": np.zeros(0, dtype=np.int64),
            }

        return {
            "src": np.array([e.src_id for e in events], dtype=np.int64),
            "dst": np.array([e.dst_id for e in events], dtype=np.int64),
            "t": np.array([e.timestamp for e in events], dtype=np.float32),
            "msg": np.stack([e.edge_features for e in events]).astype(np.float32),
            "y": np.array([e.label for e in events], dtype=np.int64),
        }
