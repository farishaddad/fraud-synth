"""Writers — serialise GraphEvents to NDJSON / CSV / Parquet."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable, List

from .event import EDGE_FEAT_DIM, GraphEvent


def write_ndjson(events: Iterable[GraphEvent], path: str | Path) -> int:
    """Write events as newline-delimited JSON. Returns row count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for e in events:
            f.write(e.to_json())
            f.write("\n")
            count += 1
    return count


def write_csv(events: Iterable[GraphEvent], path: str | Path) -> int:
    """Write events as CSV. Edge feature vector is expanded to f0..fN columns."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    feat_cols = [f"f{i}" for i in range(EDGE_FEAT_DIM)]
    fieldnames = [
        "src_id", "dst_id", "timestamp", "label",
        "src_type", "dst_type", "edge_type",
        "pattern_type", "source_dataset", "confidence",
        *feat_cols,
    ]
    count = 0
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for e in events:
            row = {
                "src_id": e.src_id,
                "dst_id": e.dst_id,
                "timestamp": e.timestamp,
                "label": e.label,
                "src_type": e.src_type,
                "dst_type": e.dst_type,
                "edge_type": e.edge_type,
                "pattern_type": e.pattern_type,
                "source_dataset": e.source_dataset,
                "confidence": e.confidence,
            }
            for i in range(EDGE_FEAT_DIM):
                row[feat_cols[i]] = float(e.edge_features[i])
            writer.writerow(row)
            count += 1
    return count


def write_parquet(events: Iterable[GraphEvent], path: str | Path) -> int:
    """Write events as Parquet (requires pyarrow). Returns row count."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "Parquet output requires pyarrow. Install with: pip install fraud-synth[parquet]"
        ) from e

    events_list: List[GraphEvent] = list(events)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    table = pa.table({
        "src_id": [e.src_id for e in events_list],
        "dst_id": [e.dst_id for e in events_list],
        "timestamp": [e.timestamp for e in events_list],
        "label": [e.label for e in events_list],
        "src_type": [e.src_type for e in events_list],
        "dst_type": [e.dst_type for e in events_list],
        "edge_type": [e.edge_type for e in events_list],
        "pattern_type": [e.pattern_type for e in events_list],
        "source_dataset": [e.source_dataset for e in events_list],
        "confidence": [e.confidence for e in events_list],
        "edge_features": [e.edge_features.tolist() for e in events_list],
    })
    pq.write_table(table, path)
    return len(events_list)


_WRITERS = {
    "ndjson": write_ndjson,
    "jsonl": write_ndjson,
    "csv": write_csv,
    "parquet": write_parquet,
}


def write(events: Iterable[GraphEvent], path: str | Path, fmt: str | None = None) -> int:
    """Dispatch to the right writer based on ``fmt`` or the file extension."""
    path = Path(path)
    if fmt is None:
        ext = path.suffix.lstrip(".").lower()
        fmt = ext or "ndjson"
    if fmt not in _WRITERS:
        raise ValueError(
            f"Unknown output format: {fmt!r}. Supported: {sorted(_WRITERS)}"
        )
    return _WRITERS[fmt](events, path)
