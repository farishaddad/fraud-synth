# fraud-synth

Standalone synthetic fraud-graph data generator extracted from the SAIL project.

`fraud-synth` produces **temporal directed-edge events** that emulate eight
well-known fraud datasets (BankSim, ULB credit card, Elliptic Bitcoin, IEEE-CIS,
PaySim, Sparkov, AML, Threat Intel) plus two "normal-behaviour" contextual
streams. Every event is a `GraphEvent` with a 20-dim edge feature vector, a
fraud label, and a fraud pattern tag — suitable for training temporal graph
neural networks, benchmarking classical classifiers, or stress-testing
fraud-detection pipelines without real PII.

## Install

```bash
pip install fraud-synth              # core (numpy only)
pip install fraud-synth[parquet]     # + Parquet output
pip install fraud-synth[pandas]      # + pandas DataFrame conversion
pip install fraud-synth[all]         # everything
```

Or editable install from source:

```bash
git clone <this-repo>
cd fraud-synth
pip install -e ".[dev]"
```

Requires Python 3.10+.

## Quick start — Python API

```python
from fraud_synth import generate, GraphEvent

# One-liner: generate events from a named dataset.
events: list[GraphEvent] = generate("banksim", num_transactions=1000, fraud_rate=0.05)
print(events[0])                                   # a GraphEvent
print(sum(e.label for e in events), "fraud rows")  # ≈ 50
```

Every generator exposes the same constructor shape
(`num_transactions=..., fraud_rate=..., seed=...`):

```python
from fraud_synth import SyntheticAMLGenerator

gen = SyntheticAMLGenerator(num_legit_txns=500, num_mule_networks=3, seed=42)
gen.load_and_transform()
for e in gen.events[:5]:
    print(e.src_id, "→", e.dst_id, "label=", e.label)
```

### Combining datasets into one stream

```python
from fraud_synth import (
    DatasetRegistry,
    SyntheticAMLGenerator,
    SyntheticBankSimGenerator,
    register_contextual_generators,
)

reg = DatasetRegistry()
reg.register(SyntheticAMLGenerator(num_legit_txns=2000))
reg.register(SyntheticBankSimGenerator(num_transactions=5000))
register_contextual_generators(reg, num_customers=500)
reg.load_all()

events = reg.to_events()                # time-sorted, globally unique node IDs
arrays = reg.to_arrays()                # {src, dst, t, msg, y} as numpy arrays
```

`to_arrays()` returns a dict whose layout matches PyG `TemporalData` so you can
feed it straight into a TGN model:

```python
import torch
from torch_geometric.data import TemporalData

a = reg.to_arrays()
data = TemporalData(
    src=torch.from_numpy(a["src"]).long(),
    dst=torch.from_numpy(a["dst"]).long(),
    t=torch.from_numpy(a["t"]).float(),
    msg=torch.from_numpy(a["msg"]).float(),
    y=torch.from_numpy(a["y"]).long(),
)
```

### Writing to disk

```python
from fraud_synth import generate, write

events = generate("paysim", num_transactions=50_000)

write(events, "out.ndjson")       # newline-delimited JSON
write(events, "out.csv")          # flattened CSV (feature vector expanded to f0..f19)
write(events, "out.parquet")      # columnar parquet (needs pyarrow)
```

Format is inferred from the extension; pass `fmt="..."` to override.

## Quick start — CLI

```bash
fraud-synth list
fraud-synth generate --dataset banksim --rows 10000 --fraud-rate 0.05 -o out.ndjson
fraud-synth generate --dataset creditcard --rows 50000 -o cc.parquet
fraud-synth combine --datasets banksim paysim aml --rows 5000 -o mixed.csv
```

## Available datasets

| Short name          | Generator class                  | Pattern                 |
|---------------------|----------------------------------|-------------------------|
| `aml`               | `SyntheticAMLGenerator`          | Mule networks, fan-out  |
| `threat_intel`      | `SyntheticThreatIntelGenerator`  | IoC-linked account fraud|
| `banksim`           | `SyntheticBankSimGenerator`      | Card cloning            |
| `creditcard`        | `SyntheticCreditCardGenerator`   | Temporal anomaly (ULB)  |
| `elliptic`          | `SyntheticEllipticGenerator`     | Bitcoin money laundering|
| `ieee_cis`          | `SyntheticIEEECISGenerator`      | Card-not-present fraud  |
| `paysim`            | `SyntheticPaySimGenerator`       | Mobile-money mule       |
| `sparkov`           | `SyntheticSparkovGenerator`      | Geo-temporal fraud      |
| `customer_behavior` | `CustomerBehaviorGenerator`      | Normal background signal|
| `merchant_category` | `MerchantCategoryGenerator`      | Normal background signal|

## `GraphEvent` schema

```python
@dataclass
class GraphEvent:
    src_id: int              # globally-unique integer node ID
    dst_id: int
    timestamp: float         # unix epoch seconds
    edge_features: np.ndarray # shape (20,) float32
    label: int               # 0=legit, 1=fraud, -1=unknown
    src_type: str            # "account", "card", "merchant", "ioc", ...
    dst_type: str
    edge_type: str           # "transfer", "card_payment", "btc_transfer", ...
    pattern_type: str        # FraudPatternType value (e.g. "mule_network")
    source_dataset: str      # generator name
    confidence: float        # label confidence in [0, 1]
```

Edge feature layout (shared by all generators):

```
[0]     log-normalised amount
[1]     time-of-day fraction
[2]     cross_border / anomaly flag
[3]     channel / category encoding
[4]     velocity or fraud indicator
[5]     time_since_last
[6]     day-of-week fraction
[7]     weekend flag
[8-19]  reserved (generator-specific or zero)
```

Use `FeatureEncoder().encode(raw_dict)` to encode your own raw transactions
into the same layout.

## Extending

Subclass `FraudDatasetGenerator` and implement `load_and_transform()` — populate
`self._events` with `GraphEvent` instances and set `self._num_nodes` to the
number of distinct local node IDs you used. Drop your class into a
`DatasetRegistry` alongside the bundled ones and the registry will assign
non-overlapping global node ID ranges automatically.

## Relationship to SAIL

This package was extracted from the SAIL V3 fraud-detection project, where
these generators drive model training and online fraud scoring. `fraud-synth`
ships the **synthetic** generators only — no CSV loaders for real datasets, no risk
scoring, no FastAPI service, no torch dependency. The `GraphEvent` schema and
the feature layout are identical, so models trained on SAIL data can score
`fraud-synth` output and vice versa.

## License

MIT — see [LICENSE](LICENSE).
