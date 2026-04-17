"""Quickstart: generate, combine, and write events."""
from __future__ import annotations

from fraud_synth import (
    DatasetRegistry,
    SyntheticAMLGenerator,
    SyntheticBankSimGenerator,
    generate,
    register_contextual_generators,
    write,
)


def one_dataset() -> None:
    events = generate("banksim", num_transactions=2_000, fraud_rate=0.05)
    n_fraud = sum(e.label for e in events)
    print(f"banksim: {len(events)} events, {n_fraud} fraud "
          f"({n_fraud / len(events):.2%})")


def combined_stream() -> None:
    reg = DatasetRegistry()
    reg.register(SyntheticAMLGenerator(num_legit_txns=1_000, num_mule_networks=3))
    reg.register(SyntheticBankSimGenerator(num_transactions=3_000, fraud_rate=0.04))
    register_contextual_generators(reg, num_customers=200)
    reg.load_all()

    events = reg.to_events()
    print(f"combined: {len(events)} events across "
          f"{len(reg.generators)} generators")

    write(events, "out/combined.ndjson")


if __name__ == "__main__":
    one_dataset()
    combined_stream()
