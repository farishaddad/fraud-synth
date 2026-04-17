"""Command-line entry point: `fraud-synth generate|list|combine ...`."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

from . import __version__
from .generators import GENERATORS
from .registry import DatasetRegistry
from .writers import write


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fraud-synth",
        description="Standalone synthetic fraud-graph data generator.",
    )
    parser.add_argument("--version", action="version", version=f"fraud-synth {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # list
    sub.add_parser("list", help="List available dataset names.")

    # generate
    gen = sub.add_parser("generate", help="Generate one dataset and write it out.")
    gen.add_argument("--dataset", required=True, choices=sorted(GENERATORS),
                     help="Which bundled generator to invoke.")
    gen.add_argument("--rows", type=int, default=1000,
                     help="Approximate number of events to generate (default: 1000).")
    gen.add_argument("--fraud-rate", type=float, default=None,
                     help="Override the generator's default fraud rate.")
    gen.add_argument("--seed", type=int, default=None,
                     help="Override the generator's default seed.")
    gen.add_argument("--output", "-o", required=True,
                     help="Output file path. Format inferred from extension if --format omitted.")
    gen.add_argument("--format", choices=["ndjson", "jsonl", "csv", "parquet"], default=None,
                     help="Output format (default: inferred from file extension).")

    # combine
    comb = sub.add_parser("combine", help="Generate multiple datasets, merge, and write one time-sorted stream.")
    comb.add_argument("--datasets", required=True, nargs="+", choices=sorted(GENERATORS),
                      help="Space-separated list of datasets to combine.")
    comb.add_argument("--rows", type=int, default=1000,
                      help="Rows per generator (default: 1000).")
    comb.add_argument("--fraud-rate", type=float, default=None,
                      help="Override fraud rate for all generators.")
    comb.add_argument("--seed", type=int, default=None,
                      help="Override seed for all generators.")
    comb.add_argument("--output", "-o", required=True,
                      help="Output file path.")
    comb.add_argument("--format", choices=["ndjson", "jsonl", "csv", "parquet"], default=None)

    return parser


def _build_generator(dataset: str, rows: int, fraud_rate: float | None, seed: int | None):
    cls = GENERATORS[dataset]
    kwargs: dict = {"num_transactions": rows}
    # AML generator uses num_legit_txns + separate mule param; num_transactions
    # is mapped internally — pass-through is fine.
    if fraud_rate is not None:
        kwargs["fraud_rate"] = fraud_rate
    if seed is not None:
        kwargs["seed"] = seed
    return cls(**kwargs)


def _cmd_list(_args) -> int:
    print("Available datasets:")
    for name in sorted(GENERATORS):
        cls = GENERATORS[name]
        desc = cls.description or "(no description)"
        print(f"  {name:20s}  {desc}")
    return 0


def _cmd_generate(args) -> int:
    gen = _build_generator(args.dataset, args.rows, args.fraud_rate, args.seed)
    events = gen.load_and_transform()
    count = write(events, Path(args.output), fmt=args.format)
    print(f"Wrote {count} events to {args.output}")
    return 0


def _cmd_combine(args) -> int:
    reg = DatasetRegistry()
    for name in args.datasets:
        reg.register(_build_generator(name, args.rows, args.fraud_rate, args.seed))
    reg.load_all()
    events = reg.to_events()
    count = write(events, Path(args.output), fmt=args.format)
    print(f"Combined {len(args.datasets)} generators; wrote {count} events to {args.output}")
    return 0


_COMMANDS = {
    "list": _cmd_list,
    "generate": _cmd_generate,
    "combine": _cmd_combine,
}


def main(argv: List[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return _COMMANDS[args.command](args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
