import json
import csv
from pathlib import Path

import pytest

from fraud_synth import EDGE_FEAT_DIM, generate, write, write_csv, write_ndjson
from fraud_synth.cli import main


def test_write_ndjson(tmp_path: Path):
    events = generate("banksim", num_transactions=50)
    path = tmp_path / "out.ndjson"
    n = write_ndjson(events, path)
    assert n == len(events)
    lines = path.read_text().splitlines()
    assert len(lines) == n
    first = json.loads(lines[0])
    assert "src_id" in first and len(first["edge_features"]) == EDGE_FEAT_DIM


def test_write_csv(tmp_path: Path):
    events = generate("paysim", num_transactions=30)
    path = tmp_path / "out.csv"
    n = write_csv(events, path)
    assert n == len(events)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == n
    assert "src_id" in rows[0]
    assert "f0" in rows[0] and f"f{EDGE_FEAT_DIM - 1}" in rows[0]


def test_write_dispatch_by_extension(tmp_path: Path):
    events = generate("creditcard", num_transactions=20)
    assert write(events, tmp_path / "a.ndjson") == len(events)
    assert write(events, tmp_path / "b.csv") == len(events)


def test_write_unknown_format(tmp_path: Path):
    events = generate("banksim", num_transactions=10)
    with pytest.raises(ValueError, match="Unknown output format"):
        write(events, tmp_path / "x.xyz", fmt="xyz")


def test_generate_unknown_dataset():
    with pytest.raises(ValueError, match="Unknown dataset"):
        generate("not_a_real_dataset")


def test_cli_list(capsys):
    rc = main(["list"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "banksim" in out and "aml" in out


def test_cli_generate(tmp_path: Path, capsys):
    out_path = tmp_path / "banksim.ndjson"
    rc = main([
        "generate",
        "--dataset", "banksim",
        "--rows", "100",
        "--fraud-rate", "0.1",
        "-o", str(out_path),
    ])
    assert rc == 0
    assert out_path.exists()
    lines = out_path.read_text().splitlines()
    assert len(lines) == 100
    msg = capsys.readouterr().out
    assert "Wrote 100 events" in msg


def test_cli_combine(tmp_path: Path):
    out_path = tmp_path / "combined.ndjson"
    rc = main([
        "combine",
        "--datasets", "banksim", "paysim",
        "--rows", "50",
        "-o", str(out_path),
    ])
    assert rc == 0
    lines = out_path.read_text().splitlines()
    # Each generator produces ~50 rows
    assert 90 <= len(lines) <= 110


def test_cli_version():
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0


parquet_available = pytest.importorskip("pyarrow", reason="pyarrow not installed")


def test_write_parquet(tmp_path: Path):
    events = generate("banksim", num_transactions=40)
    path = tmp_path / "out.parquet"
    from fraud_synth import write_parquet
    n = write_parquet(events, path)
    assert n == len(events)
    assert path.exists() and path.stat().st_size > 0
