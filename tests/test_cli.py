"""Unit tests for the bluedwarf command-line interface."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from bluedwarf.cli import main


def test_cli_targets_and_limits(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["targets"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "[blue-dwarf]" in out
    assert "[kardashev-iii]" in out

    rc2 = main(["limits", "--target", "blue-dwarf", "--detections", "0", "--max-dist-pc", "300"])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "Space-density limit" in out2
    assert "local M-dwarf density" in out2


def test_cli_cache_listing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pl.DataFrame({"source_id": [1, 2, 3]}).write_parquet(tmp_path / "sample.parquet")
    rc = main(["cache", "--cache-dir", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "sample.parquet" in out
    assert "3 rows" in out


def test_cli_shells_and_run_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from bluedwarf import cli
    from bluedwarf.analysis import compute_space_density_upper_limit
    from bluedwarf.pipelines import DwarfCensusResult

    shells = cli._shells_for_max_dist(250.0, (100.0, 200.0, 300.0))
    assert len(shells) == 3
    assert shells[0] == (10.0, None)
    assert shells[-1][0] == 4.0

    dummy_df = pl.DataFrame({"source_id": [42], "blue_dwarf_score": [0.95]})
    dummy_res = DwarfCensusResult(
        target_class="blue-dwarf",
        raw_count=1,
        candidates=dummy_df,
        clean_count=1,
        upper_limit=compute_space_density_upper_limit(
            "blue-dwarf", n_detections=1, distance_max_pc=100.0
        ),
        shell_counts={"0_100pc": 1},
    )
    monkeypatch.setattr(cli, "run_blue_dwarf_census", lambda *a, **kw: dummy_res)

    out_csv = tmp_path / "bd.csv"
    rc = main(["run", "blue-dwarf", "--max-dist-pc", "100", "--out", str(out_csv)])
    assert rc == 0
    assert out_csv.exists()
    assert pl.read_csv(out_csv)["source_id"].to_list() == [42]

    out_pq = tmp_path / "bd.parquet"
    rc2 = main(["run", "blue-dwarf", "--max-dist-pc", "100", "--out", str(out_pq)])
    assert rc2 == 0
    assert pl.read_parquet(out_pq)["source_id"].to_list() == [42]

