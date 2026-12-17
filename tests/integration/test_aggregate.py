"""eval.aggregate: many recorded runs -> one table per baseline (CSV, markdown, charts)."""

import csv

import pytest

from tricky_doors.app.main import main as cli
from tricky_doors.eval.aggregate import aggregate, baseline_of, main


@pytest.fixture
def runs(tmp_path, cfg_path, monkeypatch):
    """Simulator runs of B0, B1 (twice) and B2, recorded like phone runs."""
    monkeypatch.chdir(tmp_path)
    for config, note in [("eval_b0", "B0 mock, try 1"), ("default", "B1 rules, try 1"),
                         ("default", "B1 rules, try 2"), ("eval_b2", "B2 mock, try 1")]:
        cli(["--config", cfg_path(config), "--run", "--note", note])
    return sorted((tmp_path / "runs").iterdir())


def test_baseline_comes_from_the_router():
    assert [baseline_of({"router": {"kind": k}}) for k in ("fixed", "rule", "llm")] == ["B0", "B1", "B2"]


def test_one_row_per_baseline_and_per_run(runs, tmp_path):
    result = aggregate(runs, tmp_path / "evaluation")
    groups = {g["group"]: g for g in result["groups"]}
    assert set(groups) == {"B0", "B1", "B2"} and groups["B1"]["runs"] == 2
    assert groups["B1"]["solved"] == 1.0                                   # the simulator level is solved by rules
    assert groups["B1"]["got_item"] == 1.0 and groups["B1"]["items"] >= 1
    assert groups["B1"]["first_item_step"] is not None
    out = tmp_path / "evaluation"
    with (out / "runs.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and {r["baseline"] for r in rows} == {"B0", "B1", "B2"}
    assert rows[0]["note"] and rows[0]["commit"] is not None
    md = (out / "baselines.md").read_text(encoding="utf-8")
    assert md.startswith("# Baselines") and "| B1 | 2 |" in md
    assert (out / "baselines.csv").exists()


def test_charts_are_drawn(runs, tmp_path):
    pytest.importorskip("PIL")
    result = aggregate(runs, tmp_path / "evaluation")
    names = sorted(p.name for p in result["charts"])
    assert "chart_solved.png" in names and "chart_s_per_step.png" in names


def test_group_by_note_uses_the_text_before_the_first_comma(runs, tmp_path):
    groups = {g["group"] for g in aggregate(runs, tmp_path / "e", group_by="note")["groups"]}
    assert groups == {"B0 mock", "B1 rules", "B2 mock"}


def test_command_line_skips_folders_that_are_not_runs(runs, tmp_path, capsys):
    assert main([*map(str, runs), str(tmp_path / "missing"), "--out", str(tmp_path / "e")]) == 0
    captured = capsys.readouterr()
    assert "skipped" in captured.err and "# Baselines" in captured.out
    assert main([str(tmp_path / "missing"), "--out", str(tmp_path / "e2")]) == 1
