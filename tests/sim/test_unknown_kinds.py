"""Sim perceiver option ``unknown_kinds`` and the bench ``--unknown-kinds`` flag."""

from __future__ import annotations

from tricky_doors.sim.bench import main, run_scenario, scenario_names
from tricky_doors.sim.simulator import SimDevice, SimPerceiver


def test_perceiver_reports_unknown_kinds_and_keeps_labels():
    frame = SimDevice(scenario="hud_room").screenshot()
    normal = SimPerceiver().observe(frame, 0).hotspots
    hidden = SimPerceiver(unknown_kinds=True).observe(frame, 0).hotspots
    assert {h.kind for h in normal} >= {"ui", "door", "unknown"}
    assert {h.kind for h in hidden} == {"unknown"}
    assert [h.label for h in hidden] == [h.label for h in normal]
    assert "menu" in {h.label for h in hidden}
    assert [(h.id, h.bbox, h.state) for h in hidden] == [(h.id, h.bbox, h.state) for h in normal]


def test_hud_room_is_a_bench_scenario():
    assert "hud_room" in scenario_names()


def test_run_scenario_unknown_kinds_still_solves(cfg_path):
    for name in ("two_rooms", "hud_room", "zoom_reveal"):
        assert run_scenario(cfg_path(), name, unknown_kinds=True).solved


def test_bench_cli_flag(cfg_path, capsys):
    assert main(["--config", cfg_path(), "--scenario", "two_rooms", "--log-dir", "", "--unknown-kinds"]) == 0
    out = capsys.readouterr().out
    assert "| two_rooms" in out and "| yes" in out
