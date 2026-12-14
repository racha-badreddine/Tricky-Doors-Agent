"""Sim perceiver option ``id_noise`` and the bench ``--id-noise`` flag (issue #64)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tricky_doors.sim.bench import main, run_scenario
from tricky_doors.sim.simulator import SimDevice, SimPerceiver, _SimFrame

M3_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "m3_candidates.yaml"


def _frame(scenario: str = "two_rooms"):
    return SimDevice(scenario=scenario).screenshot()


def test_no_noise_is_unchanged():
    frame = _frame()
    assert SimPerceiver(id_noise=0.0).observe(frame, 0) == SimPerceiver().observe(frame, 0)


def test_full_noise_renames_shifts_and_keeps_identity_in_label():
    frame = _frame()
    clean = SimPerceiver().observe(frame, 0).hotspots
    noisy = SimPerceiver(id_noise=1.0, noise_seed=3).observe(frame, 0).hotspots
    assert all(h.id.startswith("hotspot_") and len(h.id) == len("hotspot_") + 8 for h in noisy)
    assert [h.label for h in noisy] == [c.label or c.id for c in clean]
    w, hgt = _SimFrame.size
    for c, n in zip(clean, noisy, strict=True):
        assert all(abs(a - b) <= 6 for a, b in zip(c.bbox, n.bbox, strict=True))
        assert 0 <= n.bbox[0] and 0 <= n.bbox[1] and n.bbox[2] < w and n.bbox[3] < hgt
        x, y = n.center
        assert c.bbox[0] <= x <= c.bbox[2] and c.bbox[1] <= y <= c.bbox[3]      # taps still hit the object
        assert (n.kind, n.state) == (c.kind, c.state)


def test_noise_is_seeded():
    frame = _frame()
    runs = [[SimPerceiver(id_noise=0.5, noise_seed=s).observe(frame, i) for i in range(5)] for s in (7, 7, 8)]
    assert runs[0] == runs[1] and runs[0] != runs[2]


def test_keypad_digits_keep_their_digit_as_label():
    dev = SimDevice(scenario="clue_code")
    dev.scene = "kitchen"
    noisy = SimPerceiver(id_noise=1.0).observe(dev.screenshot(), 0).hotspots
    assert {h.label for h in noisy} >= {str(d) for d in range(10)}


@pytest.mark.parametrize("scenario", ["far_key", "two_rooms", "hud_room"])
def test_m3_config_solves_with_id_noise(scenario):
    assert run_scenario(M3_CONFIG, scenario, id_noise=0.3).solved


def test_bench_cli_flag(cfg_path, capsys):
    assert main(["--config", cfg_path(), "--scenario", "two_rooms", "--log-dir", "", "--id-noise", "0"]) == 0
    assert "| two_rooms" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--scenario", "two_rooms", "--log-dir", "", "--id-noise", "1.5"])
