"""--max-steps: a long phone run without changing the configs (the simulator tests use their step limit)."""

from __future__ import annotations

from pathlib import Path

from tricky_doors.app import main as cli

CFG = str(Path(__file__).resolve().parents[2] / "configs" / "live_phone_b2.yaml")


def test_max_steps_overrides_the_config_for_one_run(monkeypatch):
    seen = {}

    class Stop(Exception):
        pass

    def fake_build(cfg):
        seen["max_steps"] = cfg.run.max_steps
        raise Stop

    monkeypatch.setattr(cli, "build", fake_build)
    for argv, want in ((["--config", CFG, "--max-steps", "5000"], 5000),
                       (["--config", CFG], 250)):
        try:
            cli.main(argv)
        except Stop:
            pass
        assert seen["max_steps"] == want
