"""Every config in configs/ must build (``tricky-doors --check``), so a broken config fails CI.

Configs are found automatically: a new config is covered without editing this file. A config whose
optional dependencies are not installed (e.g. the heavy model extras) is skipped, not failed.
"""

from pathlib import Path

import pytest

from tricky_doors.app.main import main

CONFIGS = sorted((Path(__file__).resolve().parents[2] / "configs").glob("*.yaml"))


def test_configs_found():
    assert len(CONFIGS) >= 5


@pytest.mark.parametrize("path", CONFIGS, ids=[p.stem for p in CONFIGS])
def test_config_builds(path, capsys):
    try:
        code = main(["--config", str(path), "--check"])
    except ImportError as e:                      # optional extra not installed in this environment
        pytest.skip(f"{path.name} needs an optional dependency: {e}")
    assert code == 0
    assert "OK" in capsys.readouterr().out
