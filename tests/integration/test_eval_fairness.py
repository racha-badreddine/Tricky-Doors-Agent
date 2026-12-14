"""Evaluation configs carry no knowledge of the test level (World 01).

``skills.investigate.level_affinity`` adds item/target pairs guessed from World 01's labels
(``exploration.candidates.WORLD01_AFFINITY``). Development (default.yaml) keeps them; every
``eval_*`` config that enables investigate must switch them off, so reported results are fair.
"""

from pathlib import Path

import pytest

from tricky_doors.app.build import build
from tricky_doors.core.config import load_config
from tricky_doors.exploration.candidates import affinity_table

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
EVAL = sorted(CONFIGS.glob("eval_*.yaml"))


@pytest.mark.parametrize("path", EVAL, ids=[p.stem for p in EVAL])
def test_eval_configs_use_generic_pairs_only(path):
    cfg = load_config(path)
    if "investigate" not in cfg.skills:
        pytest.skip("investigate not enabled (e.g. B0)")
    assert cfg.skills["investigate"].get("level_affinity") is False
    skill = build(cfg).skills["investigate"]
    assert "magnet" not in affinity_table(skill.opts)          # a World 01-only pair
    assert "key" in affinity_table(skill.opts)                 # generic pairs stay


def test_development_config_keeps_level_pairs():
    skill = build(load_config(CONFIGS / "default.yaml")).skills["investigate"]
    assert "magnet" in affinity_table(skill.opts)
