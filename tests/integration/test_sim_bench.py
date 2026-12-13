"""Behaviour guard: with the default (B1) config the agent must solve every simulator scenario.

A change to memory, routing, exploration or execution that breaks the agent fails here even when
all unit tests still pass. Run twice: with the scenario's object kinds, and with every kind reported
as "unknown" (closer to what real perception returns). New scenarios are picked up automatically.
"""

import pytest

from tricky_doors.sim.bench import run_scenario, scenario_names

SCENARIOS = scenario_names()


@pytest.mark.parametrize("unknown_kinds", [False, True], ids=["kinds", "unknown_kinds"])
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_default_config_solves_scenario(cfg_path, scenario, unknown_kinds):
    result = run_scenario(cfg_path("default"), scenario, None, unknown_kinds)
    assert result.solved, f"{scenario} not solved: {result}"
