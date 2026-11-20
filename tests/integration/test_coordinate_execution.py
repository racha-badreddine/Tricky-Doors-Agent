from types import SimpleNamespace

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.observation import Observation
from tricky_doors.contracts.skill import Proposal, Termination
from tricky_doors.core.config import load_config


def test_agent_discards_remaining_proposal_when_frame_size_changes(cfg_path):
    class RotatingDevice:
        def __init__(self):
            self.inputs = []

        def screenshot(self):
            return SimpleNamespace(size=(720, 1600) if self.inputs else (1600, 720))

        def tap(self, x, y):
            self.inputs.append((x, y))

        def is_done(self):
            return len(self.inputs) == 2

    class Perceiver:
        def observe(self, frame, step):
            return Observation(step=step, scene_id="room")

    class Skill:
        name = "test_skill"

        def propose(self, world, goal):
            points = [(4, 5), (8, 9)] if world.step == 0 else [(6, 7)]
            return Proposal(actions=[Action(kind=ActionKind.TAP, xy=xy) for xy in points])

        def check_termination(self, world, feedback):
            return Termination.CONTINUE

    cfg = load_config(cfg_path("default"))
    parts = build(cfg)
    device = RotatingDevice()
    parts.device = device
    parts.perceiver = Perceiver()
    parts.router = SimpleNamespace(
        select=lambda *args: SimpleNamespace(skill=Skill(), reason="test", eligible=["test_skill"]),
    )
    result = Agent(cfg, parts).run()
    assert result.solved
    assert device.inputs == [(4, 5), (6, 7)]
