from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tricky_doors.app.build import Components
from tricky_doors.contracts.skill import Event, Termination
from tricky_doors.core.config import AppConfig
from tricky_doors.core.frame import frame_size
from tricky_doors.execution.capture import stable_frame
from tricky_doors.execution.executor import ExecutionError, Executor, FrameGeometryError
from tricky_doors.execution.verifier import build_feedback
from tricky_doors.strategy.episode_log import EpisodeLog
from tricky_doors.strategy.goal_manager import GoalManager
from tricky_doors.strategy.recovery import StuckDetector


@dataclass
class EpisodeResult:
    solved: bool
    steps: int
    taps: int
    scenes_seen: int
    llm_calls: int
    skill_counts: dict[str, int]
    llm_abstentions: int = 0                 # LLM answers that were missing/invalid -> router used its rules
    llm_model: str = ""                     # which model produced the LLM decisions (for fair comparisons)


class Agent:
    def __init__(self, cfg: AppConfig, parts: Components, log_path: Path | None = None) -> None:
        self.cfg, self.p = cfg, parts
        self.goals = GoalManager()
        self.executor = Executor(parts.device)
        self.stuck = StuckDetector(cfg.run.stuck_after)
        self.log = EpisodeLog(log_path)

    def _observe(self, step: int):
        frame = stable_frame(self.p.device)
        return self.p.perceiver.observe(frame, step), frame_size(frame)

    def run(self) -> EpisodeResult:
        p, world = self.p, self.p.world
        counts: dict[str, int] = {}
        event: Event | None = Event.START
        step = 0
        world.start_episode()
        obs, observed_size = self._observe(step)
        world.update(observation=obs)
        while step < self.cfg.run.max_steps and not p.device.is_done():
            goal = self.goals.current(world)
            sel = p.router.select(world, goal, event)
            proposal = sel.skill.propose(world, goal)
            proposal_size = observed_size
            counts[sel.skill.name] = counts.get(sel.skill.name, 0) + 1
            event, term = None, Termination.CONTINUE
            for action in proposal.actions:
                step += 1
                try:
                    self.executor.run(action, obs, observed_size=proposal_size)
                except FrameGeometryError as e:
                    self.log.write(step=step, skill=sel.skill.name, error=str(e))
                    obs, observed_size = self._observe(step)
                    world.update(observation=obs)
                    event = Event.NEW_INFO
                    break
                except (ExecutionError, NotImplementedError) as e:
                    self.log.write(step=step, skill=sel.skill.name, error=str(e))
                    event = Event.SKILL_FAILED
                    break
                after, observed_size = self._observe(step)
                fb = build_feedback(step, action, obs, after)
                world.update(observation=after, feedback=fb)
                term = sel.skill.check_termination(world, fb)
                self.log.write(
                    step=step, skill=sel.skill.name, goal=goal.kind.value, action=action.describe(),
                    scene=after.scene_id, changed=fb.changed, why=sel.reason, eligible=sel.eligible,
                )
                if fb.scene_after != fb.scene_before or fb.gained_items:
                    event = Event.NEW_INFO
                obs = after
                if p.device.is_done():
                    break
                if observed_size != proposal_size:
                    event = Event.NEW_INFO
                    break
            if term == Termination.FAILED:
                event = event or Event.SKILL_FAILED
            elif term == Termination.DONE and event is None:
                event = Event.PUZZLE_DONE
            if self.stuck.update(world):
                event = Event.STUCK
        if self.cfg.memory.save_on_end and self.cfg.memory.path:
            world.save(self.cfg.memory.path)
        taps = getattr(p.device, "taps", step)
        return EpisodeResult(
            solved=p.device.is_done(), steps=step, taps=taps, scenes_seen=len(world.state.scenes),
            llm_calls=getattr(p.llm, "calls", 0), skill_counts=counts,
            llm_model=str(getattr(p.llm, "model", "")), llm_abstentions=getattr(p.llm, "abstentions", 0),
        )
