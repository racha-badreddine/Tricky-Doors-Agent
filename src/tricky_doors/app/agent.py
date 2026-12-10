from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from tricky_doors.app.build import Components
from tricky_doors.app.supervisor import Decision, StepSupervisor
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
    def __init__(
        self, cfg: AppConfig, parts: Components, log_path: Path | None = None, recorder: EpisodeLog | None = None,
        supervisor: StepSupervisor | None = None,
    ) -> None:
        self.cfg, self.p = cfg, parts
        self.goals = GoalManager()
        self.executor = Executor(parts.device)
        self.stuck = StuckDetector(cfg.run.stuck_after)
        self.log = recorder if recorder is not None else EpisodeLog(log_path)
        self.obs_ref: str | None = None          # recorder id of the latest observation
        self.supervisor = supervisor              # None = autonomous; otherwise a person approves each action

    def _observe(self, step: int):
        frame = stable_frame(self.p.device)
        t0 = time.monotonic()
        obs = self.p.perceiver.observe(frame, step)
        self.obs_ref = self.log.observation(frame, obs, time.monotonic() - t0)
        return obs, frame_size(frame)

    def run(self) -> EpisodeResult:
        p, world = self.p, self.p.world
        counts: dict[str, int] = {}
        event: Event | None = Event.START
        step = 0
        world.start_episode()
        obs, observed_size = self._observe(step)
        world.update(observation=obs)
        quit_requested = False
        while step < self.cfg.run.max_steps and not p.device.is_done() and not quit_requested:
            goal = self.goals.current(world)
            sel = p.router.select(world, goal, event)
            proposal = sel.skill.propose(world, goal)
            proposal_size = observed_size
            counts[sel.skill.name] = counts.get(sel.skill.name, 0) + 1
            event, term = None, Termination.CONTINUE
            for action in proposal.actions:
                step += 1
                obs_before = self.obs_ref
                if self.supervisor is not None:
                    decision = self.supervisor.review(
                        step, sel.skill.name, sel.reason, getattr(proposal, "rationale", ""), action, obs,
                    )
                    if decision != Decision.RUN:
                        step -= 1                     # nothing was sent to the device
                        self.log.write(step=step + 1, skill=sel.skill.name, action=action.describe(),
                                       supervisor=decision.value, obs_before=obs_before)
                        if decision == Decision.QUIT:
                            quit_requested = True
                        elif decision == Decision.WAIT:
                            obs, observed_size = self._observe(step)
                            world.update(observation=obs)
                            event = Event.NEW_INFO
                        else:                         # SKIP: this skill gives up, the router re-plans
                            event = Event.SKILL_FAILED
                        break
                try:
                    self.executor.run(action, obs, observed_size=proposal_size)
                except FrameGeometryError as e:
                    self.log.write(step=step, skill=sel.skill.name, action=action.describe(), error=str(e),
                                   obs_before=self.obs_ref)
                    obs, observed_size = self._observe(step)
                    world.update(observation=obs)
                    event = Event.NEW_INFO
                    break
                except (ExecutionError, NotImplementedError) as e:
                    self.log.write(step=step, skill=sel.skill.name, action=action.describe(), error=str(e),
                                   obs_before=self.obs_ref)
                    event = Event.SKILL_FAILED
                    break
                after, observed_size = self._observe(step)
                fb = build_feedback(step, action, obs, after)
                world.update(observation=after, feedback=fb)
                term = sel.skill.check_termination(world, fb)
                self.log.write(
                    step=step, skill=sel.skill.name, goal=goal.kind.value, action=action.describe(),
                    scene=after.scene_id, changed=fb.changed, why=sel.reason, eligible=sel.eligible,
                    rerouted=getattr(sel, "rerouted", None), rationale=getattr(proposal, "rationale", ""),
                    termination=term.value,
                    action_detail=action.model_dump(mode="json"),
                    feedback=fb.model_dump(mode="json", exclude={"action"}),
                    obs_before=obs_before, obs_after=self.obs_ref,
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
            if not quit_requested and self.stuck.update(world):
                event = Event.STUCK
        if self.cfg.memory.save_on_end and self.cfg.memory.path:
            world.save(self.cfg.memory.path)
        taps = getattr(p.device, "taps", step)
        result = EpisodeResult(
            solved=p.device.is_done(), steps=step, taps=taps, scenes_seen=len(world.state.scenes),
            llm_calls=getattr(p.llm, "calls", 0), skill_counts=counts,
            llm_model=str(getattr(p.llm, "model", "")), llm_abstentions=getattr(p.llm, "abstentions", 0),
        )
        reason = (
            "solved" if result.solved else "quit" if quit_requested
            else "max_steps" if step >= self.cfg.run.max_steps else "stopped"
        )
        self.log.finish(result, world, reason)
        return result
