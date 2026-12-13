# Architecture

One step of the agent:

```
Device.screenshot() ──► Perceiver ──► Observation ─┐
                                                   ▼
                                           WorldModel.update()   (single writer)
                                                   │ queries
        GoalManager ◄──────────────────────────────┤
             │ Goal                                │
             ▼                                     │
          Router ── eligible? (can_run) ──► Skill.propose(world, goal) ──► Proposal(actions)
             ▲                                                                 │
   Event (new info, skill failed,                                     [step mode: a person approves]
   puzzle done, stuck)                                                         ▼
                                                        Executor ──► Device ──► Verifier ──► Feedback ──► WorldModel.update()
```

| Part | Module | Owner |
|---|---|---|
| Perceiver: screenshot to `Observation` (`sim`, `qwen_dino`) | `perception/` | 1 |
| World model: rooms, objects, attempts, facts, clues | `memory/` | 2 |
| `explore` skill, scene navigation, simulator | `exploration/`, `sim/` | 3 |
| Goal manager, router, `investigate` and `enter_code` skills, LLM clients, run logging, evaluation | `strategy/`, `eval/` | 4 |
| Executor, verifier, Android device, `plan_dependency` and `solve_puzzle` skills, solvers | `execution/` | 5 |
| The loop that ties it together | `app/agent.py` | shared |

## How decisions are made

* **Skills** read memory and return actions; they never write memory. `can_run` says whether a skill applies now,
  `check_termination` reports how its actions went (done, failed, continue).
* **Router** chooses among the *eligible* skills only, and only when something happens (an `Event`); in between the current
  skill continues. `rule` = fixed priority list (B1). `llm` = a language model chooses (B2), with prompt, reasoning,
  majority-vote and "only when uncertain" variants (`router.options`). `fixed` = always one skill. When stuck it always
  switches to a different skill.
* **B0** is the `llm_direct` skill alone: the model picks what to tap with no other skills.
* **Memory** keeps facts with status, source and confidence (`memory/rules.py` decides which source wins), every attempt with
  its context (so a failed attempt is retried only when something changed), the scene graph and clues.

## Robustness on a real phone (`app/agent.py`)

* A failed screenshot or perception is retried (`run.perception_retries`, `run.perception_retry_wait_s`); after that the run
  ends cleanly with a reason instead of crashing. A screen with nothing to tap (loading, black, win screen) is handled the
  same way.
* `--step` (supervised mode) shows every action and waits: run, skip, new screenshot, run all, level solved, quit.
* `--judge` asks at the end whether the level was solved, because a phone cannot tell. `result.json` records `solved_by`.
* Every run is recorded in `runs/<config>-<time>/`: config, one line per step (skill, reason, action, feedback, LLM
  justification), every screenshot and observation, the result and the final memory.

## Configuration

`core/config.py` is the only thing that selects implementations; registries (`core/registries.py`) resolve names to
classes. A YAML file in `configs/` fully describes an experiment, and can `extends:` another one. CI checks that every config
builds.

## Layers and imports

`contracts` and `core` import nothing from other packages. `memory` imports `contracts` only. Skills import `memory` and
`contracts`. Only `app/` imports everything.
