# Architecture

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
   Event (new info, skill failed,                                              ▼
   puzzle done, stuck)                                  Executor ──► Device ──► Verifier ──► Feedback ──► WorldModel.update()
```

* **Router** re-decides only on events (`contracts/skill.py::Event`); in between it keeps the current skill unless a new skill becomes eligible.
* **Skills** are stateless wrt. the world: they read memory and return actions. Termination is reported through `check_termination`.
* **Memory** keeps *facts* with status, source and confidence (`memory/rules.py` decides who wins), plus attempts (context-aware retries), the scene graph and clues.
* **Config** (`core/config.py`) is the only thing that selects implementations; registries (`core/registries.py`) resolve names to classes.

## Layers and imports

`contracts` and `core` import nothing from other packages. `memory` imports `contracts` only. Skills import `memory` and `contracts`.
Only `app/` imports everything.
