# Tricky-Doors-Agent

Hybrid hierarchical agent for the Android escape-room game **Tricky Doors** (ITU AI course project, deadline **21 Dec 2026**).

```
screenshot -> Perceiver -> Observation -> WorldModel (memory) -> Goal Manager -> Router -> Skill -> Executor -> Verifier -> Feedback -> WorldModel
```

Six skills (`explore`, `investigate`, `enter_code`, `plan_dependency`, `solve_puzzle`, `llm_direct`) sit behind one interface. The router picks among the
skills that are *eligible* right now; an LLM may rank them but can never pick an ineligible one. Everything runs offline against
a fake game (`sim`) before touching a phone.

## Quick start

```bash
python -m venv .venv && .venv\Scripts\activate        # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -e ".[dev]"
pytest                                                 # all offline, < 5 s
tricky-doors --config configs/default.yaml --check     # is everything wired?
tricky-doors --config configs/default.yaml --run       # one episode on the simulator, log in runs/
python -m tricky_doors.sim.bench                       # every simulator scenario, one row each
python -m tricky_doors.eval.report configs/eval_b0.yaml configs/eval_b1.yaml configs/eval_b2.yaml
```

On the real phone (PC + adb, see `docs/decisions/0002-platform.md`):

```bash
pip install -e ".[vision,qwen-dino]"
tricky-doors --config configs/model_perception.yaml --run --step --judge   # supervised; recorded in runs/
```

Optional extras: `.[vision]` (numpy/opencv/pillow), `.[qwen-dino]` (model perception), `.[solvers]` (z3), `.[llm]` (anthropic).
Local and free LLMs (Ollama, Groq, OpenRouter, Gemini) need no extra: see `configs/eval_b2_ollama*.yaml`.

## How it stays flexible

| You want to...                         | Do this                                                                                   |
|----------------------------------------|-------------------------------------------------------------------------------------------|
| add a skill                            | subclass `SolverSkill`, `@SKILLS.register("name")`, list it under `skills:` in a config   |
| add a puzzle solver                    | `@SOLVERS.register("kind")` on a function `solve(state) -> list[cell key]`                |
| swap real phone / replay / sim   | `device.kind` in the config (`android`, `replay`, `sim`)                                  |
| swap perception                        | `perception.kind` (`sim`, `qwen_dino`, `vision`)                                          |
| run B0 / B1 / B2                       | `configs/eval_b0.yaml`, `eval_b1.yaml`, `eval_b2.yaml` (they `extends: default.yaml`)     |
| add code without touching core         | put a module on the path and list it under `plugins:` in the config                       |
| change routing order                   | `router.skill_priority`, or `router.kind: llm` / `fixed`                                  |
| reuse knowledge after a reset          | `memory.path` + `save_on_end` / `load_on_start` (see `tests/integration`)                 |

See [docs/README.md](docs/README.md) for the architecture, the contracts between members and the perception docs.
Colab notebooks (perception server for phone runs, World 01 experiments) are in `notebooks/`.

## Who owns what

| Member | Area | Folder |
|--------|------|--------|
| 1 | Perception | `src/tricky_doors/perception/` |
| 2 | World model + memory | `src/tricky_doors/memory/` |
| 3 | Exploration + simulator | `exploration/`, `sim/` |
| 4 | Goals, router, Investigate, Enter code, LLM, logging, evaluation | `strategy/`, `eval/` |
| 5 | Execution: Android, verify, planner, solvers | `execution/` |

`contracts/`, `configs/` and `app/` are shared: changes need two reviewers (see `.github/CODEOWNERS`).

## Rules of thumb

- `WorldModel.update()` is the **only** writer of memory. Everyone else sends Observation / Feedback / GoalChange.
- Skills are read-only on the world and never call the LLM from `can_run`.
- Every new behaviour gets a test; every agent mistake in a real run becomes a case in `tests/router_situations.yaml` or a fixture.
- Commit messages: `area: what` (e.g. `memory: retry failed pair when inventory changes`).
