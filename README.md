# Tricky-Doors-Agent

Hybrid hierarchical agent for the Android escape-room game **Tricky Doors** (ITU BLG 521E AI term project, team 5 Queens, December 2026).

```
screenshot -> Perceiver -> Observation -> WorldModel (memory) -> Goal Manager -> Router -> Skill -> Executor -> Verifier -> Feedback -> WorldModel
```

Skills (`explore`, `sweep`, `investigate`, `plan_dependency`, `solve_puzzle`, `enter_code`, `leave_screen`, `leave_puzzle`,
and `llm_direct` for B0) sit behind one interface. The router picks among the skills that are *eligible* right now; an LLM may
choose among them but can never pick an ineligible one. Everything runs offline against a fake game (`sim`) and replays of
recorded runs before touching a phone.

Baselines: **B1** fixed rule order, **B2** the LLM names one eligible skill, **B2 hints** B2 plus LLM item/target ideas stored as
hypotheses (`docs/llm-arms.md`), **B0** the LLM picks every tap (implemented, not run on the final code).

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

On the real phone or an emulator (PC + adb, see `docs/decisions/0002-platform.md`, `docs/emulator.md`):

1. Start the perception server: `notebooks/colab_perception_server.ipynb` (Qwen3-VL-4B, GPU), it prints a tunnel URL and token.
2. For B2: start Ollama locally, or `notebooks/colab_llm_server.ipynb` on a T4 (qwen2.5:14b), see `docs/remote-llm.md`.
3. OCR: install `tesserocr` and `eng.traineddata` into `.venv/tessdata` (`docs/action-text-feedback.md`).
4. Run (secrets only in environment variables, never in configs or commits):

```powershell
$env:TD_PERCEPTION_URL="https://<tunnel>.trycloudflare.com"; $env:TD_PERCEPTION_TOKEN="<token>"
$env:TESSDATA_PREFIX="$PWD\.venv\tessdata"
# B2 with a remote LLM only:  $env:TD_LLM_URL="https://<tunnel>/v1"; $env:TD_LLM_KEY="<key>"; $env:TD_LLM_MODEL="qwen2.5:14b"
tricky-doors --config configs/live_phone_b1.yaml       --check
tricky-doors --config configs/live_phone_b1.yaml       --run --judge --max-steps 500 --note "B1"
tricky-doors --config configs/live_phone_b2.yaml       --run --judge --max-steps 500 --note "B2"
tricky-doors --config configs/live_phone_b2_hints.yaml --run --judge --max-steps 500 --note "B2 hints"
```

The startup check stops the run if the device, perception, LLM or OCR is not ready. Each run writes `runs/<config>-<time>/`
(screenshots, observations, decisions, `memory.json`, `result.json`); run folders are not committed.

## Final results (level 1, best run per arm)

| | B1 (rules) | B2 (LLM router) | B2 hints |
|---|---|---|---|
| Level solved | no | no | no |
| Keys in the door lock (of 4) | 2 | **3** | **3** |
| Items found | **8** | 6 | 7 |
| Items used successfully | 3 | 3 | 3 |
| Cobweb solved (broom, 4th key) | **yes** | no | no |
| Scenes reached | 14 | 12 | 12 |
| Steps run | 326 | 250 | 469 |
| Time per step (s) | 17.2 | 31.1 | **15.0** |
| LLM calls | 0 | 121 | 141 |

B1 and B2 hints: final code (`3ffb8af`), Qwen3-VL-4B perception (B1 on the phone, B2 hints on the emulator with qwen2.5:14b).
B2: best earlier run (older code, qwen2.5:7b). In B2 hints the third key went into the lock through the LLM's own idea.
Few runs, different devices and code versions: indications, not statistics (`docs/evaluation-protocol.md`).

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
| 1 Rabia | Perception | `src/tricky_doors/perception/` |
| 2 Hacer | World model + memory | `src/tricky_doors/memory/` |
| 3 Eda | Exploration, sweep, simulator, replay | `exploration/`, `sim/` |
| 4 Racha | Goals, router, skills, LLM and its arms, logging, evaluation | `strategy/`, `eval/` |
| 5 Asude | Execution: Android, verify, planner, solvers | `execution/` |

`contracts/`, `configs/` and `app/` are shared: changes need two reviewers (see `.github/CODEOWNERS`).

## Rules of thumb

- `WorldModel.update()` is the **only** writer of memory. Everyone else sends Observation / Feedback / GoalChange.
- Skills are read-only on the world and never call the LLM from `can_run`.
- Every new behaviour gets a test; every agent mistake in a real run becomes a case in `tests/router_situations.yaml` or a fixture.
- Commit messages: `area: what` (e.g. `memory: retry failed pair when inventory changes`).
