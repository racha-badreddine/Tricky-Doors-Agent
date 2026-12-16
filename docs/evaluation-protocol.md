# Final evaluation protocol (phone)

Owner: Member 4. What we compare, how the runs are made, and how the numbers for the report are produced.
Everything here uses code that is already on `main`; nothing has to be built on the day.

## What is compared

| Baseline | Config | Who decides |
|---|---|---|
| **B0** | `configs/eval_phone_b0.yaml` | The LLM alone picks every object to tap (`llm_direct`). No skills, no memory view. |
| **B1** | `configs/eval_phone_b1.yaml` | The hybrid agent with the rule router: skills in priority order. No LLM. |
| **B2** | `configs/eval_phone_b2.yaml` | The hybrid agent; the LLM picks among the eligible skills (rules when it abstains). |

The three configs are identical except for the router and the LLM: same phone, same perception server,
`max_steps: 120`, fast path on, generic item/target pairs only (`level_affinity: false`, checked by
`tests/integration/test_eval_fairness.py`). The LLM is `qwen2.5:7b-instruct` in Ollama on the agent PC, at
temperature 0. Perception runs on Colab (T4), with one server configuration for all runs (see "Fixed settings").

The simulator results (`python -m tricky_doors.sim.bench --config configs/eval_b1.yaml`, same for b0 / b2) are
reported as a second, cheaper table: they show behaviour on known levels, not perception quality.

## Fixed settings (write them in the report)

* **Level and start point:** one level, one start screen, agreed before the first run (e.g. World 01, level 1,
  first room). Before every run, put the game back there (`reset_mode: manual` asks for it).
* **Perception server:** one `model_perception.yaml` for all runs. Decide it once (baseline, or hybrid + exact
  reuse + box and HUD filters), restart the server (cell 4), and check in the first run's
  `observations/*.json` that `inference.path` shows what you chose. Do not change it between baselines.
* **Phone:** Do Not Disturb on, "Stay awake" on, landscape, the same phone for every run.
* **Budget:** `max_steps: 120` per run. A run that loops for more than ~15 actions without anything new may be
  stopped with Ctrl+C; it is kept and counted (`end_reason: interrupted`).
* **Code:** all runs from the same commit. `meta.json` records it; the aggregate table shows it per run.

## Runs

* At least **3 runs per baseline**; more if time allows. Interleave them (B1, B2, B0, B1, B2, B0, ...) so that a
  slower Colab hour or a tired phone does not hit one baseline only.
* Each run: set the URL and token once per Colab session, then

  ```powershell
  $env:TD_PERCEPTION_URL = "<URL from cell 5>"
  $env:TD_PERCEPTION_TOKEN = "<TOKEN from cell 5>"
  tricky-doors --config configs/eval_phone_b1.yaml --run --judge --note "B1, run 1"
  ```

  `TD_PERCEPTION_URL` replaces the `url:` of every config, so the three configs need no editing.
  `--judge` asks at the end whether the level was solved (a person checks the phone). `--note` starts with the
  baseline name, then a comma.
* B2 and B0 need Ollama running on the PC (`ollama list` shows the model).
* A run that ends with a setup failure before the first action (preflight, Colab down at the start) is not
  counted; rerun it. A run that fails later (Colab disconnect for more than 2 minutes, adb lost) is counted,
  with its end reason.

Each run folder then holds `report.md` (one run) and `replay.html` (the decision viewer).

## Numbers for the report

```powershell
python -m tricky_doors.eval.aggregate runs\eval_phone_b0-* runs\eval_phone_b1-* runs\eval_phone_b2-* --out evaluation
```

It writes into `evaluation/`:

| File | Content |
|---|---|
| `baselines.md` / `baselines.csv` | One row per baseline: solve rate, share of runs that got an item, items per run, steps and minutes to the first item (median), scenes reached, steps, share of actions that changed the screen, loops, seconds per step, perception calls, perception skipped by the fast path, failed perceptions, LLM calls and abstentions. |
| `runs.csv` | One row per run (also commit, note, end reason, skill counts), for a table in the appendix or a sheet. |
| `chart_*.png` | One bar chart per headline metric: solve rate, runs with an item, items per run, minutes to the first item, scenes reached, seconds per step. |

`--group note` groups by the text before the first comma of `--note` instead (e.g. to compare two perception
settings of the same baseline).

**Headline metrics.** If no baseline solves the level, the comparison rests on progress: runs that got an
item, items per run, time to the first item and scenes reached. Report the time per step next to them: B2 and
B0 pay for LLM calls, and all baselines pay for perception.

**What to quote from the logs.** For each baseline, one or two steps from `replay.html` / `report.md` that
explain a result (a loop, a missed object, an LLM justification), with the run name and step number.

## Fairness notes for the report

* No level-specific knowledge in the evaluated configs: `level_affinity: false`; the HUD and box rules are
  layout rules, not level solutions.
* Walkthroughs of the evaluated level are not used. A walkthrough-informed run, if any, is reported separately
  as an oracle upper bound.
* All baselines see the same perception output; differences come from the decision layer.
