# Replay of real phone runs (decision viewer)

`python -m tricky_doors.sim.replay <run_dir> [--config configs/default.yaml] [--html out.html]`

Real phone runs are where perception errors show up. This tool takes a run folder and asks exploration, step by
step, what it would propose on the frames the phone really saw. Use it after a change to the exploration rules
(scoring, box filters, leave rule) to see which phone decisions would change, without going back to the phone.

## What a run folder needs

| File | Used for |
|---|---|
| `steps.jsonl` | one row per step: `action_detail`, `feedback`, `obs_before`, `obs_after`; rows with `perception_error` are failed captures |
| `observations/obs_XXXX.json` | the observation (key `observation`) the agent saw |
| `frames/obs_XXXX.png` | optional, only for the HTML report |
| `meta.json` | optional, shown at the top of the report |

Run folders live outside git (`runs/` is ignored); two of them are kept without screenshots in
`tests/fixtures/real_runs/` (see the README there).

## How it works

For every step of the run:

1. the observation before the step is loaded into a fresh `WorldModel` (`world.update(observation=...)`);
2. `ExploreSkill`, built with the options of `skills.explore` in the given config, is asked for its proposal;
3. what happened on the phone (the logged action, its feedback and the observation after it) is written to the
   world model with `world.update(observation=after, feedback=fb)`, exactly like the agent does.

So at every step the memory is what the phone run had, and the proposal is compared with the phone's action
(same kind and target). With the exploration code the phone ran (`main` at `5908447`) the replay of
`colab_b2-20261215-173230` gives the phone's choice in 14 of 14 steps; this is the check that the replay is built
right. Rules merged since then change a few decisions on purpose, and `tests/sim/test_replay.py` lists them
(`B2_CHANGED`, `PERCEPTION_CHANGED`): the leave-unproductive rule (#88) taps back after 4 taps without progress,
pickup-words (#94) prefers the wooden barrel to a 15 px "key" box, and the background-box rules (#92) drop the
"blue-tiled floor", so explore leaves the board at step 3 of the b2 run. A new difference makes the test fail, so a
rule change that alters a phone decision is seen and written down there.

## What it shows

Console table: step, scene, what was tapped on the phone (label), what exploration proposes now (label, or `BACK`),
whether they are the same, and the rationale. Skipped steps are listed below the table.

`--html out.html` writes one file: a summary table, then one section per step with the screenshot and an SVG on
top of it: detected boxes (blue, `ui` in orange), the box tapped on the phone (red) and the box exploration
proposes (green, dashed), and one sentence. The screenshot is linked with a path relative to the HTML file
(`../<run>/frames/obs_XXXX.png`), nothing is copied, so keep the HTML next to the run folders or in a folder
beside them. Without a screenshot the page shows only the boxes. No image library is needed.

## What is skipped

- observation file missing or broken (`obs_XXXX.json`): the step is skipped and listed;
- `failed_XXXX.json` rows (perception failed, e.g. `adb screencap` error or "inventory strip is not visible"):
  listed, they are not steps;
- a run without any usable step (for example only failed captures) prints "no replayable step" and exits with 1.

## Limits

- It asks only the **first choice** of exploration at each step: a counterfactual of one step. It never follows
  its own proposal, because if the phone had tapped something else we do not know the next screens. Differences
  therefore do not add up: a "different" step does not tell what the whole run would have looked like.
- Only exploration (`ExploreSkill`) is asked. The router, the goal manager and the other skills are not replayed,
  so a step the phone took with another skill is compared with what exploration alone would do.
- The memory is rebuilt from the logged observations and feedback. Anything the run logged differently from what
  the agent held in memory (for example facts added by other skills) is missing.
- A phone action that failed (no feedback in the row) is compared, but nothing is written to the memory for it.
- The run's own config (`config.json`) is not read; pass `--config` to try other options.
