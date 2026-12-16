# Real phone runs (replay fixtures)

Only `steps.jsonl` and `observations/*.json` of two real runs are kept here (no screenshots, 208 KB in total).
`python -m tricky_doors.sim.replay <run_dir>` and `tests/sim/test_replay.py` read them; see `docs/exploration/replay.md`.

| Run | Started | Config | Commit | Branch | Machine | Note |
|-----|---------|--------|--------|--------|---------|------|
| `colab_b2-20261215-173230` | 2026-12-15 17:32 (+03:00) | `configs/colab_b2.yaml` | `5908447` | `main` | Windows 11 (MSI) | C best perception, B2 qwen7b reasoning (LLM router, 14 steps) |
| `colab_perception-20261215-164855` | 2026-12-15 16:48 (+03:00) | `configs/colab_perception.yaml` | `5908447` | `m2/stable-ids` | Linux (Raider) | B hybrid+exact+filters, B1 (rule router, 11 steps, 3 failed captures) |

Source: `meta.json` of each run folder (device `android`, perceiver `remote`). Both were recorded on 15 Dec 2026
with the exploration code of `main` at `5908447`, so a replay with that code reproduces the phone's choices.
The second run contains `failed_XXXX.json` observation files (a failed `adb screencap`); the replay skips them.
