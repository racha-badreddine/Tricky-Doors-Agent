# Real phone runs (replay fixtures)

Only `steps.jsonl` and `observations/*.json` of five real runs are kept here (no screenshots, about 2 MB in total).
`python -m tricky_doors.sim.replay <run_dir>` and `tests/sim/test_replay.py` read them; see `docs/exploration/replay.md`.

| Run | Started | Config | Commit | Branch | Machine | Note |
|-----|---------|--------|--------|--------|---------|------|
| `colab_b2-20261215-173230` | 2026-12-15 17:32 (+03:00) | `configs/colab_b2.yaml` | `5908447` | `main` | Windows 11 (MSI) | C best perception, B2 qwen7b reasoning (LLM router, 14 steps) |
| `colab_perception-20261215-164855` | 2026-12-15 16:48 (+03:00) | `configs/colab_perception.yaml` | `5908447` | `m2/stable-ids` | Linux (Raider) | B hybrid+exact+filters, B1 (rule router, 11 steps, 3 failed captures) |
| `eval_phone_b1-20261216-155853` | 2026-12-16 15:58 (+03:00) | `configs/eval_phone_b1.yaml` | `0de775b` | `fix/message-band` | Windows 11 (MSI) | B1 baseline, 84 steps with sweep taps (before `leave_screen`, #104) |
| `live_phone_b2-20261220-134013` | 2026-12-20 13:40 (+03:00) | `configs/live_phone_b2.yaml` | `f91b055` | `main` | emulator | B2, rule router, 120 steps, unsolved (issue #127: pair_score, background room objects, unreachable frontier). Only `steps.jsonl` (slimmed) and `observations/*.json` (id, step, observation); no screenshots |
| `live_phone_b2-20261220-190208` | 2026-12-20 19:02 (+03:00) | `configs/live_phone_b2.yaml` | - | - | - | B2, 153 steps, unsolved (issue #139: keyholes tapped as keys, items tried on decor, gem and the chest puzzle). Slimmed the same way |

Source: `meta.json` of each run folder (device `android`, perceiver `remote`). The first two were recorded on 15 Dec 2026
with the exploration code of `main` at `5908447`, so a replay with that code reproduces the phone's choices.
The third is from 16 Dec and holds the duplicate boxes, the barrel close-up and the dead chain of issue #105.
The second run contains `failed_XXXX.json` observation files (a failed `adb screencap`); the replay skips them.
