# Roadmap - Milestone 1 (8 Nov -> 22 Nov 2026)

**Goal of M1:** a real screenshot from the phone goes in, a valid `Observation` comes out, and the contracts between us are
checked by CI. Everything after M1 (end-to-end on the real game, evaluation, report) builds on this.

Create the M1 issues with: `python scripts\create_issues.py --only M1 --assign m1=...,m2=...,m3=...,m4=...,m5=...`
Later milestones are created the same way (`--only M2`, `--only M3`, `--only Final`) when the team is ready for them.

## Done when (M1 checklist)
- [ ] The phone works from the PC: screenshot + tap succeed, `tricky-doors --config configs/android.yaml --check` passes (M5)
- [ ] Decided and written down where the agent runs (PC over adb, or on the phone) - `docs/decisions/0002-platform.md` (M5)
- [ ] 30-50 real screenshots with hand labels and `meta.json` in `fixtures/` (M1)
- [ ] On those fixtures: hotspots found and the same room gets the same `scene_id`; numbers reported in the PRs (M1)
- [ ] Coordinates decision made (resolution-independent) and contracts reviewed as v0 (everyone)
- [ ] JSON Schemas exported, CI fails if they are stale, golden examples validate (M2)
- [ ] Simulator has a puzzle room and a clue-code room; real LLM client with call budget and logging (M3, M4)

## Order (what blocks what)

| # | Issue | Owner | Needs | Target |
|---|-------|-------|-------|--------|
| 1 | Device: set up the real Android phone | M5 | - | Tue 10 Nov |
| 2 | Spike: where does the agent run | M5 | - | Tue 10 Nov |
| 3 | Android: smoke test on the real phone + BACK | M5 | 1 | Fri 13 Nov |
| 4 | Capture 30-50 real screenshots | M1 | 1 | first 5 by Wed 11, all by Fri 13 |
| 5 | Resolution-independent coordinates (decision) | M1 | 4 | Sun 15 Nov |
| 6 | Contracts: review v0 together | everyone | 4, 5 | Sun 15 Nov (sync) |
| 7 | Contracts: export JSON Schemas + CI check | M2 | - | Wed 18 Nov |
| 8 | Contracts: golden examples + validation tests | M2 | 6 | Wed 18 Nov |
| 9 | Perception: hotspot discovery (click-and-diff) | M1 | 4 | Fri 20 Nov |
| 10 | Perception: stable `scene_id` | M1 | 4 | Fri 20 Nov |
| 11 | Simulator: puzzle + clue-code scenarios | M3 | - | Fri 20 Nov |
| 12 | LLM: real client, prompts, budget, logging | M4 | - | Fri 20 Nov |

Issues 1, 2, 7, 11 and 12 do not need the phone, so they can start today.

## Week by week

**Week 1 (9-15 Nov): get the phone talking, get real data**
- M5: items 1 and 2 first (decide by Tue 10), then 3.
- M1: as soon as item 1 is done, capture the first screenshots (item 4). Until then, read the walkthrough levels and decide which rooms to capture.
- M2: start item 7 (schema export script); draft the golden examples for item 8 from simulator output.
- M3: item 11. M4: item 12.
- **Sync Sun 15 Nov (30 min):** review the contracts with real screenshots in hand, settle the coordinates question, check phone status.

**Week 2 (16-22 Nov): perception on real data, contracts checked by CI**
- M1: items 9 and 10 on the fixtures; report recall of labelled hotspots and the scene-id confusion matrix.
- M2: finish 7 and 8 after the Sunday review.
- M3 and M4: finish 11 and 12; review each other's PRs.
- **Sync Sun 22 Nov (45 min):** M1 demo (one real screenshot -> `Observation`), close M1, create the M2 issues with `--only M2`. The contract freeze (25 Nov) is an M2 issue.

## If something blocks you
- A teammate's phone refuses USB debugging or tapping: use an emulator for M1 only (`device.kind: android`, `reset_mode: none`) and tell the group.
- The phone is shared: capture screenshots in one session, commit them, and everyone works from the fixtures.
- Unsure whether a change needs everyone: contract file change = open a `contract` issue (see `docs/contracts.md`); anything else = normal PR.

## Not in M1 (do not start yet)
Real executor/verifier on the live game, exploration scoring on real data, memory contradictions and scene merging, solvers for new puzzle
families, evaluation runs, the report. They are in the M2 and M3 issue lists.
