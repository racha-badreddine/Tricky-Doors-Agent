# Contracts between members

| Contract | File | Producer -> consumer |
|----------|------|----------------------|
| `Observation`, `Hotspot`, `InventoryItem` | `contracts/observation.py` | M1 -> M2 (and skills via memory) |
| `Action` | `contracts/actions.py` | skills (M3, M4, M5) -> M5 executor |
| `Feedback` | `contracts/feedback.py` | M5 verifier -> M2 |
| `Fact`, `FactStatus`, `Source` | `contracts/facts.py` | everyone proposes, M2 decides |
| `Goal`, `GoalChange` | `contracts/goals.py` | M4 -> skills; others -> M4 via `GoalChange` |
| `SolverSkill`, `Proposal`, `Event`, `Termination` | `contracts/skill.py` | M3/M4/M5 implement, M4 routes |

Rules
1. A contract change is its own PR, announced in the group chat, reviewed by all five.
2. Add fields with defaults; never rename or remove without a migration note in `docs/decisions/`.
3. Hotspot ids must be stable within a scene; scene ids stable across runs (`memory/ids.py`).
4. Failed attempts are context-dependent: retry only when inventory or target state changed (`memory/rules.py`).
