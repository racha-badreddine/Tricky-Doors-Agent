# Candidate (item, target) pairs

Issue #53. Owner: Member 3 (exploration). Consumer: Member 4 (Investigate).

`exploration/candidates.py` ranks which inventory item to try on which hotspot, in **every discovered scene**, not only the current one. M4's `strategy/investigate_skill.py` is unchanged. `exploration/investigate_v2.py` is a reference skill that shows how the list is used, and `configs/m3_candidates.yaml` runs it in place of `investigate`.

## API

```python
from tricky_doors.exploration.candidates import Candidate, candidate_pairs

cands: list[Candidate] = candidate_pairs(world, limit=10, options=None)   # best first
```

| Field | Meaning |
|---|---|
| `score` | Higher = try sooner. |
| `item` | Inventory item id. |
| `scene_id` | Scene that holds the target. It may differ from `world.scene_id`. |
| `target_id` | Hotspot id in that scene. |
| `distance` | Scene hops from the current scene; 0 = the target is here. |
| `reason` | Score breakdown, e.g. `pair 0.30 + locked 0.50 + affinity key~door 1.00 - distance 3x0.25`. Fits logs and LLM prompts. |

`candidate_pairs` is read-only on the world. It does not call the LLM, so it is safe inside `can_run`.

## Score

```
score = scoring.pair_score(world, scene, item, hotspot)    # 0 / 0.3 never tapped / 1.0 tapped, no effect
      + locked_bonus      if hotspot.state == "locked"
      + affinity_bonus    if the item fits the target (affinity table)
      - distance_penalty  * scene hops
```

A pair is dropped when any of these holds:

- `scoring.is_blocked` (menu / hint / shop / currency), a back control, or `kind == "ui"`.
- `pair_score == 0`: the target was already opened, already gave something, or moved us.
- `world.pair_retry_allowed(item, hotspot, scene_id=...)` is false.
- The scene cannot be reached through known transitions.
- The target is in **another scene** and has neither an affinity nor a `"locked"` state. An unrelated object far away is not worth walking to; exploring the current room comes first.
- The total is below `min_score`.

Ties are sorted by `distance`, then by discovery order, so the ranking is deterministic.

### Affinity table

`candidates.DEFAULT_AFFINITY` maps item words to target words. Matching uses whole tokens: text is split on spaces, `_` and `-`. Multi-word entries such as `"fuse panel"` must appear as consecutive tokens. The item word is looked up in the item id. The target word is looked up in the hotspot's `kind`, `label` and `id`, so it still works when `kind` is `unknown`. For example, `exit_door` or label `door` matches `key`, `bent_pry_tool` matches `pry tool`, and `clock` does **not** match `key`. When nothing matches, the pair keeps a neutral 0 and is not penalized.

The entries are guesses made from World 01 fixture names (inventory ids, scene and object names). None of them is a verified solution step.

### Options (all optional)

| Key | Default | |
|---|---|---|
| `affinity` | `DEFAULT_AFFINITY` | A table given here replaces the default. |
| `affinity_bonus` | 1.0 | |
| `locked_bonus` | 0.5 | |
| `distance_penalty` | 0.25 | Per hop. |
| `min_score` | 0.5 | |
| `infer_back` | true | See below. |
| `blocked_keywords` | same as explore | |

### Way back (`infer_back`)

Transitions are learned only by taking them. An agent that walked A → B → C without tapping any back control has no known path from C to A. With `infer_back`, an untried back control in B is assumed to lead to B's only known predecessor. Arriving through a back control does not count as a predecessor. A real tap records the true transition and replaces the guess. Explore keeps the old behaviour, because `infer_back` defaults to `False` in `frontier.scene_distances` and `navigation.first_hop`.

## Using it in M4's Investigate

The minimal change keeps the current scene only and adds the ranking:

```python
from tricky_doors.exploration.candidates import candidate_pairs

def _candidates(self, world):
    here = world.scene_id or ""
    return [c for c in candidate_pairs(world, options=self.options) if c.scene_id == here]

def propose(self, world, goal):
    c = self._candidates(world)[0]
    return Proposal(actions=[Action(kind=ActionKind.USE_ITEM, item=c.item, target=c.target_id)],
                    rationale=f"try {c.item} on {c.target_id} ({c.reason})")
```

The full version, which walks to other scenes, follows `exploration/investigate_v2.py`:

```python
from tricky_doors.exploration.navigation import first_hop

for c in candidate_pairs(world, options=opts):
    if c.scene_id == here:
        return use_item(c)                                    # USE_ITEM here
    hop = first_hop(world, here, c.scene_id, infer_back=True)
    if hop:
        return tap(hop)                                       # one step toward c.scene_id
```

`check_termination`: for `USE_ITEM`, return DONE when the action changed something and FAILED otherwise. For a walking tap, return CONTINUE when the scene changed and FAILED otherwise. The router re-plans after each move (NEW_INFO).

For the LLM router, `explain()` can return `cands[0].reason` so the prompt shows why a pair was chosen.

## Bench (`python -m tricky_doors.sim.bench`)

Steps / taps. "Before" is `configs/default.yaml`, "after" is `configs/m3_candidates.yaml`.

| Scenario | Normal before | Normal after | Unknown kinds before | Unknown kinds after |
|---|---|---|---|---|
| clue_code | 17 / 17 | 17 / 17 | 17 / 17 | 17 / 17 |
| **far_key** | **33 / 41** | **15 / 16** | **38 / 49** | **21 / 22** |
| hud_room | 4 / 5 | 3 / 4 | 4 / 5 | 3 / 4 |
| queens_room | 9 / 10 | 8 / 9 | 11 / 13 | 9 / 10 |
| sliding_room | 10 / 11 | 9 / 10 | 12 / 14 | 9 / 10 |
| three_rooms_chain | 10 / 13 | 8 / 12 | 10 / 13 | 10 / 15 |
| two_rooms | 5 / 6 | 4 / 5 | 7 / 9 | 5 / 6 |
| zoom_reveal | 7 / 8 | 5 / 6 | 9 / 11 | 6 / 7 |

In `three_rooms_chain` with unknown kinds, steps stay at 10 and taps rise from 13 to 15. The level has two keys, and the affinity table cannot tell which one opens the exit. `silver_key` is therefore tried on `exit_door` (and, after `gold_key` changes the inventory, `pair_retry_allowed` allows one more try). Each `USE_ITEM` costs two taps (select the item, then tap the target), while explore's plain taps cost one.
