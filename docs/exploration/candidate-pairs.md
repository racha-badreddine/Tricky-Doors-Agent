# Candidate (item, target) pairs

Issues #53, #79. Owner: Member 3 (exploration). Consumer: Member 4 (`investigate`, goal manager).

`exploration/candidates.py` ranks which inventory item to try on which hotspot, in **every discovered scene**, not only the current one. M4's `strategy/investigate_skill.py` acts on the best pair: it uses the item when the target is here, and otherwise walks one hop toward it.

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
score = scoring.pair_score(world, scene, item, hotspot)    # 0 / 0.3 never tapped / 0.2 or 1.0 tapped, no effect
      + locked_bonus      if hotspot.state == "locked"
      + affinity_bonus    if the item fits the target (affinity table)
      - distance_penalty  * scene hops
```

An object tapped without effect scores 1.0 only with evidence that it takes an item (#139): it is reported locked,
memory holds a locked / needs fact or an unfilled `MultiLock` for it, its name is one of `lock_words`, or the item fits
it (affinity). Otherwise it scores `pair_no_evidence`. Such a pair is below `min_score`; it is offered last, only for
an object of the current scene, once nothing is left to explore, and each item at most `pair_tries_without_affinity`
times.

A pair is dropped when any of these holds:

- `scoring.is_blocked` (menu / hint / shop / currency), a back control, or `kind == "ui"`.
- `pair_score == 0`: the target was already opened, already gave something, or moved us. Exception: it leads into a puzzle the agent cannot solve and the item fits its name or the word "puzzle" (`puzzle_entrance_fit`); each such item is used there once.
- `world.pair_retry_allowed(item, hotspot, scene_id=...)` is false.
- The scene cannot be reached through known transitions.
- The target is in **another scene** and has neither an affinity nor a `"locked"` state. An unrelated object far away is not worth walking to; exploring the current room comes first.
- The total is below `min_score` (except the last resort above).

Ties are sorted by `distance`, then by discovery order, so the ranking is deterministic.

### Affinity table

The table maps item words to target words. Matching uses whole tokens: text is split on spaces, `_` and `-`. Multi-word entries such as `"fuse panel"` must appear as consecutive tokens. The item word is looked up in the item id. The target word is looked up in the hotspot's `kind`, `label` and `id`, so it still works when `kind` is `unknown`. For example, `exit_door` or label `door` matches `key`, `bent_pry_tool` matches `pry tool`, and `clock` does **not** match `key`. When nothing matches, the pair keeps a neutral 0 and is not penalized.

The table is hand-written domain knowledge and comes in two parts. The report lists both. None of the entries is a verified solution step.

| Part | Content | Rule for an entry |
|---|---|---|
| `GENERIC_AFFINITY` | key → door / lock / keyhole / safe / padlock; match, lighter → fireplace / candle / stove; screwdriver → screw / cover; battery → remote / flashlight; coin → slot; broom, brush → cobweb / web / dust; gem, gemstone, ruby, jewel → socket / slot / recess / chest / puzzle; stone, crystal → socket / slot / recess | A player would guess the pair without having seen the level. |
| `WORLD01_AFFINITY` | match → grate / firebox; paper, fuse, magnet, rope, chair leg, pry tool, chess piece, chip(s), bottle, gloves | Taken from World 01 fixture names (inventory ids, scene and object names). |

`screwdriver` does not list `panel`, because M1 labels keypads `puzzle panel` and a token match would send the screwdriver to a keypad.

`affinity_table(options)` returns the table in use. With `level_affinity: true`, both parts are merged per item word, with generic targets first; `DEFAULT_AFFINITY` is that merged table. With `level_affinity: false`, only `affinity` (the generic part) is used.

The code default is `false`, so a call without options uses the generic pairs only. `configs/default.yaml` sets `skills.investigate.level_affinity: true` for development, which affects only `investigate`. `strategy/goal_manager.py` and `strategy/classify.py` call `candidate_pairs` without options, so they always use the generic table. To make them use the same table as `investigate`, they can pass it `investigate`'s options.

**Final evaluation:** set `skills.investigate.level_affinity: false`. No part of the agent then uses pairs taken from World 01.

### Options (all optional)

| Key | Default | |
|---|---|---|
| `affinity` | `GENERIC_AFFINITY` | Always used. A table given here replaces the default. |
| `level_affinity_pairs` | `WORLD01_AFFINITY` | Level-specific pairs. A table given here replaces the default. |
| `level_affinity` | false | true = also `level_affinity_pairs`. `configs/default.yaml` sets it to true under `skills.investigate`. |
| `affinity_bonus` | 1.0 | |
| `locked_bonus` | 0.5 | |
| `distance_penalty` | 0.25 | Per hop. |
| `min_score` | 0.5 | |
| `lock_words` | lock, door, chest, box, socket ... | Names of things that take an item. |
| `pair_no_evidence` | 0.2 | |
| `pair_tries_without_affinity` | 1 | Per item and object. |
| `infer_back` | true | See below. |
| `blocked_keywords` | same as explore | |

### Way back (`infer_back`)

Transitions are learned only by taking them. An agent that walked A → B → C without tapping any back control has no known path from C to A. With `infer_back`, an untried back control in B is assumed to lead to B's only known predecessor. Arriving through a back control does not count as a predecessor. A real tap records the true transition and replaces the guess. Explore keeps the old behaviour, because `infer_back` defaults to `False` in `frontier.scene_distances` and `navigation.first_hop`.

## How `investigate` uses it

`strategy/investigate_skill.py` (M4) takes its options from `skills.investigate` in the config and passes them to `candidate_options`. For the first pair it can act on:

```python
for c in candidate_pairs(world, options=opts):
    if c.scene_id == here:
        return use_item(c)                                    # USE_ITEM here
    hop = first_hop(world, here, c.scene_id, infer_back=True)
    if hop:
        return tap(hop)                                       # one step toward c.scene_id
```

The router re-plans after each move (NEW_INFO). `explain()` returns the pair's `reason`, so the LLM prompt shows why a pair was chosen.

## Bench (`python -m tricky_doors.sim.bench`)

Steps / taps with `configs/default.yaml`. `skills.investigate.level_affinity` true and false give the same rows, because the simulator scenarios only use keys (`key`, `silver_key`, `gold_key`, `brass_key`) and `key` is a generic pair.

| Scenario | Normal | Unknown kinds |
|---|---|---|
| clue_code | 21 / 21 | 21 / 21 |
| far_key | 15 / 16 | 21 / 22 |
| hud_room | 3 / 4 | 3 / 4 |
| live_like | 7 / 8 | 7 / 8 |
| queens_room | 8 / 9 | 9 / 10 |
| sliding_room | 9 / 10 | 9 / 10 |
| three_rooms_chain | 8 / 12 | 10 / 15 |
| two_rooms | 4 / 5 | 5 / 6 |
| zoom_reveal | 5 / 6 | 6 / 7 |

Before the candidate ranking (explore only), `far_key` took 33 / 41 steps / taps, or 38 / 49 with unknown kinds.

In `three_rooms_chain`, taps rise above steps because the level has two keys and the affinity table cannot tell which one opens the exit. Each `USE_ITEM` costs two taps (select the item, then tap the target).
