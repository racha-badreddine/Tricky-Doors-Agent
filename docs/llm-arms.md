# B2 arms: the LLM says which item to try on which object

Plain B2 (`configs/live_phone_b2.yaml`): the LLM only picks a skill name among the eligible ones. Its reasoning
("the broom might reach the cobweb") was logged and lost, and `plan_dependency` was never eligible in a run
(it plans only from verified, still-closed locks; 21 Dec runs 190208, 012513, 081436: eligible 0 times).

Two arms, each its own config, so each can be compared with plain B2 (and B1):

| Arm | Config | What the LLM decides | Extra LLM calls per run |
|---|---|---|---|
| pick | `configs/live_phone_b2_pick.yaml` | when `investigate` acts: which of its 5 best reachable (item, object) pairs to try | about one per investigate turn (~40) |
| hints | `configs/live_phone_b2_hints.yaml` | once per new item (again after 6+ new objects): up to 3 known objects to try it on | at most 24 |

Both keep the rules as the safety net: the menu / object list only holds uses memory allows (not refused by the
game, not tried in the same situation, reachable, not a known way to another screen); without a usable answer
the rules' choice is used.

* **pick** (`skills.investigate.llm_pick`): the pick is kept until it is tried, so a walk to another room is
  not re-asked at every hop (its rationale starts with "walk to", so the router lets the walk finish).
* **hints** (`skills.plan_dependency.llm_hints`): answers are stored in memory as hypotheses with source LLM
  (`<scene>/<object> llm_try:<item>`), the lowest trust: they never overwrite what the game showed. The
  memory view shows them to the router as "idea, not checked". `plan_dependency` follows them after any
  verified plan, best first; each idea is tried once.

Logs: each step's `llm_arms` lists the questions asked (menu / objects, the answer, the justification).

Run (same as B2, other config):

```powershell
tricky-doors --config configs/live_phone_b2_pick.yaml --run --judge --note "B2 pick"
tricky-doors --config configs/live_phone_b2_hints.yaml --run --judge --note "B2 hints"
```
