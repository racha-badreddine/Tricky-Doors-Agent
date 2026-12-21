"""B2 arms in which the LLM says which item to try on which object (Member 4).

Two arms, each switched on in its own config, so they can be compared with plain B2 and with each other:

* **pick** (``skills.investigate.llm_pick``): when investigate acts, its best reachable (item, object) pairs
  become a numbered menu and the LLM picks one. The rules still build the menu (only pairs memory allows: not
  refused by the game, not tried in the same context, reachable), so the LLM chooses among safe options. The
  pick is kept until it is tried, so a walk to another room is not re-asked at every hop.
* **hints** (``skills.plan_dependency.llm_hints``): when an item enters the inventory (and again when many new
  objects were seen), the LLM names up to three known objects it would try the item on. They are stored in
  memory as hypotheses with source LLM (lowest trust: a fact the game showed always wins), and plan_dependency
  walks to them and tries them, best first.

21 Dec runs: in B2 the LLM only chose a skill name; its reasoning ("the broom might reach the cobweb") was
logged and lost, and plan_dependency was never eligible (it plans only from verified, still-closed locks,
which a single run never has).
"""

from __future__ import annotations

import re
from typing import Any

from tricky_doors.contracts.facts import Fact, FactStatus, Source
from tricky_doors.contracts.goals import Goal
from tricky_doors.exploration.candidates import Candidate, candidate_options, useless
from tricky_doors.exploration.frontier import scene_distances
from tricky_doors.exploration.scoring import candidates, is_back
from tricky_doors.memory.world_model import WorldModel

HINT_PREFIX = "llm_try:"                 # fact predicate: "llm_try:<item id>", subject "<scene>/<hotspot>"
_ANSWER = re.compile(r"ANSWER\s*:\s*([^\n]*)", re.IGNORECASE)


def _names() -> tuple[Any, Any, Any]:
    from tricky_doors.strategy import memory_view  # noqa: PLC0415 (memory_view imports skills' modules)

    return memory_view.item_name, memory_view.object_name, memory_view.describe_scene


def _numbers(text: str, n: int) -> list[int] | None:
    """Numbers 1..n from the last 'ANSWER:' line, in order, without repeats; [] for 'none'; None = no answer."""
    found = _ANSWER.findall(text or "")
    if not found:
        return None
    line = found[-1].strip()
    if line.casefold().startswith("none"):
        return []
    out: list[int] = []
    for tok in re.findall(r"\d+", line):
        k = int(tok)
        if 1 <= k <= n and k not in out:
            out.append(k)
    return out


def _abstain(llm: Any) -> None:
    if hasattr(llm, "record_abstention"):
        llm.record_abstention()


# ------------------------------------------------------------------------------------------------ arm "pick"
def reason_words(c: Candidate) -> str:
    """Candidate.reason ("pair 1.00 + locked 0.50 + affinity broom~web 1.00") in words for the LLM."""
    words = []
    if "locked" in c.reason:
        words.append("looks locked")
    if m := re.search(r"affinity (\S+)~(\S+)", c.reason):
        words.append(f"names fit ({m.group(1)} ~ {m.group(2)})")
    if "last resort" in c.reason:
        words.append("only a last resort")
    return ", ".join(words) or "no special evidence"


def pick_prompt(world: WorldModel, goal: Goal, menu: list[Candidate], view_chars: int = 1500) -> str:
    from tricky_doors.strategy import memory_view  # noqa: PLC0415

    item_name, object_name, _ = _names()
    lines = ["You decide what an agent playing an escape-room game tries next. It holds items and can use one "
             "on an object it has seen.", "", memory_view.render(world, goal, view_chars), "",
             "Item uses the agent can try now (none of them was tried before in this situation):"]
    for i, c in enumerate(menu, 1):
        where = "here" if c.distance == 0 else f"in another room, {c.distance} step(s) away"
        lines.append(f"{i}. {item_name(world, c.item)} on {object_name(world, c.scene_id, c.target_id)} "
                     f"({where}; {reason_words(c)})")
    lines += ["", "Which use is most likely to make progress? Think about what each item is for in an escape "
              "room (keys open locks, a broom reaches high places or sweeps, a knife cuts, a stick pokes or "
              "extends, a gem fits a socket). Think briefly (at most three sentences), then end with one line "
              "'ANSWER: <number>'."]
    return "\n".join(lines)


def ask_pick(llm: Any, world: WorldModel, goal: Goal, menu: list[Candidate],
             view_chars: int = 1500) -> tuple[int | None, str]:
    """(index into ``menu`` the LLM picked, or None, its justification)."""
    if llm is None or not menu:
        return None, ""
    text = llm.complete(pick_prompt(world, goal, menu, view_chars)) or ""
    picked = _numbers(text, len(menu))
    if not picked:
        _abstain(llm)
        return None, text.strip()[:400]
    return picked[0] - 1, _ANSWER.split(text)[0].strip()[:400]


# ----------------------------------------------------------------------------------------------- arm "hints"
def hint_objects(world: WorldModel, item: str, options: dict[str, Any] | None = None,
                 limit: int = 30) -> list[tuple[str, str]]:
    """(scene, hotspot) of named objects the agent knows and can reach, worth asking about for ``item``:
    not back/ui, not a known way to another screen, not called useless by the game, not opened, and ``item``
    not refused or tried there."""
    opts = candidate_options(options)
    here = world.scene_id or ""
    dist = scene_distances(world, here, infer_back=bool(opts["infer_back"]))
    seen: set[tuple[str, str]] = set()
    out: list[tuple[int, int, str, str]] = []
    for order, sid in enumerate(world.state.scenes):
        if sid not in dist:
            continue
        for h in candidates(world, sid, opts):
            label = (h.label or "").strip() or ("" if h.kind == "unknown" else f"unnamed {h.kind}")
            if not label or is_back(h) or h.kind == "ui" or (sid, label.casefold()) in seen:
                continue
            if f"{sid}/{h.id}" in world.state.opened or useless(world, sid, h, opts):
                continue
            if world.transition(sid, h.id) is not None:
                continue            # a way to another screen that already works: not a place to use an item
            if not world.pair_retry_allowed(item, h, scene_id=sid):
                continue
            seen.add((sid, label.casefold()))
            out.append((dist[sid], order, sid, h.id))
    out.sort()
    return [(sid, hid) for _, _, sid, hid in out[:limit]]


def hint_prompt(world: WorldModel, item: str, objects: list[tuple[str, str]]) -> str:
    item_name, object_name, describe_scene = _names()
    lines = ["You help an agent playing an escape-room game decide where to use an item.",
             f"Item in the inventory: {item_name(world, item)}.",
             f"Other items held: {', '.join(item_name(world, i) for i in world.inventory if i != item) or 'none'}.",
             "Objects the agent has seen and can walk to:"]
    for i, (sid, hid) in enumerate(objects, 1):
        where = "here" if sid == world.scene_id else describe_scene(world, sid)
        lines.append(f"{i}. {object_name(world, sid, hid)} ({where})")
    lines += ["", "On which of these objects would you try this item? Name up to 3 numbers, most likely first, "
              "or 'none' if no object fits. Think briefly (at most two sentences), then end with one line "
              "'ANSWER: <numbers>'."]
    return "\n".join(lines)


def ask_hints(llm: Any, world: WorldModel, item: str, objects: list[tuple[str, str]],
              per_item: int = 3) -> list[tuple[str, str]] | None:
    """The objects the LLM would try ``item`` on, best first ([] = none fits; None = no usable answer)."""
    if llm is None or not objects:
        return None
    picked = _numbers(llm.complete(hint_prompt(world, item, objects)) or "", len(objects))
    if picked is None:
        _abstain(llm)
        return None
    return [objects[k - 1] for k in picked[:per_item]]


def store_hints(world: WorldModel, item: str, picks: list[tuple[str, str]]) -> int:
    """Each pick as a hypothesis with source LLM: '<scene>/<hotspot> llm_try:<item> = <item>'."""
    n = 0
    for rank, (sid, hid) in enumerate(picks):
        n += world.add_hypothesis(Fact(
            subject=f"{sid}/{hid}", predicate=f"{HINT_PREFIX}{item}", value=item, status=FactStatus.HYPOTHESIS,
            confidence=round(max(0.1, 0.9 - 0.2 * rank), 2), source=Source.LLM, step=world.step,
            evidence=f"step {world.step}: LLM idea {rank + 1} for this item",
        ))
    return n


def hints(world: WorldModel) -> list[Fact]:
    """The LLM's ideas still open (item held), best first (confidence, then oldest)."""
    held = set(world.inventory) - world.viewer_items()
    out = [f for f in world.state.facts.values()
           if f.source == Source.LLM and f.status == FactStatus.HYPOTHESIS and f.predicate.startswith(HINT_PREFIX)
           and f.value in held]
    return sorted(out, key=lambda f: (-f.confidence, f.step))


class HintAsker:
    """When to ask the LLM for an item's targets: once when the item arrives, again when at least
    ``refresh_objects`` new candidate objects were seen since, at most ``max_calls`` times in a run."""

    def __init__(self, llm: Any, max_calls: int = 24, per_item: int = 3, refresh_objects: int = 6,
                 options: dict[str, Any] | None = None) -> None:
        self.llm, self.max_calls, self.per_item, self.refresh = llm, max_calls, per_item, refresh_objects
        self.options = options or {}
        self.calls = 0
        self.asked: dict[str, int] = {}          # item -> number of candidate objects when last asked
        self.log: list[dict[str, Any]] = []      # what was asked and stored, for the step log

    def refresh_now(self, world: WorldModel) -> None:
        if self.llm is None or not world.state.inventory_known:
            return
        viewers = world.viewer_items()
        for item in world.inventory:
            if self.calls >= self.max_calls:
                return
            if item in viewers:
                continue                     # a note / recipe: it opens its own page, no object takes it
            objects = hint_objects(world, item, self.options)
            last = self.asked.get(item)
            if not objects or (last is not None and len(objects) < last + self.refresh):
                continue
            self.calls += 1
            self.asked[item] = len(objects)
            picks = ask_hints(self.llm, world, item, objects, self.per_item)
            if picks is None:
                continue
            stored = store_hints(world, item, picks)
            _, object_name, _ = _names()
            self.log.append({"step": world.step, "item": item, "objects": len(objects), "stored": stored,
                             "picks": [object_name(world, s, h) for s, h in picks]})
