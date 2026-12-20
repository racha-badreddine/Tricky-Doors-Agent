# Pickup retries, breadth first, blind screens

Issue #114 (18 Dec phone runs). Code: `exploration/breadth.py`, `scoring.pickup_retry_index` / `pickup_retry_point`,
`unproductive._count`, `explore_skill.propose`. Options under `skills.explore` in `configs/default.yaml`.

## Pickup retry

A tap on an object that earns `pickup_bonus` (key, coin, note ...) that ends "no change" may have missed it:
perception boxes are loose and the real object sits off the box centre (a key in a fireplace close-up).

* The object stays untried for up to `pickup_retries` (2) more taps, at `pickup_offsets`
  (`[[-0.25, -0.25], [0.25, 0.25]]`: shares of the box width / height from its centre, clamped to +-0.45).
* The retry action is `Action(kind=TAP, target=<id>, xy=<point>)`: the executor taps `xy`, memory records
  the attempt on the object and keeps the point.
* M2's tried-places count treats a tap near the centre as "tried" for that place. The exploration side does
  not rely on it: `pickup_retry_index` counts the object's attempts (`object_attempts`, so duplicate boxes
  and re-id'd ids too) and `untried`, `hotspot_score` and `leave_target` honour a pending retry.
* A tap that changed something or gave a message is not retried. Retries are not counted again by the
  unproductive rule (`unproductive._count`) or the breadth rule.
* No retry for a box whose centre lies in a box named as a lock (`pickup_retry_lock_words`), and at most
  `pickup_retries_per_visit` (2) retries in one visit of a scene (#139: four keyholes read as keys took 12 taps).
* `pickup_retries: 0` turns it off.

## Breadth first (`room_breadth_first`, default on)

The 18 Dec problem was depth (table -> paper -> chest), not the first close-up, which may hold the key. So in
the default mode (`breadth_mode: depth`) a close-up entered from a room has no tap limit, but a close-up
entered from another close-up (second level, first visit) is left at once while the room still has objects
never tapped, and the way out goes on up to the room. Once every object of the room was tapped the rule is off.

* `breadth_mode: taps` is the other variant: every first-visit close-up is left after `breadth_closeup_taps`
  (3) taps. Measured, it fixed the chain but made `unproductive_late_key` (live config) 12 -> 42 steps, since
  the key sat in the first close-up; depth mode makes it 14.
* Room = a scene with objects and no back control; the excursion is the run of attempts since the last one
  made in a room.
* Steps back, sweep taps and pickup retries do not count (taps mode).
* Not limited: a puzzle screen (recognised or not), a pending pickup retry, a revealed (novel) object not
  tried yet, an excursion that gave an item, and the second visit of a close-up.
* The frontier walks back into half-seen close-ups later.

## Blind screens (#113)

`tests/exploration/test_blind_screens.py` pins how the rules answer on a room with no objects and a close-up
with only back and the HUD. No rule fights the sweep: the unproductive and breadth rules count plain taps
only, need a back control, and the sweep has its own budget. Known: in a close-up whose objects are all
tapped the sweep (M4) runs before explore goes back, also on a first visit.

## Simulator

`hit: [x1, y1, x2, y2]` on a hotspot (inside its `bbox`): the tap only works there. Scenarios `pickup_offset`,
`breadth_room`, `blind_screens`.
