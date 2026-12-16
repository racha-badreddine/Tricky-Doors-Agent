# Close-up sweep: grid cells and coverage

Issue #89. Owner: Member 3 (exploration). Consumer: Member 4 (the sweep skill and its router wiring).

In the 15 December phone test the keys the agent needed were visible but never detected, so exploration had nothing to tap. A **sweep** taps the centres of a coarse grid over a close-up once the detected objects are used up. This module (`exploration/sweep.py`) answers which cells to tap, in which order, and what counts as covered. It is made of pure functions of the world model. It changes no behaviour by itself: nothing calls it until the sweep skill exists.

## API

```python
from tricky_doors.exploration.sweep import (
    Cell, game_area, is_closeup, sweep_cells, sweep_grid, sweep_remaining, untried_objects,
)

cells: list[Cell] = sweep_cells(world, scene_id, options=None, tapped_points=(), inventory_points=(), screen=None)
left: int         = sweep_remaining(world, scene_id, options=None, tapped_points=(), inventory_points=(), screen=None)
all_: list[Cell]  = sweep_grid(...)       # same arguments: every cell with its status, for logs and debugging
```

| Argument | Meaning |
|---|---|
| `scene_id` | The close-up. Read from the world model, so it also works for a scene that is not on screen. |
| `options` | Overrides of the options below (explore's HUD and box options are accepted too). |
| `tapped_points` | Pixels the skill has already tapped **by coordinate** in this scene. See "Coordinate taps". |
| `inventory_points` | `xy` of the inventory items (`Observation.inventory`); their surroundings are masked. |
| `screen` | `(width, height)` of the frame when the caller knows it. Otherwise it is estimated. |

| `Cell` field | Meaning |
|---|---|
| `xy` | Where to tap, in pixels of the full screenshot. |
| `bbox` | The cell's area. |
| `row`, `col` | Position in the grid (`pass_no == 2`: in the shifted grid). |
| `pass_no` | 1 = the grid, 2 = the grid shifted by half a cell (see `sweep_passes`). |
| `status` | `open`, `masked`, `covered` or `detected`. `sweep_cells` returns only `open` cells. |
| `reason` | Why, e.g. `HUD 'menu'`, `inside tried 'pen'`, `tap near (1060, 354)`, `untried object 'lamp'`. |

Other helpers:

- `is_closeup(world, scene_id)`: the scene has a back control (`scoring.is_back`), so it is a close-up or a board and not a room overview.
- `untried_objects(world, scene_id, options=None)`: the detected objects explore would still tap, **back controls left out**. Explore's own `untried` list keeps the back control until it is tapped, so it is never empty in a close-up. "The detected objects are used up" means this list is empty.
- `game_area(world, scene_id, options=None, screen=None)`: the area the grid covers, or `None`.

All functions are read-only on the world and never call an LLM, so they are safe inside `can_run`.

## Which cells

**Game area.** `Observation` carries no screen size, so the area is estimated from the hotspots on screen: the screen is `boxes.screen_estimate` (needs `screen_min_controls` HUD controls), and the bottom HUD row is cut off (`hud.strip_top`). The area runs from `(0, 0)` to `(width, top of the HUD row)`, or to the screen's bottom edge when no row is found. **If the screen cannot be estimated and no `screen` is given, there are no cells and the sweep stays off**, so it never taps blind. A landscape area uses `sweep_grid` as (columns, rows); a portrait one swaps them.

**Masked** (never tapped): the cell's centre lies in

- a HUD control (menu, hint, back, currency, "+", blocked words) or a hotspot that is HUD by position (`hud.hud_hits`), grown by `sweep_mask_margin` px;
- `sweep_inventory_half` px around an inventory point;
- a fixed fraction of the screen (`sweep_fixed_masks`), by default the currency corner, in case perception missed it.

On the phone the inventory icons sit in the bottom row, mostly below the top edge of the cut-off row; pass `inventory_points` to mask any that reach higher (a finer grid can put a centre there).

**Covered** (already tried): the centre lies in a hotspot box that was tried (also under an earlier id: `spatial`, and a hotspot that is gone keeps its last box), or near a point in `tapped_points` (within `sweep_point_radius` of a cell, per axis). A tried box larger than `sweep_cover_max_cells` cells, such as a whole desk, was tapped at its centre only. It therefore covers just the cell that holds its centre. Otherwise one big box would hide the rest of the grid.

**Detected**: the centre lies in a detected object that is still untried. That is explore's job.

**Order.** From the centre of the game area outward (objects sit in the middle more often than at the edges), ties by row, then column. The result is deterministic.

## Passes and time

`sweep_passes: 2` adds a second grid after the whole first pass. Its centres are the interior corners of the first grid, so it is the first grid shifted by half a cell in both directions. It uses the same masks and coverage rules. A first-pass tap at a cell centre does not cover a second-pass cell, because the distance is half a cell. Use it when a small object may sit between first-pass centres.

Taps per pass, at most (masked, covered and detected cells are fewer), and the phone time at about 3–5 s per tap with the pixel-diff verifier:

| Grid | Pass 1 | Pass 2 | Pass 1 | Pass 2 | Both |
|---|---|---|---|---|---|
| 6 x 4 (default) | 24 taps | 15 taps | 72–120 s | 45–75 s | 117–195 s |
| 8 x 5 | 40 taps | 28 taps | 120–200 s | 84–140 s | 204–340 s |

Pass 1 is `columns x rows` taps and pass 2 is `(columns - 1) x (rows - 1)`. Without the verifier (about 50 s per tap) 24 taps would take 20 minutes, which is why the sweep only pays off with it. A sweep stops as soon as a tap changes something, so a found object costs less than the full count: in `sweep_closeup` the key is the 15th cell.

## Options

Defaults are in `sweep.SWEEP_DEFAULTS`. They are **not** in `configs/default.yaml`, because every block under `skills:` enables a skill and no `sweep` skill exists yet. When the skill is added, give it a block like this (the values are the defaults):

```yaml
skills:
  sweep:
    sweep_grid: [6, 4]          # columns, rows of a landscape area
    sweep_passes: 1             # 2 = add the half-cell-shifted grid
    sweep_mask_margin: 12       # px around HUD controls
    sweep_inventory_half: 60    # px around inventory points
    sweep_cover_max_cells: 2.0  # a tried box above this many cells covers only its centre cell
    sweep_point_radius: 0.25    # a tapped point covers a cell centre within this share of a cell
    sweep_fixed_masks: [[0.88, 0.0, 1.0, 0.09]]    # fractions of the screen: x1, y1, x2, y2
```

## Suggestions for the skill (Member 4)

**Eligibility.** The scene is a close-up, the detected objects are used up, and cells remain:

```python
def can_run(self, world, goal):
    here = world.scene_id or ""
    return (is_closeup(world, here) and not untried_objects(world, here, self.opts)
            and sweep_remaining(world, here, self.opts, self.tapped.get(here, ())) > 0)

def propose(self, world, goal):
    cell = sweep_cells(world, here, self.opts, self.tapped.get(here, ()))[0]
    # remember cell.xy in self.tapped[here]; Action(kind=ActionKind.TAP, xy=cell.xy)
```

Pass `inventory_points` (the `xy` of `Observation.inventory`) when the skill has the last observation.

**Router order.** Put the sweep before `explore` in `router.skill_priority`, and set `skills.explore.unproductive_wait_untried: true` together with the leave-unproductive rule (PR #88). The order inside a close-up is then: detected objects, sweep, exit.

1. While detected objects are untried, the sweep is not eligible and explore taps them. The leave rule does not fire, because `unproductive_wait_untried` holds it back while anything detected is untried.
2. When they are used up, the sweep becomes eligible and, being earlier in the priority, runs.
3. When no cell is left, the sweep is no longer eligible. Explore runs again, and the count of taps without progress is far above `unproductive_taps`, so it taps back.

Without `unproductive_wait_untried`, explore leaves after `unproductive_taps` empty taps even with detected objects untried, and a sweep that waits for the detected objects to be used up never runs in that screen. Also stop sweeping once something changed (an item was gained, the scene changed), so that the next step is chosen from fresh perception.

**Coordinate taps.** `WorldModel` records a tap by coordinate with target `"-"` and no position (`Attempt` has no `xy`), so the skill has to keep its own list of tapped points per scene and pass it as `tapped_points`. If the points should live in memory, M2 could add an optional `xy` field to `Attempt` (an additive change).

**STUCK.** A sweep is many taps without new information. With `run.stuck_after: 12` a sweep of 15 taps triggered the STUCK event, and its recovery switched to `explore` for some steps in the middle of the sweep (`sweep_closeup`: 8 explore steps instead of 5; the key was still found). The skill or the wiring should deal with it, for example by counting the sweep's taps as activity or by raising `stuck_after` for the sweep.

## Unrecognised puzzle screens

`puzzle_screen.unrecognized_puzzle(world, scene_id, options=None, screen=None)` is True for a close-up with
no reported puzzle whose dominant boxes say puzzle / mechanism / board / panel
(`unrecognized_puzzle_words`; `unrecognized_puzzle_not_words`, "piece", excludes things lying around).
There is no solver for such a screen, so `sweep_cells` returns nothing and explore taps back as soon as no
detected object is untried (no grace).

## Likely exits (for "sweep before exits")

`exploration/exits.py` (issue #105) answers whether a tap on a box is likely to leave the screen:

```python
from tricky_doors.exploration.exits import exit_likelihood, likely_exit

p: float = exit_likelihood(world, scene_id, hotspot, options=None, screen=None)   # 0..1
b: bool  = likely_exit(world, scene_id, hotspot, options=None, screen=None)       # p >= exit_threshold
```

The value is the strongest signal that applies:

| Signal | Value | Option |
|---|---|---|
| back control, or a box that already moved us | 1.0 | |
| kind `door` | 0.8 | `exit_door_likelihood` |
| close-up only: at least 8% of the screen, or half of the objects' area and at least 4% | 0.7 | `exit_big_likelihood`, `exit_big_share`, `exit_dominant_share`, `exit_dominant_min_share` |
| label word: lock, board, panel, puzzle... | 0.6 | `exit_word_likelihood`, `exit_words` |

A box with a pickup word (key, map...) never counts as the big exit. Without a screen size (no `screen`
and fewer than `screen_min_controls` HUD controls) the size signal is off.

Suggested use in `SweepSkill`, in place of the area test of `_small_untried` (`exit_like_share`):

```python
def _small_untried(self, world, here):
    return [h for h in untried_objects(world, here, self.opts)
            if not likely_exit(world, here, h, self.opts, screen=self._size())]
```

On the 16 Dec barrel close-up (`obs_0007`) the barrel is a likely exit; the small things of the table
close-up (`obs_0001`) are not. `options` are explore's options, so pass the `exit_*` keys there.

## Limits

- Cells depend on the estimated screen: with unstable boxes the cell centres move by a few pixels from frame to frame (the status of each cell stays the same).
- A key smaller than a cell, away from every centre, is missed in pass 1; `sweep_passes: 2` helps, an object that is narrower still can be missed by both.
- A tap on a cell centre that hits a HUD control's unmasked edge or a decorative element does nothing. The sweep cannot tell.
- The fixed currency mask is scaled from the World 01 label fixtures (`fixtures/labels/world01`, 1600 x 720). It is HUD layout, not level knowledge, and is a safety net for a missed currency control.

## Simulator

`undetected: true` on a scenario hotspot makes it react to taps like any other but never appear in the frame (an object perception missed). `scenarios/sweep_closeup.yaml` is a 2340 x 1080 desk close-up with three empty objects, a real HUD row, and a key that is only found by tapping at its place, bottom right.
