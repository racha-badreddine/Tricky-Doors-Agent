# World 01 screenshot fixtures (#40)

50 original 1600 x 720 JPEGs from 55 reviewed screenshots, across 21 scene IDs
and four puzzle types. World 01 is a local identifier. The living room has
36 images, and the kitchen has 14, including the water-supply puzzle under the sink.
The screenshot manifest records all five exclusions and their selected counterparts.

| Scene ID | Images |
| --- | ---: |
| `world01_kitchen_microwave` | 2 |
| `world01_kitchen_microwave_dial_clue` | 1 |
| `world01_kitchen_microwave_keypad` | 1 |
| `world01_kitchen_overview` | 2 |
| `world01_kitchen_refrigerator` | 3 |
| `world01_kitchen_table_cups` | 1 |
| `world01_kitchen_under_sink` | 3 |
| `world01_kitchen_under_sink_water_supply` | 1 |
| `world01_living_room_aquarium` | 2 |
| `world01_living_room_chessboard` | 3 |
| `world01_living_room_colored_chip_board` | 2 |
| `world01_living_room_door_lock` | 2 |
| `world01_living_room_fireplace` | 5 |
| `world01_living_room_fuse_panel` | 4 |
| `world01_living_room_overview` | 7 |
| `world01_living_room_rug_corner` | 1 |
| `world01_living_room_sofa_box` | 1 |
| `world01_living_room_sofa_pillows` | 2 |
| `world01_living_room_wall_picture` | 1 |
| `world01_living_room_window` | 1 |
| `world01_living_room_window_box` | 5 |

| Puzzle kind | Images |
| --- | ---: |
| `color_chip_placement` | 2 |
| `microwave_keypad` | 1 |
| `pipe_rotation` | 1 |
| `queens` | 3 |
| None | 43 |

Each image has a matching JSON under this directory with the same relative name.
The water-supply puzzle is nested under `kitchen/under_sink/water_supply/`
and has a separate scene ID from the under-sink close-up.
A scene is one recognizable view. Room overviews, close-ups, and puzzle boards
have distinct IDs. State changes and overlays retain the underlying scene ID.
Puzzle kinds describe the visible mechanics. Inventory IDs are descriptive.
The fixture JSON adds four annotation layers and coverage metadata alongside the legacy fields.

| Field | Meaning |
| --- | --- |
| `objects` | Visible geometry in original pixels. Child objects can link to a `parent_id`. Puzzle cells can use zero-based `row`, `col` or `slot_index`. |
| `inventory_detections` | One box per visible icon, indexed from the left. An unknown identity uses `item_id: null` and `appearance`. Stacked chips can have a `count`. |
| `ui_elements` | Fixed controls, regions and indicators, tagged by their HUD, foreground or background layer. Control `state` is unknown unless visually supportable. |
| `interaction_targets` | References to annotated targets. A `candidate` is a hypothesis. A `confirmed` target needs recorded tap coordinates, before/after images and an observed result. |
| `coverage` | A status per layer and review notes. A frame is complete only when all four layers are complete within the defined visual scope. |

The visual scope is the visible main view, recognizable puzzle parts and room
targets, inventory icons and fixed HUD controls. It excludes incidental decor,
the hidden parts of partially visible objects, and controls with an uncertain
identity. `partial` flags missing or uncertain details, `occluded` flags an
unavailable layer, and `not_reviewed` is available for future fixtures.
`visibility: partial` boxes only the visible extent. Bounding boxes use the
original [x1, y1, x2, y2] pixel coordinates with exclusive right and bottom
edges. Chess cells are axis-aligned bounds of perspective grid squares and may
overlap adjacent bounds. The two full-size chessboards and the microwave keypad
have cell coordinates. Puzzle instructions never include boxes for completely
covered components.

The original `hotspots` and `inventory` values remain for compatibility. Use
the new layers for coverage work. The images alone do not provide tap evidence
for confirmed hotspots. Candidate coverage is separate from tested behavior.
Filenames describe visible states. Optional fixture-only `view_state` notes a
visible variant such as an open reward compartment without implying a solved puzzle.

The current set has 447 object boxes, 157 inventory detections, 324 UI elements,
423 candidate targets, and no confirmed targets. 9 frames are complete within
the visual scope above; 41 have at least one partial or occluded layer.

Manual review:

- All 50 visit IDs are null because the archive does not identify visits.
- Identify the blue item in `kitchen/microwave/door_open_turntable_visible.json`
  and `kitchen/refrigerator/freezer_open_empty_tray.json`.
- Identify the single item in `living_room/fuse_panel/cover_open_unknown_item.json`.
- Field-level notes flag the dark room, overlays and the four puzzle frames
  where the inventory is hidden.
- Confirm the original device and official level metadata if available.

Run with Pillow from the existing vision extra:

```sh
python scripts/validate_screenshot_fixtures.py
python scripts/render_screenshot_review.py
python -m unittest discover -s tests/perception -p test_screenshot_fixtures.py
```
