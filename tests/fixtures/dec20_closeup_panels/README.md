# December 20 B2 foreground panels

These full-size JPEGs come from `live_phone_b2-20261220-134013`. The original PNG digests, Qwen replies, hotspot boxes, inventory and relevant step records are in `cases.json`. The test replays saved model replies against the original screenshot geometry.

| Observation | Replay retains | Replay rejects |
| --- | --- | --- |
| `obs_0022` | Golden mask, Back, inventory | Wooden chest and inventory icon as world targets |
| `obs_0047` | Spider web, Back, inventory | Wooden chest, cabinet, shelf, table and door behind the panel |
| `obs_0048` | In-panel area labeled wooden door, Back, inventory | Inventory key as a world target |
| `obs_0023` | Room overview, including chest and mask | No panel exclusions |
| `obs_0054` | Full-screen sliding-block recognition | No panel exclusions |

Step 31 tapped the chest at (1927, 708) from `obs_0022`. The next screenshot shows the room again. The log records no message or item gain, and no tap landed on the golden mask during that visit. Step 60 selected the broom at (751, 993) and tapped the web at (1170, 462). The next screenshot shows the web gone and a key on the panel. At step 61 the same in-panel point was tapped again, the item inventory changed, and the room returned. The recorded model never boxed the visible world key in `obs_0048`; it boxed the inventory key. The replay keeps that distinction.

Tests use synthetic rims for different dimensions, incomplete boundaries, large in-panel controls and a collectible whose box straddles the rim. Recorded shots show one emulator layout. Detection across other layouts and foreground grounding accuracy require device inference.
