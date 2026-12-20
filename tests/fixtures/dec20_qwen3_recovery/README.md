# December 20 B2 Qwen3-VL scene recovery

These are full-resolution JPEGs of frames from `live_phone_b2-20261220-134013`. `cases.json` preserves the original PNG SHA-256 digests, unedited scene response text and observed telemetry. The run used Qwen3-VL-4B-Instruct revision `ebb281ec70b05090aa6165b016eac8ec08e71b17` and client commit `bff30b0`. The fixture replays the model's recorded output and measures call counts by stubbing generation.

| Record | Step | Recorded scene output tokens | Perception (s) | Recorded outcome | Scene calls in CPU replay |
| --- | ---: | --- | ---: | --- | ---: |
| `failed_0000` | 13 | 33 → 1,152 | 59.562 | Truncated retry | 2 |
| `failed_0001` | 13 | 33 → 1,152 | 58.907 | Truncated retry | 2 |
| `failed_0002` | 17 | 33 → 859 | 44.672 | Valid 18-row retry rejected | 2 |
| `failed_0003` | 25 | 32 → 1,152 | 58.453 | Truncated retry | 2 |
| `failed_0004` | 111 | 32 → 1,000 | 51.563 | Valid 21-row retry rejected | 2 |
| `obs_0009` | 13 | 33 → 673 | 36.687 | Success after two failed observations | 2 |
| `obs_0032` | 43 | 756 → 666 | 72.015 | Valid 16-row first reply rejected, retry succeeded | 1 |

Each of the three truncated retries has 25 complete coordinate arrays, 11 distinct coordinate arrays and 24 fully closed box records. The final record stops before the closing brace. The error is “Expecting ',' delimiter” at line 126. The first generation in each failed observation returned an empty array.

At step 13, the recorded perception operation took 164.281 s. It used six scene generations across two failed observations and `obs_0009`. The first failed observation now returns ten world boxes with its original two scene replies in CPU replay. At step 43 the original telemetry also includes a separate inventory-label call. The scene replay isolates the two recorded scene replies and accepts the first.

The CPU replay verifies that current HUD masking gives the initial and retry generation the same masked frame at the original coordinates. The saved replies came from the earlier run. They establish parser behavior and call control, while current checkpoint output, localization accuracy and GPU latency require live validation.
