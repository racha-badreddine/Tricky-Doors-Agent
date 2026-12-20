# December 18 inventory review replays

These JPEGs are full-resolution copies of the original phone screenshots in `runs18_12.zip`. The case metadata records the original PNG digests, observed inventory positions and ID suffixes, actions, OCR attribution, and quick-frame counts. The replay uses the logged before and settled observations. The two original quick screenshots were not saved separately, so recomputed block counts can differ from the log.

| Run | Steps | Evidence |
| --- | --- | --- |
| `live_phone_b1-20261218-143536` | 9, 11, 13, 20, 22, 24, 26 | One selected/deselected icon at `(751, 993)` alternates between `_0001` and `_0002`. The world count is six and the strip changes 12–15 blocks. Step 11 has no OCR reply. Steps 20 and 24 provide a likely fresh failure reply. |
| `live_phone_b1-20261218-143536` | 18 | The key with monograms fills a new second slot. The recorded quick check sees 218 world blocks and four inventory blocks. |
| `live_phone_b1-20261218-150429` | 9, 10, 26 | Step 9 fills the first slot. Step 10 changes the first icon while OCR attribution is uncertain. Step 26 changes 11 inventory blocks and reports “Some other item is needed.” |
| `live_phone_b2-20261218-223838` | 34, 38 | The key with balls is consumed at step 34 with four inventory blocks and zero world blocks. A later pickup at step 38 fills the first slot with a visually distinct broom. |

The same-action reward test combines the recorded consumption and later reward observations to exercise that corner case. The source recording does not show them occurring in one action. Semantic names supplied to the replay are controlled test data. No new OCR engine, Qwen inference, or physical interaction runs in the replay.
