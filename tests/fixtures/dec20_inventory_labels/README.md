# December 20 B2 inventory labeling

These JPEGs retain the original resolution of three frames from `live_phone_b2-20261220-134013`. `cases.json` preserves the original PNG digests, inventory identities and label telemetry.

- `obs_0039` and `obs_0049` each show a one-crop label call with 176 input tokens, 72 image tokens and eight output tokens. Both end in `JSONDecodeError` with `output_limit_reached: false`. The archive saved scene replies but omitted the inventory reply text. Parser tests use controlled malformed, empty, plain-text and valid JSON replies.
- `obs_0060` shows the actual “Key with balls” tooltip above the first of two occupied slots. The CPU test can OCR the original pixels when English Tesseract data is installed, then verify that only the selected item receives the label. No VLM inference or automated selection is performed.
