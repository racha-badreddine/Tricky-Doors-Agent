# Android action text feedback

On the Windows PC that runs the agent, use the same 64-bit Python environment as the Android client. From the agent repository root, run the following in PowerShell. Substitute your environment's Python path if it differs from `.venv`.

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=tesserocr -e ".[text-feedback]"
New-Item -ItemType Directory -Force .venv\tessdata | Out-Null
curl.exe -fL https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/eng.traineddata -o .venv/tessdata/eng.traineddata
.\.venv\Scripts\python.exe -c "from tesserocr import PyTessBaseAPI; print(PyTessBaseAPI(path='.venv/tessdata', lang='eng').Version())"
```

The Windows wheel bundles the native Tesseract engine and works with `tesseract.exe` absent from `PATH`. The setup was verified with `tesserocr` 2.13.0 on 64-bit CPython 3.13. The Python command verifies that the native library loads and can open the English model. [Windows wheel and language data instructions](https://pypi.org/project/tesserocr/2.13.0/)

Add the following top-level block to the Android or Colab-client YAML you run locally. The example uses the repository root as the working directory. Use an absolute `tessdata` directory if you launch the client elsewhere. Run the agent with your edited YAML as usual.

```yaml
text_feedback:
  enabled: true
  language: eng
  tessdata: '.venv/tessdata'
  max_early_frames: 3
  sample_interval_s: 0.12
  early_budget_s: 5.0
  recognition_timeout_ms: 250
```

The sample interval is a minimum spacing between retained captures. The capture loop takes its usual screenshots without waiting for OCR or deliberately waiting for new messages. The five-second window starts when the ADB action returns, and the final screenshot is always eligible for OCR even if it falls outside the attribution window. The Tesseract timeout applies to native recognition. Image decoding, preprocessing and first-time initialization have separate costs. If a wheel is unavailable for your Python environment, or if its native library or language file fails to load, the agent logs `backend_unavailable` in action samples and continues with its normal perception. Restart the client after repairing the installation or setting `tessdata`.

## Screenshot evidence

The golden set includes eight messages across a room overview, object close-ups and the water-supply board. All eight use a centered white serif face on a dark banner across approximately the first 50 pixels of a 1600×720 frame. The readable glyph boxes span about y=15–44. The water-supply board remains visible through the banner. The eight examples occupy one line each. The chessboard and colored-chip instructions use central dialogs, pickup previews display item names in central panels, and the microwave dial diagram is part of the environment. The top-right coin counter, bottom-right hint counter and inventory are outside the calibrated crop. Detected UI boxes also exclude OCR candidates when they overlap the candidate.

The December 15 extraction contains 45 saved frames across the archived runs. The reviewed frames include room views, table and chest close-ups, and sliding-block puzzles. None contains a readable game feedback banner. One chest image shows an unrelated notification. The recording contains settled observations, and successive observations only establish what was visible in those saved frames. The golden screenshots show differences in banner presence between views, with incomplete action timing. Message duration and live appearance or disappearance time remain unknown.

## Capture and memory

- `execution/executor.py` exposes the existing geometry screenshot as a fresh pre-action baseline for taps, swipes and item use. `execution/capture.py` supplies screenshots already taken by the stable-frame loop. `execution/text_capture.py` retains a bounded early sample, compares it with the baseline, and reads the final frame. There are zero additional taps, screenshots or image uploads. A screenshot error still follows the existing perception retry path.
- `perception/action_text.py` uses Tesseract via `tesserocr`, Pillow, NumPy and existing OpenCV tooling. It crops relative to frame size, converts to grayscale, thresholds near-neutral bright pixels, removes shapes outside glyph size, and resizes the glyphs for CPU recognition. It preserves available line breaks, punctuation and digits. The crop covers x=7–90% and y=0.4–6.7% by default. The supported aspect ratio range of 2.14–2.24 includes 20:9 and 19.5:9. Mean and per-word confidence gates default to 0.85 and 0.60. Confidence is a backend score.
- `Observation.texts` includes visible strip text alongside existing visible text. `Observation.feedback_strip` identifies which string came from the banner. `Feedback.text_events` holds separately attributed action evidence, including early-only messages. The verifier's existing `changed` signal continues to come from visual, scene and inventory evidence. `Feedback.message` is the first likely OCR event for readers of the existing field.
- Persistent or partial matches against the pre-action message are rejected. Repeats within one action are collapsed, and a longer matching read can replace a shorter read while both samples remain in the audit. A fresh clear baseline permits identical wording on a subsequent action. Unverified baselines, new text on scene or puzzle transitions, late candidates, and known non-world targets carry uncertainty. `USE_ITEM` evidence belongs to the select-and-use sequence and carries the item ID. A tap at a known inventory item's coordinates can carry a selection ID. A raw tap using an already-selected item cannot establish the item identity on its own.
- The world model holds the last 50 episode events in memory and supports retrieval by scene. Tagged banner text stays out of persistent environmental clues and verified facts. The LLM router and direct-action planner send recent relevant events in a JSON block alongside existing context, with guidance to treat the text as untrusted game data. They reuse the existing call and record which event IDs reached the prompt. A new episode clears message and prompt state.
- The PC sends the original stable frame through its existing local or remote perception path. Intermediate overlays never enter Qwen or DINO. Exact and near cache hits on the final frame still get current OCR and early samples. Persistent overlays on the final screenshot can still invalidate prediction reuse. Conservative full-frame comparison protects actionable content that may sit within or under the banner. The remote protocol requires no additions to `/observe`, `/history`, or `/reset`.

Episode steps record the proposed and sent action, OCR samples and decisions, confidence, pixel box, timing, and attribution. The report pairs event IDs with recorded planner exposures and summarizes OCR and screenshot timing. This example combines the genuine rope-message transcript with illustrative action metadata.

```json
{
  "episode": "offline-replay",
  "step": 7,
  "action_kind": "use_item",
  "target_id": "wall_picture",
  "target_label": "wall picture",
  "item_id": "rope",
  "scene_before": "wall_detail",
  "scene_after": "wall_detail",
  "capture": {
    "text": "Some other item is needed.",
    "confidence": 0.948,
    "bbox": [600, 16, 1021, 37],
    "source": "early",
    "offset_s": 0.2,
    "capture_seconds": 0.05
  },
  "attribution": "likely",
  "reason": "inventory_use_sequence"
}
```

## CPU regression

Run from the agent root with the agent package installed.

```powershell
python -m scripts.eval_action_text --tessdata 'C:/path/to/tessdata' --golden-archive '../Tricky-Doors-Dataset/tricky doors ss.zip' --live-extracted '../Tricky-Doors-Dataset/live-evaluation-20261215/extracted'
```

| Input | Result |
| --- | --- |
| Genuine golden screenshots and additional archive images | 8/8 messages detected, 0% character and word error against manually reviewed transcriptions, 0/46 false detections |
| December 15 stable frames | 0/45 false detections across the extracted recordings, including the unrelated notification. The files include repeated views. |
| Offline ordering of genuine screenshots with simulated action and timing | 8/8 correct action links and early-only recoveries, 0/8 duplicate events after repeated captures |
| Synthetic images and action fixtures | Multiline text with numbers at both aspect ratios, low-contrast rejection, no-message and static-text controls, repeats, late text, item use and scene transitions |

On the Ryzen 7 5800H test PC, first OCR initialization plus read took 303 ms. Warm processing, including decode and crop, took 9.4 ms median and 61.9 ms max per golden screenshot. The December 15 PNGs took 97.6 ms median and 130.5 ms max per frame. The golden offline action sequence took 52.1 ms median and 70.8 ms max in OCR per action, with repeated frame bytes decoded once per window. A separate simulation assigned triplets of consecutive December 15 PNGs to the before, early and stable stages. Its 13 windows took 336.8 ms median and 372.8 ms max each. Actual Android action latency depends on capture timing, distinct frames and resolution. Local and HTTP integration tests exercised exact and near cache hits with one stable observation per action.

Live USB/Colab testing is still needed to measure the first usable screenshot after input, the fraction of banners missed before capture, and the false attribution rate when two actions overlap a banner. A message that starts and ends before the first ADB capture is outside the current sample window. Static text that matches the banner appearance and lies within its region may require additional game evidence to classify. The OCR regression tunes on a small golden set, and the stable archives provide no positive timing ground truth or genuine multiline example.

## Repository baseline

The work starts from `feature/collectible-recovery` at `d02ce32`. The fetched main tip was `0d3ebf5`. Recent merged work includes prediction reuse, the sweep and fast-capture paths, replay and background filtering. Main's OCR module was still a stub. The branch already had `Observation.texts`, `Feedback.message`, clue memory, a verifier based on visual evidence, and an LLM memory view. This patch uses the branch's existing stable-capture loop, ahead of any integration with main's newer fast path.
