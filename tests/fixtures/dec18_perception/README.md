# December 18 B2 perception replay

These full-resolution JPEG fixtures come from `live_phone_b2-20261218-223838` in `runs18_12.zip`. The recorded client was `194f8d7` and the server reported Qwen3-VL-4B-Instruct. `cases.json` contains the original PNG digests, the original generation text and token counts, and the observed timing and box counts. The original PNGs are preserved in the external dataset. This replay is separate from the existing World 01 and earlier phone benchmarks.

## Step 27

In `obs_0010`, “Key with balls” is displayed by the inventory slot and the icon occupies approximately `[696, 899, 820, 1026]`. A separate object is hanging from the fireplace hook. Its identity and whether it is pickable are unverified. The model's normalized “key with balls” box `[290, 60, 709, 790]` correctly maps to `[678, 64, 1660, 854]` and almost exactly covers the foreground frame. The logged tap `[1169, 459]` is the center of that box.

Step 27 gained no item, reported no change, and had clear early and stable OCR samples. `obs_0011` still shows the named inventory key and repeats the same oversized grounding. Step 28 backs out. The subsequent hook and cauldron OCR came at step 30 after a different action in the overview. It does not establish a prerequisite for the step 27 target. The lock OCR at step 33 describes four keyholes. Step 34 uses the earlier inventory key on the lock. `obs_0015` shows the inventory slot empty and a key in the lock, consistent with the recorded item loss.

Step 54 provides a useful counterexample. The foreground-sized mask box in `obs_0030` led to a verified item gain. A blanket ban on foreground-sized collectibles would break that case. In `obs_0032` the model again proposed a foreground-sized mask, this time as a small object. The replay checks the narrower rule.

## Room outputs

| Observation | Historical result | Server time |
| --- | --- | ---: |
| `0002` | First response cut off at 1,536 tokens; retry yielded five world boxes | 112.457 s |
| `0004` | First response cut off at 1,536 tokens; retry returned five HUD proposals and zero usable world boxes | 105.580 s |
| `0006` / `0007` / `0008` | One inventory-key proposal per response; the HUD guard correctly removed it, leaving only names for room objects | 17.511 / 14.376 / 14.309 s |
| `0013` | First response cut off at 1,536 tokens; retry yielded nine world boxes | 123.656 s |
| `0033` | Named room objects and an actually empty actionable array | 30.107 s |

The original prompt placed actionable boxes near the end, after the sections where these three responses were truncated. Replaying those strings still requires the recorded retry. PR #115's boxes-first output and prefix recovery require a new model generation to measure their effect on these images. The tests replay the historical outputs and stub additional crop or named-grounding responses. They do not measure GPU latency, new grounding recall, or device pickup success.
