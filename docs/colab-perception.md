# Running perception on a Colab GPU

Use this when the PC the phone is plugged into has no GPU big enough for Qwen2.5-VL + Grounding DINO (about 9–10 GB of
GPU memory in float16). The phone, adb, the agent loop, step mode and the run recorder stay on the PC; only screenshots
go to Colab, and `Observation`s come back.

```
PC: phone <-adb-> agent --screenshot--> HTTPS tunnel --> Colab T4: perception server
                        <--Observation--              <--
```

## Steps

1. Open [notebooks/colab_perception_server.ipynb](../notebooks/colab_perception_server.ipynb) in Colab (File → Upload notebook, or open it from
   GitHub), select **Runtime → Change runtime type → T4 GPU**, run cells 1–6. Cell 5 prints a **URL** and a **TOKEN**.
2. On the PC, in PowerShell in the repo folder:
   ```powershell
   $env:TD_PERCEPTION_TOKEN = "<TOKEN>"
   python -m tricky_doors.perception.remote health --url <URL>      # must print "status": "ok"
   ```
3. In `configs/colab_perception.yaml` set `url:` to the URL and `device.options.package:` to the game's package
   (`adb shell pm list packages | findstr /i door`). Do not put the token in the file.
4. Run the agent as usual, e.g. `tricky-doors --config configs/colab_perception.yaml --run --step --judge`.

The local PC only needs `pip install -e ".[dev,vision]"` and adb; no PyTorch or models.
The notebook defaults to `main`. Set its `BRANCH` to the branch you intend to run on the GPU, then start the server
from that checkout. Use matching client and server revisions to get both hotspot history and perception telemetry.

## What to know

* **Each run starts fresh**. The first screenshot of a run resets the server's room and item identities,
  uploaded hotspot history, prediction cache, and hybrid scene references (`reset_on_start`).
  The models stay loaded. Restarting the server (cell 4) reloads them.
* **Same object, same id**: before each screenshot the agent sends the world model's recent hotspot boxes
  (`POST /history`, a few KB, only when they changed). The server's perceiver matches new detections against them, so an
  object keeps its hotspot id from frame to frame (`perception/memory_history.py`; turn off with
  `memory.feed_perception: false`). The server must run code that has this endpoint: after pulling, restart it
  (cell 4). An older server answers 404, and the agent logs one warning and continues without memory-backed association.
* **Speed**: every step adds an upload of the screenshot (a few MB) on top of the model time. The server reports its own
  model time; `runs/<run>/observations/*.json` holds the total time per screenshot.
* **Prediction reuse** can be enabled in the server's model config. The PC still sends each screenshot.
  The server returns the reuse outcome and timing with each successful observation, and a run reset clears the cache.
  [Prediction reuse settings](perception/model-observation.md#prediction-reuse)
* **Hybrid inference** can be enabled independently in the server's model config. The response includes path and fallback reasons
  plus Qwen and DINO timings for the run recorder. [Hybrid inference settings](perception/model-observation.md#hybrid-inference)
* **Box and HUD filtering** are independently configurable on the server. Filtering decisions are included in the
  inference telemetry, including when the observation uses the prediction cache.
* **Failures**: if the server is unreachable or perception fails, the agent retries (`run.perception_retries`), then ends
  the run cleanly with `end_reason: "perception_failed: ..."`. Nothing crashes.
* **Colab limits**: free sessions stop after inactivity or about 12 hours, a GPU is not always available, and the tunnel
  URL changes every time cell 5 runs (update the config). Fine for testing; for the final evaluation prefer one fixed
  machine.
* **Security**: the URL is public while the tunnel runs; every request except `/health` needs the token.
