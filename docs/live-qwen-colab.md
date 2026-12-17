# Live Colab perception for Android

Open [colab_perception_server.ipynb](../notebooks/colab_perception_server.ipynb) with an L4 runtime. Run the setup cells, upload the two-image smoke ZIP, and run the server and tunnel cell. The notebook checks out its pinned deployment revision and prints the active checkpoint, configuration, smoke outcomes, URL, and session token. To switch models, stop the Android run, edit `MODEL` at the top of the server cell, and rerun that cell. It stops the previous server and tunnel before loading the new checkpoint. The startup smoke and gameplay share a single resident model pipeline.

| `MODEL` | Grounding | Recommended GPU |
| --- | --- | --- |
| `Qwen/Qwen3-VL-4B-Instruct` | Qwen3-VL native bounding boxes | L4 |
| `Qwen/Qwen3-VL-8B-Instruct` | Qwen3-VL native bounding boxes | L4 |
| `Qwen/Qwen2.5-VL-3B-Instruct` | Qwen2.5 direct collectible grounding plus Grounding DINO and recovery | L4 or T4 |

The two Qwen3 choices use BF16 on GPUs with native support and FP16 on compatible older GPUs. The 8B model needs about 17.5 GB for weights alone before activations and CUDA workspace. The notebook checks available memory and reports startup failures. Choose the fallback explicitly if required.

## Smoke input

Upload `live-qwen-smoke-input.zip`, SHA-256 `6775e5f57c6f99e1d1315b2dacb943d97304ec68dfba4f0bff7d54a442c6de83`. It holds the original chest key and sliding-block frames from `eval_phone_b1-20261216-155853`. Build the same upload from the original recording archive if needed.

```powershell
python scripts/build_live_smoke_input.py ../Tricky-Doors-Dataset/live-runs/eval_phone_b1-20261216-154459.zip ../Tricky-Doors-Dataset/live-runs/live-qwen-smoke-input.zip
```

## Android host

Check out the revision printed by the notebook on the Android host. Install platform-tools and authorize USB debugging. Use the existing English `eng.traineddata` file, for example from an installed Tesseract distribution. Set `TESSDATA_PREFIX` to the directory containing that file. The agent uses the Tesseract Python binding and runs OCR locally, including early action feedback captures.

```powershell
python -m pip install -e ".[vision,text-feedback]"
$env:TESSDATA_PREFIX = 'C:\Program Files\Tesseract-OCR\tessdata'
Test-Path (Join-Path $env:TESSDATA_PREFIX 'eng.traineddata')
@'
import os
from tesserocr import PyTessBaseAPI
with PyTessBaseAPI(path=os.environ["TESSDATA_PREFIX"], lang="eng") as api:
    print(api.GetInitLanguagesAsString())
'@ | python -
adb devices
$env:TD_PERCEPTION_URL = '<URL from Colab>'
$env:TD_PERCEPTION_TOKEN = '<TOKEN from Colab>'
python -m tricky_doors.perception.remote health --url $env:TD_PERCEPTION_URL
tricky-doors --config configs/live_phone_b1.yaml --run --judge --note 'live Qwen perception'
```

Open the game at the evaluation starting position before launching the agent. Add `--step` for manual approval of each action. If several devices are attached, set `device.options.serial` in the host config. Camera images and raw model replies are recorded under the normal run directory. Keep the token out of committed files and shared run notes.

Run the notebook's **Export the run** cell before restarting the server or ending the Colab runtime. On the Android host, archive the run directory printed by the agent so its screenshots, report, and replay stay together.

```powershell
Compress-Archive -LiteralPath ".\runs\<run-directory>" -DestinationPath ".\live-gameplay-run.zip"
```

On any model host with the dependencies installed, the exact server entry point is:

```text
python -m tricky_doors.perception.remote serve --config configs/live_perception_server.yaml --model Qwen/Qwen3-VL-4B-Instruct --smoke-frame key.png --smoke-frame puzzle.png
```

The server config enables exact prediction reuse, positioned HUD filtering, box filtering, and collectible recovery. Its live mode loads one pipeline before serving and keeps it resident across run resets. Qwen3 uses one full-frame structured generation plus at most one targeted crop or malformed-output retry. Native grounding uses integer XYXY edges normalized to 0–1000 relative to its input viewport. The same pixel geometry maps full-frame and crop coordinates to the screenshot. Qwen3 bypasses DINO even if hybrid is requested.

Perception records include backend and checkpoint, timings, model calls, GPU peak allocator memory, raw responses, normalized detections, duplicate and filter decisions, puzzle evidence, and cache status. The Android log records sent coordinates, verified inventory gains, exits and OCR feedback. A screenshot smoke result provides advisory key candidates and a puzzle classification. Startup errors are fatal to the selected process.

Qwen3-VL live gameplay is experimental. CPU tests cover the adapter, native parsing and mappings, the remote Observation contract, and genuine screenshot puzzle recognition. Model weights, GPU memory use during actual generation, live key pickup and physical puzzle exits await evaluation with the notebook.

- [Qwen3-VL inference and compatibility](https://github.com/QwenLM/Qwen3-VL#quickstart)
- [Qwen3-VL grounding example](https://github.com/QwenLM/Qwen3-VL/blob/main/cookbooks/2d_grounding.ipynb)
- [PyTorch CUDA wheels](https://pytorch.org/get-started/previous-versions/)
