# Florence-2 screenshot baseline

From the repository root, install the optional runtime and run the demo on any
Pillow-readable screenshot. The device defaults to CUDA when available and
otherwise uses CPU. The first run downloads the pinned Microsoft model and
processor, including about 463 MB of safetensors weights. The adapter loads
Microsoft's Python implementation from that same pinned revision.
[Microsoft model card](https://huggingface.co/microsoft/Florence-2-base-ft/tree/f6c1a25888ffc1d945ee8a1a77ac833c7303d46e)

```sh
python -m pip install -e ".[florence]"
python scripts/run_perception_demo.py --image /path/to/screenshot.jpg --output-dir runs/perception/demo
```

`prediction.json` records the model, revision, original image size, detailed
caption, and detected labels. Boxes are screenshot pixels `[x1, y1, x2, y2]`
from the upper left, with exclusive right and bottom edges. The demo rounds
boxes outward, clips them to the image, and discards invalid boxes. The pinned
Florence `<OD>` processor returns no detection confidence, so its confidence
values are `null`. The PNG shows outlines, labels, and yellow center markers
at the candidate tap points. Every candidate has `tap_verified: false`.

`--crop-padding` sets the padding on each side of a detection in screenshot
pixels (default 24). `RefinementConfig.prepare_crop` extracts the in-frame
crop without resizing. `PaddedCrop.remap_bbox` and `remap_point` translate valid
crop-local pixel coordinates by the crop origin. The JSON records the planned
crop bounds, and `refinement.status` is `pending`. Each prediction comes from
one full-frame caption pass and one full-frame detection pass. Any gain from a
future crop pass needs to be measured.

## Google Colab

In a new Colab notebook, select **Runtime → Change runtime type → T4 GPU** when
available on the free tier. [Colab resource limits](https://research.google.com/colaboratory/faq.html#resource-limits)

Run these commands from the repository root to package the current source and
the three sample screenshots under `runs/`. The archive includes uncommitted
source changes.

```sh
python -c "from pathlib import Path; Path('runs').mkdir(exist_ok=True)"
python -c "import os, subprocess, zipfile; files = subprocess.check_output(['git','ls-files','-z','--cached','--others','--exclude-standard','--','pyproject.toml','README.md','src','scripts/run_perception_demo.py','fixtures/screenshots/world01/kitchen/overview/fridge_closed.jpg','fixtures/screenshots/world01/kitchen/microwave_keypad/nine_button_panel.jpg','fixtures/screenshots/world01/living_room/aquarium/three_chips_in_inventory.jpg']).split(b'\0'); archive = zipfile.ZipFile('runs/perception-source.zip','w',zipfile.ZIP_DEFLATED); [archive.write(os.fsdecode(path)) for path in files if path and os.path.isfile(os.fsdecode(path))]; archive.close()"
```

Run these cells in order. The install uses the Colab runtime's CUDA PyTorch
and matching torchvision when they already satisfy the requirements.

```python
from google.colab import files
from zipfile import ZipFile

files.upload()  # Select runs/perception-source.zip from your computer.
with ZipFile('perception-source.zip') as archive:
    archive.extractall('/content/tricky-doors-agent')
%cd /content/tricky-doors-agent
%pip install -e '.[florence]'
```

```python
import torch

assert torch.cuda.is_available(), 'Select a GPU runtime in Colab.'
```

```bash
%%bash
set -e
images=fixtures/screenshots/world01
python scripts/run_perception_demo.py --device cuda --image "$images/kitchen/overview/fridge_closed.jpg" --output-dir runs/perception/kitchen
python scripts/run_perception_demo.py --device cuda --image "$images/kitchen/microwave_keypad/nine_button_panel.jpg" --output-dir runs/perception/keypad
python scripts/run_perception_demo.py --device cuda --image "$images/living_room/aquarium/three_chips_in_inventory.jpg" --output-dir runs/perception/aquarium
```

```python
from pathlib import Path
from IPython.display import Image, display

for output in sorted(Path('runs/perception').iterdir()):
    print((output / 'prediction.json').read_text())
    display(Image(filename=str(output / 'annotated.png')))
```

## Three-view evaluation

Local runs used the pretrained checkpoint on CPU with PyTorch 2.7.1 and
Transformers 4.49.0. The three commands above reproduce the input selection.
The review compares each overlay with the original screenshot by eye. Counts
are the number of emitted boxes per screenshot.

| View | Boxes | Visible behavior |
| --- | ---: | --- |
| Kitchen overview | 40 | Boxed the microwave, refrigerator, sink and cups. The inventory tray was labeled `chair`, and several boxes overlapped around the stove and table. |
| Microwave keypad | 1 | Boxed the whole panel as `remote control` and missed all nine individual buttons. The caption only identified a game screenshot. |
| Aquarium with a tiny key | 6 | The caption described the fish tank. All boxes were on background furniture. The detector missed both the foreground tank and the small gold key near its lower-left interior. |

All reported confidence values were `null`. Every tap point was unverified.
This is a qualitative sample from three screenshots. CUDA and Colab execution
remain unverified. The offline pytest tests use an injected fake backend.

## M2 mapping

The model boundary takes an RGB image and returns a description and raw
detections. A replacement adapter can supply those fields with a different
captioner and detector, such as Qwen2.5-VL-3B-Instruct and Grounding DINO.

| Demo output | M2 integration with `VisionPerceiver` |
| --- | --- |
| Model identity | Set `source` through the perception integration and get `step` from the agent loop. |
| Scene description | Feed scene matching to resolve a stable `scene_id`. Reserve `texts` for actual clues and OCR. |
| Detection label and box | Match detections to stable scene-local IDs before emitting `Hotspot` entries. Preserve validated pixel boxes and leave kind and state unknown unless supported by evidence. |
| Detection confidence | Keep nullable scores in perception metadata. `PartialObservation` and `Observation` currently take a numeric aggregate, which needs an agreed trust policy. |
| Candidate taps | Carry unverified candidates through discovery and interaction verification before promoting actionable hotspots or inventory points. |
| Refinement crop | Remap crop detections into the full frame before matching or merging them. |

Inventory identity and puzzle kind/state require dedicated extraction. The
demo takes the screenshot as its only scene input and writes its own schema.
