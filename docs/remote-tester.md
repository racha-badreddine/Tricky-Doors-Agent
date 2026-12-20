# Testing on your own phone (teammate guide)

Everything a teammate needs to run B1 and B2 on their own Android phone and Windows laptop. Perception runs in
**your own** Colab session (one server per running agent); B2's LLM comes from Racha's laptop through a tunnel.
You need from Racha: `live-qwen-smoke-input.zip` (the two Colab test frames) and, for B2, one `$env:TD_LLM_URL` line.

## A. Laptop (once)

```powershell
git clone https://github.com/racha-badreddine/Tricky-Doors-Agent.git
cd Tricky-Doors-Agent
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --only-binary=tesserocr -e ".[vision,text-feedback]"
New-Item -ItemType Directory -Force "$env:USERPROFILE\tessdata" | Out-Null
curl.exe -fL https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/eng.traineddata -o "$env:USERPROFILE\tessdata\eng.traineddata"
```

Download Android [platform-tools](https://developer.android.com/tools/releases/platform-tools) and unzip it
(e.g. `C:\platform-tools`). Already cloned? `git checkout main` then `git pull`, and run the `pip install` line again.

## B. Phone (once)

1. Settings → About phone → tap **Build number** 7 times (developer options).
2. Developer options → **USB debugging** on, **Stay awake** on. Samsung: Settings → Security and privacy →
   **Auto Blocker** off first (it blocks USB debugging; turn it back on after the tests).
3. Display → **Screen timeout: 10 min** (a locked screen ends the run).
4. Plug in, unlock, allow the "USB debugging" prompt with **Always allow from this computer**.

## C. Colab perception server (before each test session)

1. In Colab: File → Upload notebook → `notebooks/colab_perception_server.ipynb` from the repo.
   Runtime → Change runtime type → **L4 GPU**.
2. Run the cell under **Install the pinned deployment** (a few minutes the first time).
3. Run the cell under **Upload the genuine two-frame smoke input**, choose `live-qwen-smoke-input.zip`.
4. Run the cell under **Start live perception**. Check two lines: `key.png` has `"label": "key"`,
   `puzzle.png` has `"puzzle_kind": "sliding_block"`. Copy the two `$env:` lines printed at the end.
5. Keep the Colab tab open and visible, and the laptop awake, during the runs.

## D. Each run (PowerShell, in the repo folder)

```powershell
.\.venv\Scripts\Activate.ps1
$env:Path += ";C:\platform-tools"
$env:TESSDATA_PREFIX = "$env:USERPROFILE\tessdata"
$env:TD_PERCEPTION_URL = "<URL from Colab>"
$env:TD_PERCEPTION_TOKEN = "<TOKEN from Colab>"
$env:TD_LLM_URL = "<line from Racha, B2 only>"

adb devices                                           # your phone: device
adb shell svc power stayon usb
python -m tricky_doors.perception.remote health --url $env:TD_PERCEPTION_URL   # "status": "ok"
```

In the game: **restart level 1 from the menu** (the game keeps progress between runs). Then one of:

```powershell
tricky-doors --config configs/live_phone_b1.yaml --run --judge --note "B1, <your name>'s phone"
tricky-doors --config configs/live_phone_b2.yaml --run --judge --note "B2, <your name>'s phone"
```

The first lines must show `preflight : device: ... ready; screenshot ... frame 2340x1080` (another size is fine
on another phone, write it in the note), `preflight : perception: ... qwen_dino`, and for B2
`preflight : llm: ... ready`. Don't touch the phone. Stop early with **Ctrl+C once** and wait. At the end answer
`y` / `n` to "Was the level solved on the phone?".

## E. Send back

```powershell
Compress-Archive -LiteralPath ".\runs\<run folder from the last line>" -DestinationPath ".\run-<name>.zip"
```

plus the Colab logs (cell under **Export the run**). Close the Colab session with **Stop the tunnel and server**.
