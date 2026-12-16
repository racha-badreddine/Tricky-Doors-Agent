# Phone test checklist (one page)

For a test or the final evaluation day. Details: [evaluation-protocol.md](evaluation-protocol.md),
[colab-perception.md](colab-perception.md). Commands are PowerShell, in the repo folder, with the venv active.

## The day before

- [ ] Everything to test is merged into `main`; `git pull` on the agent PC; CI is green.
- [ ] The perception setting is agreed with Member 1 (baseline, or hybrid + exact reuse + box/HUD filters) and
      written in `model_perception.yaml` on the branch Colab will clone.
- [ ] Level and start screen agreed (e.g. World 01, level 1, first room). Everyone knows how to get back there.

## Setup (about 15 minutes)

1. **Colab** (any laptop): open `notebooks/colab_perception_server.ipynb`, T4 GPU, `BRANCH = "main"`, run cells 1–6.
   Keep the tab open and the laptop awake.
2. **Agent PC**, in one PowerShell window:
   ```powershell
   git pull; pip install -e ".[dev,vision]"
   $env:TD_PERCEPTION_URL   = "<URL from cell 5>"
   $env:TD_PERCEPTION_TOKEN = "<TOKEN from cell 5>"
   python -m tricky_doors.perception.remote health --url $env:TD_PERCEPTION_URL     # "status": "ok"
   ```
   A new window needs both `$env:` lines again. If cell 5 runs again, the URL changes: set it again.
3. **Phone**: USB debugging on, Do Not Disturb on, "Stay awake" on, landscape, the game at the start screen.
   ```powershell
   adb devices                     # exactly one device, "device"
   adb shell input keyevent 4      # in the game: goes back one screen
   ```
4. **B0 / B2 only**: Ollama running, `ollama list` shows `qwen2.5:7b-instruct`, `ollama ps` says GPU.
5. **Check the wiring once**: `tricky-doors --config configs/eval_phone_b1.yaml --check` ends with `OK`.

## Each run

- [ ] Game back at the agreed start screen.
- [ ] Run (change the config and the note):
  ```powershell
  tricky-doors --config configs/eval_phone_b1.yaml --run --judge --note "B1, run 1"
  ```
- [ ] The first lines say `preflight : device: ... ready` and `preflight : perception: ...`. Anything `FAILED`:
      fix it (table below), then start again; that run does not count.
- [ ] **First run of the day only**: after a few steps, check that the server uses the agreed setting:
  ```powershell
  Select-String '"path"' runs\<run>\observations\obs_0001.json
  ```
  `qwen_dino` = baseline; `generic_dino` / `cache_hit` appear only with hybrid / reuse on.
- [ ] Don't touch the phone, except when the agent asks for the start screen. Write down anything only a person
      sees (ads, popups, a crash) with the step number.
- [ ] Looping for more than ~15 actions with nothing new: Ctrl+C. The run is kept (`interrupted`).
- [ ] At the end, answer the `--judge` question honestly (solved on the phone or not).
- [ ] The run folder now holds `report.md` and `replay.html`. A quick look at `report.md` before the next run.

Order for the final evaluation: interleave, B1, B2, B0, B1, B2, B0, ... (at least 3 each).

## When something goes wrong

| Message / symptom | What to do |
|---|---|
| `preflight : FAILED device: adb not found on PATH` | `$env:Path += ";<folder with adb.exe>"` (or install platform-tools), then run again. |
| `... no phone ready over adb (unauthorized)` | Unlock the phone, accept "Allow USB debugging", `adb devices`. |
| `... phone is 'offline'` | Replug the cable; `adb kill-server`; `adb devices`. |
| `preflight : FAILED perception: no token` / `no server url` | Set `$env:TD_PERCEPTION_TOKEN` / `$env:TD_PERCEPTION_URL` in this window. |
| `cannot reach perception server` at preflight | Colab tab closed or cell 5 re-run (new URL). Check the tab, set the URL again. |
| During a run: `waiting up to 120 s for it to come back` | Colab or the tunnel dropped. Wait; if it does not come back, the run ends (`perception_failed`) and is counted. |
| `CalledProcessError: adb exec-out screencap` | The phone locked or the cable moved. Unlock / replug; the run ends after 3 tries. |
| `server answered 401` | The token is from another Colab session: copy the current one. |
| B2 / B0: every LLM decision is "abstained" | Ollama is not running: `ollama serve` (or start it from the Start menu). |
| Report missing, `report failed` printed | The run is recorded anyway: `python -m tricky_doors.eval.run_report runs\<run>`. |

## After the runs

```powershell
python -m tricky_doors.eval.aggregate runs\eval_phone_b0-* runs\eval_phone_b1-* runs\eval_phone_b2-* --out evaluation
```

- [ ] `evaluation\baselines.md` and the `chart_*.png` files are what the report needs.
- [ ] Zip the run folders (they hold the screenshots) and the `evaluation` folder; share them with the team with
      your notes. Do not commit them (`runs/` is ignored; keep zips out of git too).
