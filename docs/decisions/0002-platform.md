# 0002 - The agent runs on a PC and controls the phone over adb

Context: Tricky Doors is an Android game. The agent needs a GPU for perception (Qwen + Grounding DINO) and optionally a local
LLM, which a phone cannot run.

Decision: the agent runs on a PC. The phone is connected over adb: `screencap` for screenshots, `input tap` / `input swipe`
/ `keyevent` for actions (`execution/android.py`, `configs/model_perception.yaml`). Running adb commands on the phone itself
(e.g. with Shizuku) and sending results back was considered; it changes only how commands reach the phone, not the agent.

Consequences: every action costs an adb round trip plus perception time on the PC; phone screen sizes differ, so all
coordinates are resolution-independent ([coordinates.md](../coordinates.md)); notifications, ads and dialogs can steal focus,
so runs use do-not-disturb and, if the game allows, airplane mode.
