# What is a stub and who fills it in

| Member | Working today | To implement (see the `NotImplementedError` markers) |
|--------|---------------|-------------------------------------------------------|
| 1 | contracts, validator, `VisionPerceiver` shell, `SimPerceiver` | `hotspots.py` click-and-diff, `ocr.py`, `vlm.py`, extractors in `perception/extractors/`, real frame-diff verification |
| 2 | `WorldModel`, facts + trust order, context-aware retries, persistence, `start_episode()` | richer scene identity (match screens across visits), contradiction detection -> `Event.CONTRADICTION`, clue linking, memory growth limits |
| 3 | `ExploreSkill`, BFS navigation, `sim/` with 2 scenarios | smarter scoring, candidate-pair generation for Investigate, more scenarios (puzzles, clue codes, spot-the-difference) |
| 4 | `GoalManager`, rule/LLM/fixed routers, `InvestigateSkill`, stuck detector, memory view, JSONL log, router suite, eval report | real prompts + `AnthropicLLM`, GoalChange handling, recovery strategies, more router cases, B2 vs B1 analysis |
| 5 | `AdbDevice` (+ command tests), executor, verifier, `solve_puzzle`, `plan_dependency` (multi-hop from facts), queens + sliding solvers | real BACK action, drag/swipe puzzles, more solver families, template plans, real-phone setup and reset (`scripts/setup_device.sh`), focus-loss guardrails |
