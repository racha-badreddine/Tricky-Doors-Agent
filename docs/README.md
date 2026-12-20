# Documentation

Start with the [architecture](architecture.md); read the rest when you work on that part.

| Read this | When |
|---|---|
| [architecture.md](architecture.md) | How one step of the agent works and which module does what |
| [contracts.md](contracts.md) | The data passed between modules, and how to change it safely |
| [coordinates.md](coordinates.md) | Pixel boxes, screen sizes and tap points (perception and execution) |
| [adding-a-skill.md](adding-a-skill.md) | Writing a new skill |
| [colab-perception.md](colab-perception.md) | Running perception on a Colab GPU while the phone stays on your PC |
| [phone-test-checklist.md](phone-test-checklist.md) | One page for a phone test day: setup, each run, what to do when something fails, after the runs |
| [evaluation-protocol.md](evaluation-protocol.md) | The final B0 / B1 / B2 comparison on the phone: configs, runs, and the tables and charts for the report (`eval.aggregate`) |
| [decisions/](decisions/README.md) | Choices that are hard to reverse: registries and config, where the agent runs |

## Exploration (Member 3)

| Read this | When |
|---|---|
| [exploration/candidate-pairs.md](exploration/candidate-pairs.md) | Which item to try on which target, the generic / World 01 affinity tables and `level_affinity` |
| [exploration/replay.md](exploration/replay.md) | Replaying a real phone run through exploration and reading the decision viewer (`sim.replay`) |
| [exploration/sweep.md](exploration/sweep.md) | Grid cells and coverage for a close-up sweep (interface for the sweep skill) |

## Perception (Member 1)

| Read this | When |
|---|---|
| [perception/model-observation.md](perception/model-observation.md) | Running the model perceiver (`qwen_dino`), online identity mode, what it returns |
| [perception/scene-identity.md](perception/scene-identity.md) | How a screenshot is matched to a room |
| [perception/hotspot-history.md](perception/hotspot-history.md) | Keeping the same object ID across screenshots |
| [perception/puzzle-state.md](perception/puzzle-state.md) | Reading puzzle boards for the solvers |
| [perception/targeted-inspection.md](perception/targeted-inspection.md) | Re-inspecting one target on demand |
| [perception/hotspot-discovery.md](perception/hotspot-discovery.md) | Finding tappable spots by tapping and comparing screenshots |
| [perception/experiments/](perception/experiments/world01-experiments.md) | World 01 evaluations: recall, tap hit rate, inventory IDs, labels; result files |
| [perception/archive/](perception/archive/) | Superseded baselines and workflows (Florence-2, first Qwen + DINO runs), kept for the report |

Notebooks you run (Colab) live in [`notebooks/`](../notebooks/): the perception server for phone runs and the World 01 experiments.

## Testing without the team phone

- [emulator.md](emulator.md): Android Studio emulator at the phone's 2340 x 1080
- [remote-llm.md](remote-llm.md): share one laptop's Ollama for B2 (`scripts/share_llm.ps1`, `TD_LLM_URL`)
- [remote-tester.md](remote-tester.md): full guide for a teammate testing on their own phone
