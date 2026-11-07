# 0001 - Registries + YAML config select every component

Context: five people work in parallel; the platform (emulator vs phone) and the LLM are still open.
Decision: components register by name; a config file fully describes an experiment (`extends:` for B0/B1/B2).
Consequences: swapping a backend is a config change; new skills do not touch core code; `--check` validates wiring in CI.
