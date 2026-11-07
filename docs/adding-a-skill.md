# Adding a skill (5 minutes)

```python
# src/tricky_doors/strategy/my_skill.py
from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.skill import Proposal, SolverSkill
from tricky_doors.core.registries import SKILLS

@SKILLS.register("my_skill")
class MySkill(SolverSkill):
    name = "my_skill"
    def can_run(self, world, goal): return bool(world.clues())      # cheap, no LLM
    def propose(self, world, goal):
        return Proposal(actions=[Action(kind=ActionKind.WAIT)], rationale="demo")
```

1. Make sure the module is imported: add it to `BUILTIN_MODULES` in `core/plugins.py`, or list it under `plugins:` in your config.
2. Enable it in a config: `skills: {my_skill: {}}` and add it to `router.skill_priority`.
3. Write a test in `tests/<area>/` and, if it changes routing, a case in `tests/router_situations.yaml`.
4. `tricky-doors --config configs/<yours>.yaml --check`.
