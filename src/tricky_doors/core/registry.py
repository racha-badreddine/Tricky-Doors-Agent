"""Tiny generic registry so components are chosen by name from the YAML config.

Adding a component never requires editing core code:

    @SKILLS.register("my_skill")
    class MySkill(SolverSkill): ...

then list ``my_skill`` under ``skills:`` in a config (and, if it lives outside the
built-in packages, add its module to ``plugins:``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._factories: dict[str, Callable[..., T]] = {}

    def register(self, name: str, *, replace: bool = False) -> Callable[[Callable[..., T]], Callable[..., T]]:
        def deco(factory: Callable[..., T]) -> Callable[..., T]:
            if name in self._factories and not replace:
                raise ValueError(f"{self.kind} '{name}' already registered")
            self._factories[name] = factory
            return factory

        return deco

    def create(self, name: str, *args: Any, **kwargs: Any) -> T:
        try:
            factory = self._factories[name]
        except KeyError:
            raise KeyError(f"unknown {self.kind} '{name}'. Available: {self.names()}") from None
        return factory(*args, **kwargs)

    def get(self, name: str) -> Callable[..., T]:
        return self._factories[name]

    def names(self) -> list[str]:
        return sorted(self._factories)

    def __contains__(self, name: object) -> bool:
        return name in self._factories
