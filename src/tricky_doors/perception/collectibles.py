"""Settings and call accounting for experimental collectible recovery."""

import re
from dataclasses import asdict, dataclass

from .grounding_dino import DINO_BATCH_SIZE
from .grounding_labels import grounding_subject

CLOSE_UP_PROMPTS = ("key", "magnet", "fuse", "coin")
COLLECTIBLE_CLASSES = frozenset((*CLOSE_UP_PROMPTS, "rope", "chess piece", "token", "chip", "matchstick"))
CONFIRMED_COLLECTIBLE_PROVENANCE = "collectible_recovery"
NATIVE_COLLECTIBLE_PROVENANCE = "qwen3_collectible"
_DESCRIPTIVE_PREFIX = re.compile(
    r"^(?:(?:large|loose|ornate|rusty|brass|metal|gold|golden|silver|colored|red|blue|green|yellow|purple|small|tiny) )+"
)


def collectible_key(label: str | None) -> str | None:
    key = grounding_subject(label or "")
    key = _DESCRIPTIVE_PREFIX.sub("", key)
    return key if key in COLLECTIBLE_CLASSES else None


@dataclass(frozen=True)
class CollectibleRecoveryConfig:
    enabled: bool = False
    close_up_vocabulary: bool = True
    max_model_calls: int = 18
    max_recovery_calls: int = 9

    def __post_init__(self) -> None:
        if (type(self.enabled) is not bool or type(self.close_up_vocabulary) is not bool
                or type(self.max_model_calls) is not int or not 4 <= self.max_model_calls <= 32
                or type(self.max_recovery_calls) is not int or not 1 <= self.max_recovery_calls <= 12):
            raise ValueError("Collectible recovery requires a model call limit of 4–32 and a recovery call limit of 1–12.")


@dataclass
class InferenceBudget:
    max_model_calls: int
    max_recovery_calls: int
    qwen_generations: int = 0
    dino_batches: int = 0
    recovery_batches: int = 0
    reserved_for_recovery: int = 0

    @property
    def remaining(self) -> int:
        return self.max_model_calls - self.qwen_generations - self.dino_batches

    def take_dino(self, prompts: tuple[str, ...], *, recovery: bool = False) -> tuple[str, ...]:
        batches = self.remaining
        if recovery:
            batches = min(batches, self.max_recovery_calls - self.recovery_batches)
        else:
            batches = max(0, batches - self.reserved_for_recovery)
        prompts = prompts[:batches * DINO_BATCH_SIZE]
        used = (len(prompts) + DINO_BATCH_SIZE - 1) // DINO_BATCH_SIZE
        self.dino_batches += used
        if recovery:
            self.recovery_batches += used
        return prompts

    def record(self) -> dict:
        return {**asdict(self), "remaining_model_calls": self.remaining}
