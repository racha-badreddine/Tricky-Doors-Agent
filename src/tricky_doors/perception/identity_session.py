"""Session ownership and durable checkpoints for online visual identities."""

from __future__ import annotations

import json
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from .inventory_identity import InventoryAssignment, OnlineInventory
from .scene_identifier import SceneIdentifier, SceneResolution, write_registry


@dataclass(frozen=True)
class InventoryEvidence:
    visibility: Literal["visible_items", "visible_empty", "unavailable", "partial"]
    items: tuple[InventoryAssignment, ...] = ()

    @property
    def identities_certain(self) -> bool:
        return self.visibility in {"visible_empty", "visible_items"} and all(
            item.status != "provisional" for item in self.items
        )


@dataclass(frozen=True)
class IdentityEvidence:
    scene: SceneResolution | None
    inventory: InventoryEvidence


class OnlineIdentitySession:
    """Own both registries and the IDs allocated during one exploration."""

    def __init__(self) -> None:
        self.namespace = uuid4().hex
        self.next_scene = self.next_item = 1
        self.scenes = SceneIdentifier()
        self.inventory = OnlineInventory()

    def allocate_scene(self) -> str:
        scene_id = f"scene_{self.namespace}_{self.next_scene:04d}"
        self.next_scene += 1
        return scene_id

    def allocate_item(self) -> str:
        item_id = f"item_{self.namespace}_{self.next_item:04d}"
        self.next_item += 1
        return item_id

    def fork(self) -> OnlineIdentitySession:
        staged = copy(self)
        staged.scenes = self.scenes.fork()
        staged.inventory = self.inventory.fork()
        return staged

    def to_payload(self) -> dict:
        """Everything needed to give the same IDs again (also sent to the client, which keeps it across a
        server restart: perception.remote)."""
        return {
            "version": 1, "namespace": self.namespace, "next_scene": self.next_scene, "next_item": self.next_item,
            "scenes": self.scenes.to_payload(), "inventory": self.inventory.to_payload(),
        }

    def save(self, path: Path, *, create: bool = False) -> None:
        write_registry(path, self.to_payload(), create=create)

    @classmethod
    def load(cls, path: Path) -> OnlineIdentitySession:
        return cls.from_payload(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def from_payload(cls, payload: dict) -> OnlineIdentitySession:
        if payload["version"] != 1:
            raise ValueError("Unsupported online identity session version.")
        session = cls()
        session.namespace = UUID(hex=payload["namespace"]).hex
        scene_ids = [*payload["scenes"]["scenes"], *(
            entry["scene_id"] for entry in payload["scenes"].get("provisional", {}).values()
        )]
        item_ids = [*payload["inventory"]["references"], *payload["inventory"]["provisional"]]
        session.next_scene = session._validated_counter("scene", payload["next_scene"], scene_ids)
        session.next_item = session._validated_counter("item", payload["next_item"], item_ids)
        session.scenes = SceneIdentifier.from_payload(payload["scenes"])
        session.inventory = OnlineInventory.from_payload(payload["inventory"])
        return session

    def _validated_counter(self, kind: str, counter: int, ids: list[str]) -> int:
        prefix = f"{kind}_{self.namespace}_"
        numbers = [key.removeprefix(prefix) for key in ids]
        if (type(counter) is not int or counter < 1 or len(set(numbers)) != len(numbers)
                or any(not n.isascii() or not n.isdecimal() or not 0 < int(n) < counter for n in numbers)):
            raise ValueError(f"Invalid {kind} IDs or counter in online identity session.")
        return counter
