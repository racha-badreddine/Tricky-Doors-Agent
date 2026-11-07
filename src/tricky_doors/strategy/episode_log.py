"""JSONL episode log (Member 4). One line per step; this is the raw material for the report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class EpisodeLog:
    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.records: list[dict[str, Any]] = []
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")

    def write(self, **record: Any) -> None:
        self.records.append(record)
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, default=str) + "\n")
