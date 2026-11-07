"""Epistemic facts: what we believe, how sure, and why (Member 2 owns the store)."""

from __future__ import annotations

from enum import Enum, IntEnum

from pydantic import BaseModel


class FactStatus(str, Enum):
    KNOWN_TRUE = "known_true"
    KNOWN_FALSE = "known_false"
    UNKNOWN = "unknown"
    HYPOTHESIS = "hypothesis"


class Source(IntEnum):
    """Trust order: higher outranks lower when sources conflict."""

    LLM = 1
    VLM = 2
    CV_OCR = 3
    ACTION_RESULT = 4


class Fact(BaseModel):
    subject: str                    # e.g. "hall/locked_door"
    predicate: str                  # e.g. "opens_with"
    value: str                      # e.g. "brass_key"
    status: FactStatus = FactStatus.HYPOTHESIS
    confidence: float = 0.5
    source: Source = Source.LLM
    evidence: str = ""              # free text / step reference
    step: int = 0

    @property
    def key(self) -> tuple[str, str]:
        return self.subject, self.predicate
