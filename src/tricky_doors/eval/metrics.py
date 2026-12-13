"""Metrics over episode results (Member 4)."""

from __future__ import annotations

from statistics import mean

from tricky_doors.app.agent import EpisodeResult


def summarize(results: list[EpisodeResult]) -> dict[str, float]:
    return {
        "episodes": len(results),
        "solve_rate": mean(r.solved for r in results),
        "mean_steps": mean(r.steps for r in results),
        "mean_taps": mean(r.taps for r in results),
        "mean_llm_calls": mean(r.llm_calls for r in results),
        "mean_llm_abstentions": mean(r.llm_abstentions for r in results),
    }
