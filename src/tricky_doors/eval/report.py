"""Compare configs side by side:  python -m tricky_doors.eval.report configs/eval_b*.yaml"""

from __future__ import annotations

import sys

from .metrics import summarize
from .run_episode import run_episodes


def main(paths: list[str], n: int = 5) -> int:
    print(f"{'config':<32}{'solve':>7}{'steps':>8}{'taps':>8}{'llm':>6}{'abst':>6}")
    for p in paths:
        s = summarize(run_episodes(p, n))
        print(
            f"{p:<32}{s['solve_rate']:>7.2f}{s['mean_steps']:>8.1f}{s['mean_taps']:>8.1f}"
            f"{s['mean_llm_calls']:>6.1f}{s['mean_llm_abstentions']:>6.1f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
