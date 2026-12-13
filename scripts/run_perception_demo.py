"""Generate perception predictions and an annotated PNG for one screenshot."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("florence", "qwen-dino"), default="florence")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--crop-padding", type=int, default=24,
                        help="padding in screenshot pixels for grounding and refinement crops (default: 24)")
    parser.add_argument("--refine", type=int, metavar="COUNT", default=0,
                        help="maximum number of small world-object boxes to re-ground with qwen-dino (default: 0)")
    parser.add_argument("--retry-missed", type=int, metavar="COUNT", default=0,
                        help="maximum missed, weak, or ambiguous small targets to search in padded tiles (qwen-dino)")
    parser.add_argument("--exclude-ui", nargs=4, type=int, action="append", default=[],
                        metavar=("X1", "Y1", "X2", "Y2"), help="also mask these fixed UI pixels for qwen-dino")
    parser.add_argument("--visual-tokens", type=int, default=1280, help="Qwen visual token budget (default: 1280)")
    parser.add_argument("--box-threshold", type=float, default=0.30, help="DINO box threshold (default: 0.30)")
    parser.add_argument("--text-threshold", type=float, default=0.25, help="DINO text threshold (default: 0.25)")
    args = parser.parse_args()

    try:
        from tricky_doors.perception.refinement import RefinementConfig
    except ImportError as exc:
        parser.exit(1, f'Install the project with pip install -e ".[{args.backend}]" ({exc})\n')

    try:
        refinement = RefinementConfig(args.crop_padding)
        if not args.image.is_file():
            raise ValueError(f"screenshot is not a file: {args.image}")
        if args.backend == "qwen-dino":
            from tricky_doors.perception.grounding_dino import GroundingDinoBackend
            from tricky_doors.perception.qwen_scene import QwenSceneAnalyzer
            from tricky_doors.perception.two_stage import TwoStagePerceiver

            analyzer = QwenSceneAnalyzer(args.device, args.visual_tokens)
            grounder = GroundingDinoBackend(args.device, args.box_threshold, args.text_threshold)
            perceiver = TwoStagePerceiver(
                analyzer, grounder, refinement, args.refine, tuple(tuple(box) for box in args.exclude_ui),
                retry_missed=args.retry_missed,
            )
            outputs = perceiver.run(args.image, args.output_dir)
        else:
            if args.refine or args.exclude_ui or args.retry_missed:
                raise ValueError("--refine, --retry-missed and --exclude-ui require --backend qwen-dino")
            from tricky_doors.perception.demo import run_demo
            from tricky_doors.perception.florence import FlorenceBackend

            outputs = run_demo(args.image, args.output_dir, FlorenceBackend(args.device), refinement)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Perception demo failed: {exc}\n")
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
