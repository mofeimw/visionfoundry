"""Run one reconstruction from the command line.

Not while the server runs: both write into data/runs/, and the server fails any run it finds
in progress at startup.
"""
import argparse
import json
from pathlib import Path

from .config import FRAME_INTERVAL_SECONDS, TRAIN_STEPS
from .pipeline import Run


def main():
    parser = argparse.ArgumentParser(description="Reconstruct one object from a video or photos.")

    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--video", type=Path)
    inputs.add_argument("--images", type=Path, nargs="+")

    parser.add_argument("--interval", type=float, default=FRAME_INTERVAL_SECONDS,
                        help="seconds between video frames (default: about 70 frames per video)")
    parser.add_argument("--steps", type=int, default=TRAIN_STEPS, help="training steps")
    args = parser.parse_args()

    if args.video:
        sources = [args.video]
        input_type = "VIDEO"
    else:
        sources = args.images
        input_type = "IMAGES"

    run = Run.create()
    result = run.execute(sources, input_type, interval=args.interval, steps=args.steps)

    print(json.dumps({
        "run_id": result["id"],
        "status": result["status"],
        "error": result["error"],
        "splat": result["splat"],
        "directory": str(run.root),
    }, indent=2))

    return 0 if result["status"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
