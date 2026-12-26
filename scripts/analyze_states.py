"""What the states of StatefulNRX hold (Fig. 5 of the paper); writes results/states.json.

    python scripts/analyze_states.py [--checkpoints checkpoints/statefulnrx_s*.pt]
"""
import argparse
import json
from pathlib import Path

from statefulnrx import load_receiver
from statefulnrx.analysis import fast_state_error, slow_state_content
from statefulnrx.testsets import test_set


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", type=Path,
                        default=sorted(Path("checkpoints").glob("statefulnrx_s*.pt")))
    parser.add_argument("--out", type=Path, default=Path("results/states.json"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    results = {}
    for path in args.checkpoints:
        model = load_receiver(path, args.device)
        results[path.stem] = {
            "fast_state": fast_state_error(model, test_set("1dmrs-speeds"), device=args.device),
            "slow_state": slow_state_content(model, test_set("1dmrs"), device=args.device)}
        last = {k: round(v[-1], 2) for k, v in results[path.stem]["slow_state"].items()}
        print(f"{path.stem}: R^2 of a linear probe after 31 slots {last}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
