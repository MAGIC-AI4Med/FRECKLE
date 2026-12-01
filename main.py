"""Train a fold, replay its selected checkpoint, or summarize the benchmark."""
import argparse
from pathlib import Path

from data import DATASETS
from engine.trainer import evaluate, summarize, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("train", "evaluate", "summarize"):
        p = sub.add_parser(cmd)
        if cmd == "summarize":
            p.add_argument("--runs", type=Path, required=True, help="Directory of evaluated fold records")
            continue
        p.add_argument("--dataset", choices=DATASETS, required=True)
        p.add_argument("--fold", type=int, choices=range(8), required=True)
        p.add_argument("--data-root", type=Path, required=True)
        p.add_argument("--features", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--device", default="cuda:0")
        if cmd == "train":
            p.add_argument("--resume", action="store_true")
            p.add_argument("--stop-after", type=int, default=1500, help="Stop at a complete pass for an exact later resume")
        else:
            p.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train" and not 1 <= args.stop_after <= 1500:
        parser.error("--stop-after must be between 1 and 1500")
    {"train": train, "evaluate": evaluate, "summarize": summarize}[args.command](args)


if __name__ == "__main__":
    main()
