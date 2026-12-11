"""Separate arrival and terminal review, then join with the scheduled blocks."""
import argparse
from collections import Counter
import sys

from training.guide_reversal.physical import cells, collect_rows, compare
from training.guide_reversal.review import (
    arrival_labels, completed, pool_review, publish_arrivals, stage_arrivals,
    stage_terminal, terminal_labels, terminal_paths,
)

from .protocol import OUT, PYTHON, SELECT, STAGES, digest, load_stage, read, record_command, verify, write


def join(stage):
    folder, manifest, sessions = load_stage(stage)
    completed(folder, sessions)
    rows = collect_rows(folder, manifest, sessions, terminal_labels(folder, sessions))
    arrivals = arrival_labels(folder)
    comparisons = [compare(block, data, SELECT["comparison"], arrivals) for block,data in sorted(cells(rows).items())]
    counts = Counter(row["label"] for row in rows)
    strict = sum(row["direction"] == ["OI","IO"] for row in comparisons)
    result = dict(stage=stage, selection=SELECT, scheduled_resets=len(sessions), scheduled_trials=manifest["count"],
                  attempted_trials=len(rows), arrived_trials=sum(row["arrived"] for row in rows),
                  readable_trials=len(rows)-counts["unknown"], labels=dict(counts),
                  strict_reversal_comparisons=strict, passed=strict >= (3 if stage=="development" else 6),
                  comparison_results=comparisons, trials=rows,
                  receipts={name:digest(folder / name) for name in
                            ("scoring/review-receipt.json","audit/arrival-review-receipt.json","manifest.sha256.json")})
    write(OUT / "results" / f"{stage}-physical.json", result)
    print({k:v for k,v in result.items() if k not in ("trials","comparison_results","receipts")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("action", choices=("arrivals", "publish-arrivals", "terminal", "publish-terminal", "join"))
    args = parser.parse_args()
    record_command(OUT, [PYTHON, "-m", "training.known_geometry_vq.review", *sys.argv[1:]])
    folder, manifest, sessions = load_stage(args.stage)
    completed(folder,sessions)
    if args.stage == "locked" and args.action in ("terminal","publish-terminal","join"):
        verify(OUT, read(OUT / "locked-predictions.sha256.json"))
    if args.action == "arrivals":
        stage_arrivals(folder, manifest, sessions)
    elif args.action == "publish-arrivals":
        publish_arrivals(folder, folder / "audit/blind-arrivals/labels.txt")
    elif args.action == "terminal":
        stage_terminal(folder)
    elif args.action == "publish-terminal":
        verify(folder / "scoring", read(folder / "scoring/blind-review-input.json"))
        pool_review.publish(folder, terminal_paths(folder))
        terminal_labels(folder,sessions)
    else:
        join(args.stage)


if __name__ == "__main__":
    main()
