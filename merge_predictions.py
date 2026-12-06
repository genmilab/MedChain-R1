"""Merge predictions from several evaluate.py runs (e.g. --shard 0/4 ... 3/4) and recompute the metrics.

    python merge_predictions.py results/shard_*/predictions.json --output results/merged
"""
import argparse
import json
import os

from medchain_r1.boxes import summarize


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions", nargs="+", help="predictions.json files written by evaluate.py")
    ap.add_argument("--output", required=True, help="output directory")
    args = ap.parse_args()

    rows, seen = [], {}
    for path in args.predictions:
        with open(path, encoding="utf-8") as f:
            for r in json.load(f)["results"]:
                key = (r["task"], r["id"])
                if key in seen:
                    raise ValueError(f"example {key} appears in both {seen[key]} and {path}")
                seen[key] = path
                rows.append(r)

    per_task, overall = summarize(rows)
    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, "predictions.json"), "w", encoding="utf-8") as f:
        json.dump({"sources": args.predictions, "num_examples": len(rows), "results": rows}, f, indent=1,
                  ensure_ascii=False)
    with open(os.path.join(args.output, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"sources": args.predictions, "num_examples": len(rows), "overall": overall,
                   "per_task": per_task}, f, indent=2)
    print(json.dumps({"num_examples": len(rows), "overall": overall}, indent=2))


if __name__ == "__main__":
    main()
