"""
End-to-end eval orchestrator: generate labels → evaluate → snapshot → diff.

Usage:
    python eval/run_eval.py
    python eval/run_eval.py --limit 5 --snapshot-tag smoke-test
    python eval/run_eval.py --skip-labels --snapshot-tag after-reranker
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run full eval pipeline and optionally compare snapshots."
    )
    parser.add_argument(
        "--skip-labels",
        action="store_true",
        help="Skip generate_labels.py; use the existing labels.json.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Pass --limit N to generate_labels.py for a quick smoke test.",
    )
    parser.add_argument(
        "--queries",
        default="eval/queries.jsonl",
        help="Path to queries JSONL (passed to generate_labels.py).",
    )
    parser.add_argument(
        "--labels",
        default="eval/labels.json",
        help="Path to labels JSON (default: eval/labels.json).",
    )
    parser.add_argument(
        "--snapshot-tag",
        default=None,
        metavar="TAG",
        help="Tag embedded in the snapshot filename, e.g. 'before-reranker'.",
    )
    parser.add_argument(
        "--snapshots-dir",
        default="eval/snapshots",
        help="Directory for snapshot files (default: eval/snapshots).",
    )
    return parser.parse_args()


def check_prerequisites(labels_path: str, skip_labels: bool):
    import os
    errors = []
    if not skip_labels and not os.environ.get("GEMINI_API_KEY"):
        errors.append("GEMINI_API_KEY environment variable is not set.")
    for path in ["data/products.jsonl", "data/faiss.index", "data/id_map.json"]:
        if not Path(path).exists():
            errors.append(f"Required file missing: {path}")
    if skip_labels and not Path(labels_path).exists():
        errors.append(
            f"--skip-labels was set but {labels_path} does not exist. "
            "Run without --skip-labels first."
        )
    if errors:
        print("\nPrerequisite check failed:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)


def run_generate_labels(labels_path: str, queries_path: str, limit=None):
    cmd = [
        sys.executable, "eval/generate_labels.py",
        "--labels", labels_path,
        "--queries", queries_path,
    ]
    if limit is not None:
        cmd += ["--limit", str(limit)]
    print(f"\n{'='*60}")
    print("STEP 1: Generating relevance labels")
    print(f"  Command: {' '.join(cmd)}")
    print(f"{'='*60}\n")
    subprocess.run(cmd, check=True)


def run_evaluate(labels_path: str, results_path: str):
    cmd = [
        sys.executable, "eval/evaluate.py",
        "--labels", labels_path,
        "--results", results_path,
    ]
    print(f"\n{'='*60}")
    print("STEP 2: Computing NDCG / MRR metrics")
    print(f"  Command: {' '.join(cmd)}")
    print(f"{'='*60}\n")
    subprocess.run(cmd, check=True)


def save_snapshot(results: dict, snapshots_dir: Path, tag: str | None) -> Path:
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    tag_part = f"_{tag}" if tag else ""
    snapshot_path = snapshots_dir / f"{ts}{tag_part}.json"
    with snapshot_path.open("w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSnapshot saved → {snapshot_path}")
    return snapshot_path


def find_previous_snapshot(snapshots_dir: Path, current: Path) -> Path | None:
    if not snapshots_dir.exists():
        return None
    candidates = sorted(
        [p for p in snapshots_dir.glob("*.json") if p != current],
        key=lambda p: p.name,
    )
    return candidates[-1] if candidates else None


def print_diff_table(previous: dict, current: dict):
    metrics = list(previous.get("summary", {}).keys())
    if not metrics:
        print("  (no summary metrics found in previous snapshot)")
        return
    print(f"\n{'='*70}")
    print("BEFORE vs AFTER COMPARISON")
    print(f"{'='*70}")
    print(f"{'Metric':<20} {'BEFORE':>12} {'AFTER':>12} {'Delta':>12}")
    print("-" * 70)
    for m in metrics:
        prev_p = previous["summary"][m]["pipeline"]
        curr_p = current["summary"][m]["pipeline"]
        delta = curr_p - prev_p
        delta_pct = (delta / prev_p * 100) if prev_p > 0 else 0
        print(f"{m:<20} {prev_p:>12.4f} {curr_p:>12.4f} {delta_pct:>+11.1f}%")
    print("=" * 70)
    prev_wins = previous.get("pipeline_wins", "?")
    curr_wins = current.get("pipeline_wins", "?")
    total = current.get("total_queries", "?")
    print(f"\nPipeline query wins: {prev_wins} → {curr_wins} (out of {total})")


def main():
    args = parse_args()
    labels_path = args.labels
    results_path = "eval/results.json"
    snapshots_dir = Path(args.snapshots_dir)

    check_prerequisites(labels_path, args.skip_labels)

    if args.skip_labels:
        print(f"\n--skip-labels: using existing {labels_path}")
    else:
        run_generate_labels(
            labels_path=labels_path,
            queries_path=args.queries,
            limit=args.limit,
        )

    run_evaluate(labels_path=labels_path, results_path=results_path)

    with open(results_path) as f:
        results = json.load(f)

    current_snapshot = save_snapshot(results, snapshots_dir, args.snapshot_tag)

    previous_path = find_previous_snapshot(snapshots_dir, current_snapshot)
    if previous_path:
        print(f"\nComparing against previous snapshot: {previous_path.name}")
        with previous_path.open() as f:
            previous = json.load(f)
        print_diff_table(previous, results)
    else:
        print("\n(No previous snapshot found — this is the baseline run.)")


if __name__ == "__main__":
    main()
