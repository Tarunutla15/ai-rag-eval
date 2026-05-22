#!/usr/bin/env python3
"""
RAG evaluation CLI.

Run from repository root (requires backend .env with API keys):

  cd backend && python -m eval.run --mode retrieval --dataset ../eval/dataset/example.json
  cd backend && python -m eval.run --mode all

Or from repo root with PYTHONPATH:

  PYTHONPATH=backend python eval/run.py --mode retrieval
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure backend app is importable
_REPO_ROOT = Path(__file__).resolve().parent.parent
_BACKEND = _REPO_ROOT / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def resolve_eval_path(path: str | Path, *, prefer_cwd: bool = True) -> Path:
    """
    Resolve dataset/report paths safely when run from backend/.

    Joining repo_root with '../eval/...' incorrectly resolves to parent of repo on Windows;
    try cwd first (for ../eval/dataset/... from backend), then repo-relative.
    """
    p = Path(path)
    if p.is_absolute():
        return p.resolve()

    candidates: list[Path] = []
    if prefer_cwd:
        candidates.append((Path.cwd() / p).resolve())
    candidates.append((_REPO_ROOT / p).resolve())
    # eval/dataset/foo.json from repo root when cwd is backend
    if p.parts and p.parts[0] != "..":
        candidates.append((_REPO_ROOT / "eval" / "dataset" / p.name).resolve())

    seen: set[Path] = set()
    for c in candidates:
        if c in seen:
            continue
        seen.add(c)
        if c.is_file() or c.is_dir():
            return c
    return candidates[0]


def _print_summary(result: dict) -> None:
    print("\n=== Evaluation summary ===")
    print(f"Type: {result.get('eval_type')}")
    if "aggregate_metrics" in result:
        for k, v in sorted(result["aggregate_metrics"].items()):
            print(f"  {k}: {v:.4f}")
    if "aggregate_retrieval" in result:
        print("Retrieval:")
        for k, v in sorted(result["aggregate_retrieval"].items()):
            print(f"  {k}: {v:.4f}")
    if "aggregate_generation" in result and result["aggregate_generation"]:
        print("Generation:")
        for k, v in sorted(result["aggregate_generation"].items()):
            print(f"  {k}: {v:.4f}")
    if "stage_summary" in result:
        print("Latency (p95 ms):")
        for stage, stats in sorted(result["stage_summary"].items()):
            print(f"  {stage}: p95={stats.get('p95_ms')} mean={stats.get('mean_ms')}")

    if result.get("eval_type") == "retrieval":
        rows = result.get("per_query") or []
        zero_hits = [r for r in rows if not r.get("skipped") and r.get("num_hits", 0) == 0]
        if zero_hits:
            ids = ", ".join(r.get("case_id", "?") for r in zero_hits)
            print(
                f"\n⚠ {len(zero_hits)} case(s) returned 0 chunks ({ids}): "
                "check document_ids in the dataset match ingested PDFs (GET /documents/)."
            )
        scored = [r for r in rows if not r.get("skipped") and r.get("num_hits", 0) > 0]
        if scored:
            print(f"✓ {len(scored)} case(s) retrieved chunks successfully.")


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG offline evaluation")
    parser.add_argument(
        "--mode",
        choices=["retrieval", "rag", "latency", "all"],
        default="retrieval",
        help="Evaluation mode",
    )
    parser.add_argument(
        "--dataset",
        default=str(_REPO_ROOT / "eval" / "dataset" / "example.json"),
        help="Path to JSON benchmark dataset",
    )
    parser.add_argument(
        "--output-dir",
        default=str(_REPO_ROOT / "eval" / "reports"),
        help="Directory for JSON reports",
    )
    parser.add_argument("--tags", nargs="*", help="Only run cases with these tags")
    parser.add_argument("--k", nargs="*", type=int, default=[1, 3, 5, 10], help="K values for @k metrics")
    parser.add_argument("--rerank", action="store_true", help="Enable LLM reranker during retrieval eval")
    parser.add_argument(
        "--skip-generation",
        action="store_true",
        help="Skip answer generation and LLM-judge (retrieval + latency only)",
    )
    parser.add_argument("--top-k", type=int, default=45, help="Initial retrieval pool size")
    args = parser.parse_args()

    from eval.config import EvalConfig
    from eval.dataset.loader import EvalDataset
    from eval.runners.latency_eval import run_latency_eval, write_latency_report
    from eval.runners.rag_eval import run_rag_eval, write_rag_report
    from eval.runners.retrieval_eval import run_retrieval_eval, write_report

    dataset_path = resolve_eval_path(args.dataset)
    if not dataset_path.is_file():
        print(
            f"Dataset not found: {dataset_path}\n"
            f"  Tried from cwd ({Path.cwd()}) and repo root ({_REPO_ROOT}).\n"
            f"  Example: --dataset ../eval/dataset/my_benchmark.json\n"
            f"  (note the space after --dataset)",
            file=sys.stderr,
        )
        return 1

    output_dir = resolve_eval_path(args.output_dir, prefer_cwd=False)
    if not output_dir.is_dir():
        output_dir.mkdir(parents=True, exist_ok=True)

    config = EvalConfig(
        dataset_path=str(dataset_path),
        output_dir=str(output_dir),
        k_values=args.k,
        enable_reranker=args.rerank,
        initial_top_k=args.top_k,
        run_generation_eval=not args.skip_generation,
    )

    dataset = EvalDataset.load(dataset_path).filter_tags(args.tags)
    print(f"Loaded {len(dataset.cases)} cases from {dataset_path}")

    modes = ["retrieval", "rag", "latency"] if args.mode == "all" else [args.mode]
    exit_code = 0

    try:
        if "retrieval" in modes:
            print("\n--- Retrieval evaluation ---")
            res = run_retrieval_eval(dataset, config)
            path = write_report(res, config.output_dir)
            _print_summary(res)
            print(f"Report: {path}")

        if "rag" in modes and config.run_generation_eval:
            print("\n--- RAG (retrieval + generation) evaluation ---")
            res = run_rag_eval(dataset, config)
            path = write_rag_report(res, config.output_dir)
            _print_summary(res)
            print(f"Report: {path}")

        if "latency" in modes:
            print("\n--- Latency profiling ---")
            res = run_latency_eval(dataset, config)
            path = write_latency_report(res, config.output_dir)
            _print_summary(res)
            print(f"Report: {path}")

    except Exception as e:
        print(f"Evaluation failed: {e}", file=sys.stderr)
        raise

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
