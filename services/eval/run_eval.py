import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from services.eval.evaluator import DEFAULT_DATASET_PATH, run_evaluation

REPORT_PATH = Path("logs/eval_report.json")


def _print_report(report: dict) -> None:
    summary = report["summary"]
    print("\n" + "=" * 60)
    print("  AI-REALTIME-GYM-COACH — LLM Evaluation Summary")
    print("=" * 60)
    print(
        f"Total: {summary['total']} | Passed: {summary['passed']} | "
        f"Failed: {summary['failed']} | Errors: {summary['errors']}"
    )
    print(
        f"Pass Rate: {summary['pass_rate_pct']}% | "
        f"Avg Latency: {summary['avg_latency_ms']} ms | "
        f"LLM Judge: {summary['llm_judge_enabled']}"
    )
    print("-" * 60)
    print(f"{'Category':<22} {'Pass/Total':<12} {'Rate':<8} {'Avg Latency'}")
    print("-" * 60)
    for cat, stats in report["by_category"].items():
        ratio = f"{stats['passed']}/{stats['total']}"
        print(
            f"{cat:<22} {ratio:<12} {stats['pass_rate_pct']:>5}%   "
            f"{stats['avg_latency_ms']:>7} ms"
        )
    print("=" * 60)

    non_passing = [r for r in report["results"] if not r["passed"]]
    if non_passing:
        print("\nFailed / Errored Cases:")
        for item in non_passing:
            print(f"  - [{item['status']}] {item['id']} ({item['category']})")
            print(f"    Query  : {item['query']}")
            print(f"    Details: {item['details']}")
    else:
        print("\nAll test cases passed!")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Step 5 LLM Evaluation for AI-REALTIME-GYM-COACH"
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to golden_dataset.json",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Skip LLM-as-a-Judge calls (deterministic checks only)",
    )
    parser.add_argument(
        "--category",
        nargs="+",
        default=None,
        help="Optional category filter (e.g., --category rag_retrieval guardrail_security)",
    )
    args = parser.parse_args()

    report = run_evaluation(
        dataset_path=args.dataset,
        use_llm_judge=not args.fast,
        categories=args.category,
    )
    report["generated_at"] = datetime.now(timezone.utc).isoformat()

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    _print_report(report)
    print(f"\nFull report saved to: {REPORT_PATH}\n")


if __name__ == "__main__":
    main()