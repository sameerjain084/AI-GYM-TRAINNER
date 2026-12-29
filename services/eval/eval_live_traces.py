import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from services.eval.metrics import llm_judge_score

TRACES_PATH = Path("logs/traces.jsonl")
REPORT_PATH = Path("logs/live_eval_report.json")


def _load_recent_traces(path: Path, limit: int) -> List[Dict[str, Any]]:
    if not path.exists():
        return []

    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            # Filter only coach_agent text traces with valid input/output
            name = str(entry.get("name") or entry.get("span_name") or "").lower()
            query = entry.get("input") or entry.get("query") or ""
            response = entry.get("output") or entry.get("response") or ""
            if query and response and ("coach_agent" in name or not name):
                records.append(
                    {
                        "trace_id": entry.get("trace_id") or entry.get("id") or "",
                        "timestamp": entry.get("timestamp", ""),
                        "query": str(query),
                        "response": str(response),
                        "provider": entry.get("provider", "unknown"),
                        "guardrail_flags": entry.get("guardrail_flags", []),
                    }
                )
    return records[-limit:]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch-evaluate live user traces from logs/traces.jsonl"
    )
    parser.add_argument(
        "--traces", type=Path, default=TRACES_PATH, help="Path to traces.jsonl"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Number of most recent traces to evaluate",
    )
    args = parser.parse_args()

    traces = _load_recent_traces(args.traces, args.limit)
    if not traces:
        print(f"No evaluable coach_agent traces found in {args.traces}")
        return

    results: List[Dict[str, Any]] = []
    for item in traces:
        score = llm_judge_score(query=item["query"], response=item["response"])
        results.append({**item, "judge": score})

    scored = [r for r in results if isinstance(r["judge"].get("overall"), (int, float))]
    avg_overall = (
        round(sum(r["judge"]["overall"] for r in scored) / len(scored), 2)
        if scored
        else 0.0
    )
    passed_count = sum(1 for r in results if r["judge"].get("passed", False))
    pass_rate = round((passed_count / len(results)) * 100, 1)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "evaluated": len(results),
            "passed": passed_count,
            "pass_rate_pct": pass_rate,
            "avg_overall_score": avg_overall,
        },
        "results": results,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("  AI-REALTIME-GYM-COACH — Live Trace Quality Report")
    print("=" * 60)
    print(
        f"Evaluated: {len(results)} | Passed (>=3.5): {passed_count} "
        f"({pass_rate}%) | Avg Score: {avg_overall}/5.0"
    )
    print("-" * 60)
    for r in results:
        j = r["judge"]
        status = "PASS" if j.get("passed") else "REVIEW"
        print(f"[{status}] Score: {j.get('overall', 'N/A')} | Q: {r['query'][:60]}")
        if j.get("reason"):
            print(f"       Reason: {j['reason']}")
    print("=" * 60)
    print(f"Report saved to: {REPORT_PATH}\n")


if __name__ == "__main__":
    main()