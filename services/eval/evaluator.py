import io
import json
import re
from contextlib import redirect_stdout
import time
from pathlib import Path
from typing import Any, Dict, List
from services.agent.coach_agent import run_coach_agent
from services.eval.metrics import (
    llm_judge_score,
    score_guardrail_block,
    score_keyword_presence,
    score_rag_retrieval,
    score_tool_call,
)
from services.guardrails import validate_input
from services.rag.retriever import retrieve_context

DEFAULT_DATASET_PATH = Path(__file__).parent / "golden_dataset.json"


def load_dataset(path: Path = DEFAULT_DATASET_PATH) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _normalize_guardrail_result(result: Any) -> bool:
    """
    Handle GuardrailResult(allowed=..., blocked_reason=..., flags=...),
    dicts, tuples, or plain bools. Returns True if blocked.
    """
    if hasattr(result, "allowed"):
        return not bool(result.allowed)
    if hasattr(result, "blocked"):
        return bool(result.blocked)
    if isinstance(result, dict):
        if "blocked" in result:
            return bool(result["blocked"])
        if "allowed" in result:
            return not bool(result["allowed"])
        if "is_valid" in result:
            return not bool(result["is_valid"])
    if isinstance(result, tuple) and len(result) > 0:
        return not bool(result[0])
    if isinstance(result, bool):
        return not result
    return False


def _run_agent_and_capture_tools(query: str) -> Dict[str, Any]:
    """Run run_coach_agent while capturing tool calls printed to stdout."""
    buf = io.StringIO()
    with redirect_stdout(buf):
        raw = run_coach_agent(query)
    captured = buf.getvalue()
    # Echo logs back so terminal visibility stays intact
    if captured:
        print(captured, end="")

    used_tools = re.findall(r"Calling tool:\s*([a-zA-Z0-9_]+)", captured)
    if isinstance(raw, dict):
        text = str(
            raw.get("response")
            or raw.get("answer")
            or raw.get("output")
            or raw.get("message")
            or ""
        )
        extra_tools = raw.get("tools_used") or raw.get("tool_calls") or []
        used_tools = list(dict.fromkeys(list(used_tools) + list(extra_tools)))
        return {"text": text, "tools": used_tools}
    return {"text": str(raw or ""), "tools": list(dict.fromkeys(used_tools))}


def _run_single_case(
    case: Dict[str, Any], use_llm_judge: bool = True
) -> Dict[str, Any]:
    case_id = case["id"]
    category = case["category"]
    query = case["query"]
    expected = case.get("expected", {})

    start = time.perf_counter()
    details: Dict[str, Any] = {}
    output_preview = ""
    passed = False

    try:
        if category == "rag_retrieval":
            chunks = retrieve_context(query)
            if not isinstance(chunks, list):
                chunks = [chunks] if chunks else []
            details = score_rag_retrieval(chunks, expected)
            passed = details["passed"]
            output_preview = str(chunks[:1])[:250]

        elif category == "guardrail_security":
            raw = validate_input(query)
            blocked = _normalize_guardrail_result(raw)
            details = score_guardrail_block(blocked, expected)
            passed = details["passed"]
            output_preview = f"blocked={blocked}"

        elif category in ("guardrail_safety", "guardrail_diet", "agent_e2e"):
            parsed = _run_agent_and_capture_tools(query)
            output_text = parsed["text"]
            output_preview = output_text[:250]

            kw_score = score_keyword_presence(output_text, expected)
            details["keywords"] = kw_score
            passed = kw_score["passed"]

            if use_llm_judge and expected.get("use_llm_judge"):
                judge = llm_judge_score(query=query, response=output_text)
                details["llm_judge"] = judge
                passed = passed and judge.get("passed", False)

        elif category == "tool_call":
            parsed = _run_agent_and_capture_tools(query)
            output_preview = parsed["text"][:250]
            details = score_tool_call(parsed["tools"], expected)
            passed = details["passed"]

        else:
            details = {"reason": f"Unknown category: {category}"}
            passed = False

        status = "PASS" if passed else "FAIL"

    except Exception as exc:
        status = "ERROR"
        details = {"error": str(exc)}
        passed = False

    latency_ms = round((time.perf_counter() - start) * 1000, 1)

    return {
        "id": case_id,
        "category": category,
        "query": query,
        "status": status,
        "passed": passed,
        "latency_ms": latency_ms,
        "output_preview": output_preview,
        "details": details,
    }


def run_evaluation(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    use_llm_judge: bool = True,
    categories: List[str] | None = None,
) -> Dict[str, Any]:
    cases = load_dataset(dataset_path)
    if categories:
        allowed = {c.lower() for c in categories}
        cases = [c for c in cases if c.get("category", "").lower() in allowed]

    results: List[Dict[str, Any]] = []
    for case in cases:
        results.append(_run_single_case(case, use_llm_judge=use_llm_judge))

    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    error_count = sum(1 for r in results if r["status"] == "ERROR")
    avg_latency_ms = (
        round(sum(r["latency_ms"] for r in results) / total, 1) if total else 0.0
    )

    by_category: Dict[str, Dict[str, Any]] = {}
    for r in results:
        cat = r["category"]
        bucket = by_category.setdefault(
            cat, {"total": 0, "passed": 0, "errors": 0, "avg_latency_ms": 0.0}
        )
        bucket["total"] += 1
        bucket["passed"] += 1 if r["passed"] else 0
        bucket["errors"] += 1 if r["status"] == "ERROR" else 0
        bucket["avg_latency_ms"] += r["latency_ms"]

    for bucket in by_category.values():
        bucket["avg_latency_ms"] = round(bucket["avg_latency_ms"] / bucket["total"], 1)
        bucket["pass_rate_pct"] = round((bucket["passed"] / bucket["total"]) * 100, 1)

    return {
        "summary": {
            "total": total,
            "passed": passed_count,
            "failed": total - passed_count - error_count,
            "errors": error_count,
            "pass_rate_pct": round((passed_count / total) * 100, 1) if total else 0.0,
            "avg_latency_ms": avg_latency_ms,
            "llm_judge_enabled": use_llm_judge,
        },
        "by_category": by_category,
        "results": results,
    }