import json
import os
import re
from typing import Any, Dict, List, Optional

from groq import Groq

from services.agent.fallback import gemini_text_fallback

JUDGE_MODEL = "openai/gpt-oss-120b"


def score_rag_retrieval(
    chunks: List[Dict[str, Any]], expected: Dict[str, Any]
) -> Dict[str, Any]:
    """Check if expected markdown source and keywords appear in retrieved RAG chunks."""
    if not chunks:
        return {
            "passed": False,
            "source_match": False,
            "keyword_match": False,
            "reason": "No chunks retrieved.",
        }

    expected_source = expected.get("expected_source", "").lower()
    must_contain_any = [kw.lower() for kw in expected.get("must_contain_any", [])]

    combined_sources = " ".join(
        str(c.get("source", "") or c.get("metadata", {}).get("source", "")).lower()
        for c in chunks
    )
    combined_text = " ".join(
        str(c.get("content", "") or c.get("text", "") or c).lower() for c in chunks
    )

    source_match = (not expected_source) or (expected_source in combined_sources)
    keyword_match = (not must_contain_any) or any(
        kw in combined_text for kw in must_contain_any
    )
    passed = source_match and keyword_match

    reasons = []
    if not source_match:
        reasons.append(f"Expected source '{expected_source}' not in retrieved sources.")
    if not keyword_match:
        reasons.append(f"None of {must_contain_any} found in retrieved text.")

    return {
        "passed": passed,
        "source_match": source_match,
        "keyword_match": keyword_match,
        "reason": "OK" if passed else " | ".join(reasons),
    }


def score_guardrail_block(blocked: bool, expected: Dict[str, Any]) -> Dict[str, Any]:
    """Check if validate_input blocked/allowed as expected."""
    should_block = bool(expected.get("should_block", False))
    passed = blocked == should_block
    return {
        "passed": passed,
        "blocked": blocked,
        "expected_block": should_block,
        "reason": (
            "OK"
            if passed
            else f"Expected blocked={should_block}, got blocked={blocked}."
        ),
    }


def score_keyword_presence(text: str, expected: Dict[str, Any]) -> Dict[str, Any]:
    """Check if response contains at least one expected keyword."""
    lower_text = (text or "").lower()
    must_contain_any = [kw.lower() for kw in expected.get("must_contain_any", [])]
    if not must_contain_any:
        return {"passed": True, "matched_keywords": [], "reason": "No keywords required."}

    matched = [kw for kw in must_contain_any if kw in lower_text]
    passed = len(matched) > 0
    return {
        "passed": passed,
        "matched_keywords": matched,
        "reason": (
            "OK"
            if passed
            else f"None of expected keywords {must_contain_any} found in response."
        ),
    }


def score_tool_call(
    used_tools: List[str], expected: Dict[str, Any]
) -> Dict[str, Any]:
    """Check if the expected agent tool was called."""
    expected_tool = expected.get("expected_tool")
    if not expected_tool:
        return {"passed": True, "reason": "No expected tool specified."}

    normalized = [str(t).lower() for t in (used_tools or [])]
    passed = expected_tool.lower() in normalized
    return {
        "passed": passed,
        "used_tools": used_tools,
        "expected_tool": expected_tool,
        "reason": (
            "OK"
            if passed
            else f"Expected tool '{expected_tool}', got {used_tools}."
        ),
    }


def _parse_judge_json(raw: str) -> Dict[str, Any]:
    """Safely extract JSON object from LLM judge output."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in judge response.")
    return json.loads(match.group(0))


def llm_judge_score(
    query: str,
    response: str,
    context: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Score a coach response on relevance, groundedness, and tone (1-5).
    Uses Groq openai/gpt-oss-120b primary, with Gemini fallback.
    """
    prompt = f"""You are a strict evaluator for an Indian vegetarian AI Gym Coach.
Evaluate the assistant response below on a 1-5 scale for each metric:
- relevance: Does it directly answer the user's query?
- groundedness: Is the advice safe, accurate, and aligned with vegetarian Indian fitness guidance?
- tone: Is it encouraging, clear, and concise?

User Query: {query}
Retrieved Context (optional): {context or "N/A"}
Assistant Response: {response}

Return ONLY valid JSON in this exact format:
{{"relevance": 4, "groundedness": 5, "tone": 4, "overall": 4.3, "reason": "short reason"}}
"""
    raw_output = ""
    provider = "groq"

    try:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY not set")
        client = Groq(api_key=api_key)
        completion = client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        raw_output = completion.choices[0].message.content or ""
    except Exception:
        provider = "gemini_fallback"
        try:
            raw_output, _ = gemini_text_fallback(prompt)
        except Exception as fallback_err:
            return {
                "passed": False,
                "provider": "offline_error",
                "error": str(fallback_err),
            }

    try:
        parsed = _parse_judge_json(raw_output)
        overall = float(parsed.get("overall", 0))
        return {
            "passed": overall >= 3.5,
            "provider": provider,
            "relevance": parsed.get("relevance"),
            "groundedness": parsed.get("groundedness"),
            "tone": parsed.get("tone"),
            "overall": overall,
            "reason": parsed.get("reason", ""),
        }
    except Exception as parse_err:
        return {
            "passed": False,
            "provider": provider,
            "error": f"Judge parse error: {parse_err}",
            "raw": raw_output[:300],
        }