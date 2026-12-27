import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
load_dotenv()

LOG_DIR = Path("logs")
LOG_FILE = LOG_DIR / "traces.jsonl"

# Optional Langfuse init (keys na hon toh None rahega, app crash nahi hogi)
_langfuse = None
if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
    try:
        from langfuse import Langfuse

        _langfuse = Langfuse(
            public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
            secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
            host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"),
        )
    except Exception as e:
        print(f"[Observability] Langfuse init skipped: {e}")


def log_trace(
    name: str,
    user_input: str,
    output: str,
    provider: str,
    latency_ms: float,
    guardrail_flags: Optional[List[str]] = None,
    blocked_reason: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Har LLM/agent call ko local JSONL file aur (agar configured ho) Langfuse mein log karta hai."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "name": name,
        "provider": provider,  # "groq" | "gemini" | "offline" | "blocked"
        "latency_ms": round(latency_ms, 2),
        "guardrail_flags": guardrail_flags or [],
        "blocked_reason": blocked_reason,
        "input_preview": user_input[:200],
        "output_preview": output[:200],
        "metadata": metadata or {},
    }

    # 1. Local JSONL Logging (offline-safe)
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"[Observability] Local log failed: {e}")

    # 2. Optional Langfuse Trace (generation type for tokens & cost tracking)
    if _langfuse is not None:
        try:
            meta = metadata or {}
            model_name = meta.get("model", provider)
            usage = None
            if any(k in meta for k in ("input_tokens", "output_tokens", "total_tokens")):
                in_tok = int(meta.get("input_tokens", 0))
                out_tok = int(meta.get("output_tokens", 0))
                total_tok = int(meta.get("total_tokens", in_tok + out_tok))
                usage = {
                    "input": in_tok,
                    "output": out_tok,
                    "total": total_tok,
                }

            with _langfuse.start_as_current_observation(
                as_type="generation",
                name=name,
                model=model_name,
                input=user_input,
                usage_details=usage,
                metadata={
                    "provider": provider,
                    "latency_ms": round(latency_ms, 2),
                    "guardrail_flags": guardrail_flags or [],
                    "blocked_reason": blocked_reason,
                    **meta,
                },
            ) as obs:
                obs.update(output=output)
            _langfuse.flush()
        except Exception as e:
            print(f"[Observability] Langfuse trace failed: {e}")