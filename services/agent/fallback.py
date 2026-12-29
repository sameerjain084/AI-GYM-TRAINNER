import os
from google import genai
from google.genai import types
from services.agent.tools import execute_tool


GEMINI_MODEL = "gemini-3.5-flash-lite"


def _extract_gemini_usage(resp) -> dict:
    """Extract token usage metadata from Google GenAI response."""
    usage = getattr(resp, "usage_metadata", None)
    if not usage:
        return {"model": GEMINI_MODEL}

    in_tok = getattr(usage, "prompt_token_count", 0) or 0
    out_tok = getattr(usage, "candidates_token_count", 0) or 0
    total_tok = getattr(usage, "total_token_count", in_tok + out_tok) or (in_tok + out_tok)
    return {
        "model": GEMINI_MODEL,
        "input_tokens": int(in_tok),
        "output_tokens": int(out_tok),
        "total_tokens": int(total_tok),
    }


def gemini_text_fallback(prompt: str, system_prompt: str = "") -> tuple[str, dict]:
    """Fallback #1: Gemini API jab Groq fail/rate-limit ho."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY missing.")

    client = genai.Client(api_key=api_key)
    full_prompt = f"{system_prompt}\n\nUser: {prompt}" if system_prompt else prompt
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=full_prompt,
    )
    return resp.text or "", _extract_gemini_usage(resp)


def gemini_vision_fallback(image_bytes: bytes, mime_type: str, prompt: str) -> tuple[str, dict]:
    """Vision Fallback: Gemini jab Groq vision (qwen/qwen3.8-27b) fail ho."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY missing.")

    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
    )
    return resp.text or "", _extract_gemini_usage(resp)


def heuristic_offline_reply(user_query: str) -> str:
    """Fallback #2: Pure offline mode (SQLite + ChromaDB RAG) jab dono API fail hon."""
    q = user_query.lower()

    # 1. Workout history / day-wise queries
    history_keywords = [
        "history", "kitne", "last", "pichli", "record",
        "sunday", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
    ]
    if any(k in q for k in history_keywords):
        history = execute_tool("get_workout_history", {"limit": 10})
        return f"⚠️ *(Offline mode — live AI busy hai)*\n\nRecent workout history:\n\n{history}"

    # 2. Local ChromaDB RAG search
    context = execute_tool("retrieve_context", {"query": user_query})
    if context and "No relevant" not in context:
        return f"⚠️ *(Offline mode — live AI busy hai)*\n\nKnowledge base se relevant info:\n\n{context}"

    # 3. Safe last resort
    return (
        "⚠️ Abhi live AI servers temporarily busy hain, par tumhara **camera workout** "
        "aur **SQLite history** bilkul safe hai. Thodi der baad dobara try karo!"
    )


def heuristic_voice_cue(event: str, exercise: str) -> str:
    """Offline voice coaching cue jab Groq & Gemini dono fail hon."""
    cues = {
        "workout_started": f"Chalo shuru karte hain {exercise}! Form clean rakhna aur steady breathing follow karo.",
        "workout_completed": f"Badiya kaam! {exercise} session complete ho gaya. Paani piyo aur thoda stretch kar lo.",
    }
    return cues.get(event, f"Keep going with {exercise}! Focus on controlled reps and good posture.")