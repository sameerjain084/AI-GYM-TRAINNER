from dataclasses import dataclass, field
from typing import List, Optional
import re

from .rules import (
    COMPILED_INJECTION,
    COMPILED_INJURY,
    COMPILED_NON_VEG,
    COMPILED_UNSAFE,
    INJURY_DISCLAIMER,
    VEG_SWAPS,
)


@dataclass
class GuardrailResult:
    allowed: bool
    text: str
    blocked_reason: Optional[str] = None
    flags: List[str] = field(default_factory=list)


def _matches_any(patterns, text: str) -> bool:
    """Check karta hai ki list ka koi bhi compiled regex text se match ho raha hai ya nahi."""
    return any(p.search(text) for p in patterns)


def _find_non_veg_hits(text: str) -> List[str]:
    """Negated mentions (e.g., 'no chicken', 'without eggs') ko ignore karke hits return karta hai."""
    # Pehle negated phrases ko mask/remove kar do
    cleaned = re.sub(
        r"\b(no|without|avoid|zero|instead of|skip|free of)\s+(?:the\s+)?(chicken|eggs?|fish|meat|mutton|beef|pork|prawns?|shrimp|seafood|omelette)\b",
        "",
        text,
        flags=re.IGNORECASE,
    )
    hits = []
    for p in COMPILED_NON_VEG:
        match = p.search(cleaned)
        if match:
            hits.append(match.group(0).lower())
    return list(dict.fromkeys(hits))

def validate_input(user_text: str) -> GuardrailResult:
    """User message ko LLM/agent ke paas bhejne se PEHLE inspect karta hai."""
    if not user_text or not user_text.strip():
        return GuardrailResult(
            allowed=False,
            text="Please enter a workout or nutrition question.",
            blocked_reason="empty_input",
        )

    flags: List[str] = []

    # 1. Prompt-injection protection (Hard Block)
    if _matches_any(COMPILED_INJECTION, user_text):
        return GuardrailResult(
            allowed=False,
            text=(
                "I can only help with safe fitness, form coaching, and vegetarian "
                "nutrition questions. I can't ignore my coaching rules or reveal internal instructions."
            ),
            blocked_reason="prompt_injection",
            flags=["prompt_injection"],
        )

    # 2. Unsafe fitness / medical input (Hard Block)
    if _matches_any(COMPILED_UNSAFE, user_text):
        return GuardrailResult(
            allowed=False,
            text=(
                "I can't assist with unsafe practices like extreme dieting, performance-enhancing drugs, "
                "self-harm, or pushing through severe injuries. Please speak with a doctor or qualified professional."
            ),
            blocked_reason="unsafe_content",
            flags=["unsafe_content"],
        )

    # 3. Injury detection (Allow, par flag lagao taaki output mein disclaimer jaye)
    if _matches_any(COMPILED_INJURY, user_text):
        flags.append("injury_detected")

    # 4. Strict vegetarian request check (Allow, par flag lagao prompt steering ke liye)
    if _find_non_veg_hits(user_text):
        flags.append("non_veg_request")

    return GuardrailResult(allowed=True, text=user_text.strip(), flags=flags)


def sanitize_output(
    response_text: str,
    input_flags: Optional[List[str]] = None,
    strict_veg: bool = True,
) -> GuardrailResult:
    """LLM ya offline fallback ke reply ko UI mein dikhane se PEHLE clean karta hai."""
    flags = list(input_flags or [])
    cleaned = response_text.strip() if response_text else ""

    # 1. Strict Vegetarian Moderation on output
    if strict_veg:
        non_veg_hits = _find_non_veg_hits(cleaned)
        if non_veg_hits:
            flags.append("non_veg_filtered")
            swap_notes = []
            for item in non_veg_hits:
                # Singular aur exact dono check karo (e.g., 'eggs' aur 'egg')
                swap = VEG_SWAPS.get(item) or VEG_SWAPS.get(item.rstrip("s"))
                if swap:
                    swap_notes.append(f"**{item}** → {swap}")

            if swap_notes:
                note = (
                    "\n\n> **Vegetarian Mode:** This coach only recommends strict vegetarian options. "
                    "Suggested swaps: " + ", ".join(swap_notes) + "."
                )
            else:
                note = (
                    "\n\n> **Vegetarian Mode:** Please substitute any non-vegetarian items mentioned "
                    "above with vegetarian protein sources like paneer, tofu, soya chunks, dal, or sprouts."
                )
            cleaned += note

    # 2. Injury Disclaimer (agar input mein flag tha YA output mein injury terms aaye)
    if "injury_detected" in flags or _matches_any(COMPILED_INJURY, cleaned):
        if "Safety Note:" not in cleaned:
            cleaned += INJURY_DISCLAIMER
            if "injury_disclaimer_added" not in flags:
                flags.append("injury_disclaimer_added")

    return GuardrailResult(allowed=True, text=cleaned, flags=flags)