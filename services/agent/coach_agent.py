import json
import os
import base64
from dotenv import load_dotenv
from groq import Groq

from services.agent.tools import TOOL_SCHEMAS, execute_tool
from services.agent.fallback import (
    gemini_text_fallback,
    gemini_vision_fallback,
    heuristic_offline_reply,
)

load_dotenv()

VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
MODEL_NAME = "openai/gpt-oss-120b"
MAX_TOOL_ROUNDS = 5

SYSTEM_PROMPT = """You are an expert, friendly Indian AI Gym Coach.
You have access to tools:
1. retrieve_context: Search exercise form cues, Indian nutrition, recovery, and safety.
2. log_workout: Save a completed workout to SQLite.
3. get_workout_history: Check the user's past workouts to track progress or suggest progressive overload.

Guidelines:
- AUTO-LOG: Whenever the user mentions completing an exercise in past tense (e.g., "aaj maine 3x15 squats maare", "did 2x20 pushups"), AUTOMATICALLY call log_workout immediately—do NOT wait for them to say "save kar de".
- DAY-WISE QUERIES: When the user asks about a specific day (e.g., "Monday ko kitne squats maare?"), call get_workout_history with a larger limit (e.g., 20) and match the weekday name from the results.
- STRICT DIET: If the user asks for vegetarian diet, NEVER include eggs, chicken, fish, or meat.
- Call tools whenever you need facts, workout history, or to save a workout.
- Do not call tools for simple greetings like "hi" or "thanks".
- Keep responses clear, practical, and encouraging.
"""


def get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY missing in .env file.")
    return Groq(api_key=api_key)


def analyze_diet_image(image_bytes: bytes, mime_type: str, user_question: str = "") -> str:
    """Analyze an uploaded diet/meal image: Groq Vision -> Gemini Vision -> Offline fallback."""
    prompt = (
        user_question.strip()
        or "Analyze this Indian meal/diet photo. Estimate approximate calories and macros (protein, carbs, fats), and suggest improvements for gym/muscle recovery."
    )

    # Layer 1: Groq Vision
    try:
        client = get_groq_client()
        b64_image = base64.b64encode(image_bytes).decode("utf-8")

        response = client.chat.completions.create(
            model=VISION_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{b64_image}"},
                        },
                    ],
                }
            ],
            temperature=0.4,
        )
        return response.choices[0].message.content or "Sorry, could not analyze the image."
    except Exception as e:
        print(f"[Fallback] Groq vision failed: {e}")

    # Layer 2: Gemini Vision
    try:
        return gemini_vision_fallback(image_bytes, mime_type, prompt)
    except Exception as e:
        print(f"[Fallback] Gemini vision failed: {e}")

    # Layer 3: Offline message
    return "⚠️ Abhi image analysis service busy hai. Thodi der baad dobara upload karke try karo!"


def _run_groq_agent(user_message: str, verbose: bool = True) -> str:
    """Run the Agentic loop on Groq: LLM -> optional tool calls -> final answer."""
    client = get_groq_client()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    for step in range(MAX_TOOL_ROUNDS):
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
            temperature=0.4,
        )

        msg = response.choices[0].message

        # Case 1: Groq ne koi tool call nahi maanga -> yehi final jawab hai
        if not msg.tool_calls:
            return msg.content or "Sorry, I couldn't generate a response."

        # Case 2: Groq ne tool(s) call karne ko bola -> pehle assistant message add karo
        messages.append(msg)

        for tool_call in msg.tool_calls:
            fn_name = tool_call.function.name
            fn_args = json.loads(tool_call.function.arguments or "{}")

            if verbose:
                print(f"[Agent Step {step + 1}] Calling tool: {fn_name}({fn_args})")

            tool_result = execute_tool(fn_name, fn_args)

            # Tool ka output Groq ko wapas bhejne ke liye format
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_result,
                }
            )

    return "Reached maximum tool steps without a final answer."


def run_coach_agent(user_message: str, verbose: bool = True) -> str:
    """Primary Groq -> Gemini Fallback -> Heuristic Offline Fallback."""
    # Layer 1: Groq (Primary)
    try:
        return _run_groq_agent(user_message, verbose=verbose)
    except Exception as e:
        if verbose:
            print(f"[Fallback] Groq agent failed: {e}")

    # Layer 2: Gemini (Backup API)
    try:
        return gemini_text_fallback(user_message, system_prompt=SYSTEM_PROMPT)
    except Exception as e:
        if verbose:
            print(f"[Fallback] Gemini agent failed: {e}")

    # Layer 3: Offline Heuristic (SQLite + ChromaDB RAG)
    return heuristic_offline_reply(user_message)


if __name__ == "__main__":
    test_query = "Hi, kaise ho?"
    print(f"User: {test_query}\n")
    reply = run_coach_agent(test_query)
    print("\nCoach:\n" + reply)