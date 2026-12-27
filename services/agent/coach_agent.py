import json
import os
import base64
from dotenv import load_dotenv
from groq import Groq

from services.agent.tools import TOOL_SCHEMAS, execute_tool
from services.guardrails import sanitize_output, validate_input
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
    """Analyze an uploaded diet/meal image: Input Guardrail -> Groq Vision -> Gemini Vision -> Offline -> Output Guardrail."""
    # Optional user question ho toh usko pehle validate karo
    input_flags = []
    clean_question = user_question.strip()

    if clean_question:
        in_check = validate_input(clean_question)
        if not in_check.allowed:
            return in_check.text
        clean_question = in_check.text
        input_flags = in_check.flags

    prompt = (
        clean_question
        or "Analyze this Indian meal/diet photo. Estimate approximate calories and macros (protein, carbs, fats), and suggest improvements for gym/muscle recovery."
    )
    prompt += (
        "\n\n[Diet Rule: Keep all meal suggestions strictly vegetarian. "
        "Suggest Indian vegetarian alternatives (paneer, tofu, soya chunks, dal, sprouts) if needed.]"
    )

    raw_reply = ""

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
        raw_reply = response.choices[0].message.content or ""
    except Exception as e:
        print(f"[Fallback] Groq vision failed: {e}")

    # Layer 2: Gemini Vision
    if not raw_reply:
        try:
            raw_reply = gemini_vision_fallback(image_bytes, mime_type, prompt)
        except Exception as e:
            print(f"[Fallback] Gemini vision failed: {e}")

    # Layer 3: Offline message
    if not raw_reply:
        return "⚠️ Abhi image analysis service busy hai. Thodi der baad dobara upload karke try karo!"

    # Output Guardrail
    out_check = sanitize_output(raw_reply, input_flags=input_flags, strict_veg=True)
    return out_check.text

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
    """Guardrails (Input) -> Groq -> Gemini -> Offline Heuristic -> Guardrails (Output)."""
    # 1. INPUT GUARDRAIL (LLM call se PEHLE)
    in_check = validate_input(user_message)
    if not in_check.allowed:
        if verbose:
            print(f"[Guardrail] Blocked input: {in_check.blocked_reason}")
        return in_check.text

    # 2. Prompt steering agar user ne non-veg manga hai
    prompt_to_send = in_check.text
    if "non_veg_request" in in_check.flags:
        prompt_to_send += (
            "\n\n[System Note: The user follows a STRICT VEGETARIAN diet. "
            "Do NOT recommend meat, fish, poultry, or eggs. Suggest Indian vegetarian alternatives instead.]"
        )

    # 3. Existing 3-Tier Execution (raw_reply mein store karo)
    raw_reply = ""
    try:
        raw_reply = _run_groq_agent(prompt_to_send, verbose=verbose)
    except Exception as e:
        if verbose:
            print(f"[Fallback] Groq agent failed: {e}")

    if not raw_reply:
        try:
            raw_reply = gemini_text_fallback(prompt_to_send, system_prompt=SYSTEM_PROMPT)
        except Exception as e:
            if verbose:
                print(f"[Fallback] Gemini agent failed: {e}")

    if not raw_reply:
        raw_reply = heuristic_offline_reply(in_check.text)

    # 4. OUTPUT GUARDRAIL (UI ko return karne se PEHLE)
    out_check = sanitize_output(raw_reply, input_flags=in_check.flags, strict_veg=True)
    if verbose and out_check.flags:
        print(f"[Guardrail] Output flags: {out_check.flags}")

    return out_check.text


if __name__ == "__main__":
    test_query = "Hi, kaise ho?"
    print(f"User: {test_query}\n")
    reply = run_coach_agent(test_query)
    print("\nCoach:\n" + reply)