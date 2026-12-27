from services.config.workout_config import PROMPT
from services.agent.fallback import gemini_text_fallback, heuristic_voice_cue
from services.guardrails import sanitize_output


class LLMCoach:
    def __init__(self, groq_client):
        self.client = groq_client
        self.history = []
        self.system_prompt = PROMPT

    def give_feedback(self, event, issue, exercise="workout"):
        prompt = f"Event: {event}"

        if issue:
            prompt += f" Form Issue: {issue}"

        messages = [
            {"role": "system", "content": self.system_prompt},
            *self.history[-10:],
            {"role": "user", "content": prompt},
        ]

        raw_text = ""

        # Layer 1: Groq (Primary)
        try:
            response = self.client.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=messages,
                temperature=0.4,
            )
            raw_text = (response.choices[0].message.content or "").strip()
        except Exception as e:
            print(f"[Fallback] Groq voice coach failed: {e}")

        # Layer 2: Gemini (Backup API)
        if not raw_text:
            try:
                raw_text = gemini_text_fallback(
                    prompt, system_prompt=self.system_prompt
                ).strip()
            except Exception as e:
                print(f"[Fallback] Gemini voice coach failed: {e}")

        # Layer 3: Offline Heuristic Cue
        if not raw_text:
            raw_text = heuristic_voice_cue(event, exercise)

        # Output Guardrail (strict veg + injury disclaimer before TTS/history)
        safe_text = sanitize_output(raw_text, strict_veg=True).text
        self.history.append({"role": "assistant", "content": safe_text})
        return safe_text