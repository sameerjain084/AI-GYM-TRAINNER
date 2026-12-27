from services.config.workout_config import PROMPT
from services.agent.fallback import gemini_text_fallback, heuristic_voice_cue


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

        # Layer 1: Groq (Primary)
        try:
            response = self.client.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=messages,
                temperature=0.4,
            )
            text = response.choices[0].message.content.strip()
            self.history.append({"role": "assistant", "content": text})
            return text
        except Exception as e:
            print(f"[Fallback] Groq voice coach failed: {e}")

        # Layer 2: Gemini (Backup API)
        try:
            text = gemini_text_fallback(prompt, system_prompt=self.system_prompt).strip()
            if text:
                self.history.append({"role": "assistant", "content": text})
                return text
        except Exception as e:
            print(f"[Fallback] Gemini voice coach failed: {e}")

        # Layer 3: Offline Heuristic Cue
        text = heuristic_voice_cue(event, exercise)
        self.history.append({"role": "assistant", "content": text})
        return text