import time
from services.config.workout_config import PROMPT
from services.agent.fallback import gemini_text_fallback, heuristic_voice_cue
from services.guardrails import sanitize_output
from services.observability import log_trace


class LLMCoach:
    def __init__(self, groq_client):
        self.client = groq_client
        self.history = []
        self.system_prompt = PROMPT

    def give_feedback(self, event, issue, exercise="workout"):
        t0 = time.perf_counter()
        prompt = f"Event: {event}"

        if issue:
            prompt += f" Form Issue: {issue}"

        messages = [
            {"role": "system", "content": self.system_prompt},
            *self.history[-10:],
            {"role": "user", "content": prompt},
        ]

        raw_text = ""
        provider = "none"
        trace_meta = {}

        # Layer 1: Groq (Primary)
        try:
            response = self.client.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=messages,
                temperature=0.4,
            )
            raw_text = (response.choices[0].message.content or "").strip()
            if raw_text:
                provider = "groq"
                if getattr(response, "usage", None):
                    in_tok = response.usage.prompt_tokens or 0
                    out_tok = response.usage.completion_tokens or 0
                    trace_meta = {
                        "model": "openai/gpt-oss-120b",
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "total_tokens": getattr(
                            response.usage, "total_tokens", in_tok + out_tok
                        ),
                    }
        except Exception as e:
            print(f"[Fallback] Groq voice coach failed: {e}")

        # Layer 2: Gemini (Backup API)
        if not raw_text:
            try:
                raw_text, trace_meta = gemini_text_fallback(
                    prompt, system_prompt=self.system_prompt
                )
                raw_text = raw_text.strip()
                if raw_text:
                    provider = "gemini"
            except Exception as e:
                print(f"[Fallback] Gemini voice coach failed: {e}")

        # Layer 3: Offline Heuristic Cue
        if not raw_text:
            raw_text = heuristic_voice_cue(event, exercise)
            provider = "offline"
            trace_meta = {"model": "offline-voice-cue"}

        # Output Guardrail (strict veg + injury disclaimer before TTS/history)
        out_check = sanitize_output(raw_text, strict_veg=True)
        safe_text = out_check.text
        self.history.append({"role": "assistant", "content": safe_text})

        # Observability Trace
        log_trace(
            name="voice_coach",
            user_input=prompt,
            output=safe_text,
            provider=provider,
            latency_ms=(time.perf_counter() - t0) * 1000,
            guardrail_flags=out_check.flags,
            metadata=trace_meta,
        )
        return safe_text