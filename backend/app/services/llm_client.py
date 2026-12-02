from typing import Any, Dict, Optional
from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class LLMClient:
    """Configurable LLM client with guaranteed deterministic fallback."""

    def __init__(self) -> None:
        self.settings = get_settings()

    @property
    def is_llm_enabled(self) -> bool:
        return (
            self.settings.LLM_PROVIDER.lower() == "openai"
            and bool(self.settings.OPENAI_API_KEY.strip())
        )

    def summarize(self, prompt: str, fallback_text: str) -> Dict[str, Any]:
        """Generate narrative summary via LLM if configured, else return deterministic fallback."""
        if not self.is_llm_enabled:
            return {"text": fallback_text, "llm_used": False, "provider": "deterministic"}

        try:
            from openai import OpenAI

            client = OpenAI(api_key=self.settings.OPENAI_API_KEY)
            resp = client.chat.completions.create(
                model=self.settings.LLM_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are AutoGuard AI, an ML reliability engineer. "
                            "Be concise, factual, never fabricate metrics, and distinguish correlation from causation."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=400,
            )
            content = resp.choices[0].message.content or fallback_text
            return {"text": content.strip(), "llm_used": True, "provider": "openai"}
        except Exception as exc:
            logger.warning(f"LLM call failed, falling back to deterministic mode: {exc}")
            return {"text": fallback_text, "llm_used": False, "provider": "deterministic_fallback"}
