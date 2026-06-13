"""
Unified LLM adapter supporting Groq, Mistral, and Anthropic.

Groq and Mistral both expose an OpenAI-compatible REST API, so we use the
`openai` SDK for those two and the `anthropic` SDK for Anthropic.
"""
import json

from .utils import get_logger, RateLimiter, retry_with_backoff
from .extraction.prompts import EXTRACTION_TOOL

logger = get_logger(__name__)

# Convert Anthropic tool schema → OpenAI function schema
_OPENAI_TOOL = {
    "type": "function",
    "function": {
        "name": EXTRACTION_TOOL["name"],
        "description": EXTRACTION_TOOL["description"],
        "parameters": EXTRACTION_TOOL["input_schema"],
    },
}


class LLMAdapter:
    """
    Thin adapter that provides two methods:
      - extract(system, user) → dict   (structured entity/relationship extraction)
      - complete(system, user) → str   (free-form text generation)

    Handles provider differences internally.
    """

    def __init__(self, config):
        self.config = config
        self.provider = config.llm_provider
        self._rate_limiter = RateLimiter(config.requests_per_minute)
        self._client = self._build_client()

    def _build_client(self):
        if self.provider == "anthropic":
            import anthropic
            return anthropic.Anthropic(api_key=self.config.anthropic_api_key)

        from openai import OpenAI
        if self.provider == "groq":
            return OpenAI(
                api_key=self.config.groq_api_key,
                base_url="https://api.groq.com/openai/v1",
            )
        if self.provider == "mistral":
            return OpenAI(
                api_key=self.config.mistral_api_key,
                base_url="https://api.mistral.ai/v1",
            )
        raise ValueError(f"Unknown LLM provider: {self.provider!r}. Choose groq, mistral, or anthropic.")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    @retry_with_backoff(max_retries=3, base_delay=2.0)
    def extract(self, system: str, user: str) -> dict:
        """Tool-use / function-calling extraction. Returns parsed dict."""
        self._rate_limiter.wait()
        if self.provider == "anthropic":
            return self._anthropic_extract(system, user)
        return self._openai_extract(system, user)

    @retry_with_backoff(max_retries=3, base_delay=2.0)
    def complete(self, system: str, user: str, max_tokens: int = 1024) -> str:
        """Plain-text generation."""
        self._rate_limiter.wait()
        if self.provider == "anthropic":
            return self._anthropic_complete(system, user, max_tokens)
        return self._openai_complete(system, user, max_tokens)

    # ------------------------------------------------------------------
    # Anthropic paths
    # ------------------------------------------------------------------

    def _anthropic_extract(self, system: str, user: str) -> dict:
        import anthropic
        response = self._client.messages.create(
            model=self.config.extraction_model,
            max_tokens=4096,
            tools=[EXTRACTION_TOOL],
            tool_choice={"type": "tool", "name": EXTRACTION_TOOL["name"]},
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        for block in response.content:
            if block.type == "tool_use":
                return block.input
        raise ValueError("Anthropic did not return a tool_use block")

    def _anthropic_complete(self, system: str, user: str, max_tokens: int) -> str:
        response = self._client.messages.create(
            model=self.config.summarization_model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return response.content[0].text.strip()

    # ------------------------------------------------------------------
    # OpenAI-compatible paths (Groq + Mistral)
    # ------------------------------------------------------------------

    def _openai_extract(self, system: str, user: str) -> dict:
        tool_choice = {
            "type": "function",
            "function": {"name": _OPENAI_TOOL["function"]["name"]},
        }
        # Mistral's compat layer accepts "any" instead of the typed dict
        if self.provider == "mistral":
            tool_choice = "any"

        response = self._client.chat.completions.create(
            model=self.config.extraction_model,
            max_tokens=4096,
            tools=[_OPENAI_TOOL],
            tool_choice=tool_choice,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        msg = response.choices[0].message
        if msg.tool_calls:
            return json.loads(msg.tool_calls[0].function.arguments)
        # Fallback: try parsing raw content as JSON
        try:
            return json.loads(msg.content or "{}")
        except json.JSONDecodeError:
            logger.warning("LLM did not return a tool call; returning empty extraction.")
            return {"entities": [], "relationships": []}

    def _openai_complete(self, system: str, user: str, max_tokens: int) -> str:
        response = self._client.chat.completions.create(
            model=self.config.summarization_model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return response.choices[0].message.content.strip()
