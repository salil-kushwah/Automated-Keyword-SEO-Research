"""Shared Google GenAI structured output helper with rate-limit backoff."""

from __future__ import annotations

import time
from typing import Any, Callable, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def default_genai_client_factory(api_key: str) -> genai.Client:
    """Create official Google GenAI SDK client."""
    return genai.Client(api_key=api_key)


def _is_retryable_gemini_error(exc: Exception) -> bool:
    """Return True on rate-limit (429 / RESOURCE_EXHAUSTED) or transient 503 errors."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (429, 503):
        return True
    msg = str(exc).upper()
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg


def generate_structured_json(
    *,
    prompt: str,
    schema: type[T],
    model_name: str,
    temperature: float,
    api_key: str | None,
    client: Any | None = None,
        client_factory: Callable[[str], Any] = default_genai_client_factory,
    max_retries: int = 3,
    backoff_base_sec: float = 5.0,
) -> tuple[T, Any]:
    """Call Gemini with Pydantic structured output and exponential backoff on 429s."""
    active_client = client
    if active_client is None:
        cleaned_key = (api_key or "").strip()
        if not cleaned_key:
            raise RuntimeError(
                "GEMINI_API_KEY is missing. Set it in .env before running uncached Gemini calls."
            )
        active_client = client_factory(cleaned_key)

    for attempt in range(max_retries + 1):
        try:
            response = active_client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            )
            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, schema):
                return parsed, active_client
            if isinstance(parsed, dict):
                return schema.model_validate(parsed), active_client
            return schema.model_validate_json(response.text), active_client
        except Exception as exc:  # noqa: BLE001 - retry transient Gemini quota/rate limits
            if not _is_retryable_gemini_error(exc) or attempt >= max_retries:
                raise
            time.sleep(backoff_base_sec * (2**attempt))

    raise RuntimeError("Unreachable Gemini retry state")

