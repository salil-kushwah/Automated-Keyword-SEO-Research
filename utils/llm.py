"""Shared Google GenAI structured output helper with rate-limit backoff and model fallback."""

from __future__ import annotations

import time
from typing import Any, Callable, Sequence, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class GeminiDailyQuotaError(RuntimeError):
    """Raised when all configured Gemini models hit their daily quota (RPD)."""


def default_genai_client_factory(api_key: str) -> genai.Client:
    """Create official Google GenAI SDK client with a 30s request timeout."""
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=30_000))


def is_daily_quota_error(exc: Exception) -> bool:
    """Return True when Gemini daily per-model quota (RPD) is exhausted."""
    msg = str(exc)
    msg_lower = msg.lower()
    return (
        "GenerateRequestsPerDay" in msg
        or "per day limit exceeded" in msg_lower
        or "daily limit" in msg_lower
    )


_is_daily_quota_error = is_daily_quota_error


def _is_retryable_gemini_error(exc: Exception) -> bool:
    """Return True on rate-limit (429 / RESOURCE_EXHAUSTED), timeout, or 503 errors."""
    if isinstance(exc, TimeoutError):
        return True
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (429, 503):
        return True
    msg = str(exc).upper()
    return (
        "429" in msg
        or "RESOURCE_EXHAUSTED" in msg
        or "503" in msg
        or "TIMEOUT" in msg
        or "TIMED OUT" in msg
    )


def generate_structured_json(
    *,
    prompt: str,
    schema: type[T],
    model_name: str,
    temperature: float,
    api_key: str | None,
    client: Any | None = None,
    client_factory: Callable[[str], Any] = default_genai_client_factory,
    fallback_models: Sequence[str] | None = None,
    exhausted_models: set[str] | None = None,
    used_model_out: list[str] | None = None,
    max_retries: int = 3,
    backoff_base_sec: float = 5.0,
) -> tuple[T, Any]:
    """Call Gemini with Pydantic structured output, exponential backoff, and RPD model fallback."""
    active_client = client
    if active_client is None:
        cleaned_key = (api_key or "").strip()
        if not cleaned_key:
            raise RuntimeError(
                "GEMINI_API_KEY is missing. Set it in .env before running uncached Gemini calls."
            )
        active_client = client_factory(cleaned_key)

    skipped = exhausted_models if exhausted_models is not None else set()
    all_candidates = list(dict.fromkeys([model_name, *(fallback_models or [])]))
    models_to_try = [m for m in all_candidates if m not in skipped]
    if not models_to_try:
        raise GeminiDailyQuotaError(
            "All configured Gemini models have exhausted their daily quota (RPD)."
        )
    last_exc: Exception | None = None

    for idx, candidate_model in enumerate(models_to_try):
        has_next_model = idx < len(models_to_try) - 1
        for attempt in range(max_retries + 1):
            try:
                response = active_client.models.generate_content(
                    model=candidate_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=temperature,
                        response_mime_type="application/json",
                        response_schema=schema,
                    ),
                )
                parsed = getattr(response, "parsed", None)
                if isinstance(parsed, schema):
                    result = parsed
                elif isinstance(parsed, dict):
                    result = schema.model_validate(parsed)
                else:
                    result = schema.model_validate_json(response.text)
                if used_model_out is not None:
                    used_model_out.append(candidate_model)
                return result, active_client
            except Exception as exc:  # noqa: BLE001 - retry transient Gemini quota/rate limits
                last_exc = exc
                if is_daily_quota_error(exc):
                    if exhausted_models is not None:
                        exhausted_models.add(candidate_model)
                    if has_next_model:
                        break
                    raise GeminiDailyQuotaError(
                        f"All configured Gemini models exhausted daily quota (RPD): {exc}"
                    ) from exc
                if not _is_retryable_gemini_error(exc):
                    raise
                if attempt >= max_retries:
                    if has_next_model:
                        break
                    raise
                time.sleep(backoff_base_sec * (2**attempt))

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Unreachable Gemini retry state")
