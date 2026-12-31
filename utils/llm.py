"""Shared Google GenAI structured output helper with rate-limit backoff and model fallback."""

from __future__ import annotations

import time
from typing import Any, Callable, Sequence, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def default_genai_client_factory(api_key: str) -> genai.Client:
    """Create official Google GenAI SDK client with a 30s request timeout."""
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=30_000))


def _is_daily_quota_error(exc: Exception) -> bool:
    """Return True when Gemini daily per-model quota (RPD) is exhausted."""
    msg = str(exc)
    return "GenerateRequestsPerDay" in msg or "per day limit exceeded" in msg.lower()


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


def _is_key_auth_or_permission_error(exc: Exception) -> bool:
    """Return True if Gemini rejected an API key due to invalid/unauthorized project access."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (401, 403):
        return True
    msg = str(exc).upper()
    return "API_KEY_INVALID" in msg or "PERMISSION_DENIED" in msg or "API KEY NOT VALID" in msg


def generate_structured_json(
    *,
    prompt: str,
    schema: type[T],
    model_name: str,
    temperature: float,
    api_key: str | None = None,
    api_keys: Sequence[str] | None = None,
    client: Any | None = None,
    client_factory: Callable[[str], Any] = default_genai_client_factory,
    fallback_models: Sequence[str] | None = None,
    exhausted_models: set[str] | None = None,
    exhausted_per_key: dict[int, set[str]] | None = None,
    key_state: dict[str, int] | None = None,
    used_model_out: list[str] | None = None,
    max_retries: int = 3,
    backoff_base_sec: float = 5.0,
) -> tuple[T, Any]:
    """Call Gemini with Pydantic structured output, backoff, RPD model fallback, and key failover."""
    resolved_keys: list[str] = []
    if api_key is not None and str(api_key).strip():
        resolved_keys.append(str(api_key).strip())
    if api_keys:
        for k in api_keys:
            clean = str(k).strip()
            if clean and clean not in resolved_keys:
                resolved_keys.append(clean)

    if client is None and not resolved_keys:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Set it in .env before running uncached Gemini calls."
        )

    all_candidates = list(dict.fromkeys([model_name, *(fallback_models or [])]))
    num_key_slots = max(len(resolved_keys), 1)
    start_idx = int((key_state or {}).get("index", 0))
    if start_idx < 0 or start_idx >= num_key_slots:
        start_idx = 0

    last_exc: Exception | None = None

    for k_idx in range(start_idx, num_key_slots):
        has_next_key = k_idx < num_key_slots - 1
        if k_idx == start_idx and client is not None:
            active_client = client
        else:
            active_client = client_factory(resolved_keys[k_idx])
            if k_idx > start_idx:
                print(
                    f"  [Gemini] Switching to backup API key #{k_idx + 1} (separate project quota).",
                    flush=True,
                )
        if key_state is not None:
            key_state["index"] = k_idx

        if exhausted_per_key is not None:
            key_exhausted = exhausted_per_key.setdefault(k_idx, set())
        elif k_idx == 0 and exhausted_models is not None:
            key_exhausted = exhausted_models
        else:
            key_exhausted = set()

        models_to_try = [m for m in all_candidates if m not in key_exhausted]
        if not models_to_try:
            if has_next_key:
                continue
            raise RuntimeError(
                "All configured Gemini models and API keys have exhausted their daily quota (RPD)."
            )

        rotate_key = False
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
                    if _is_daily_quota_error(exc):
                        key_exhausted.add(candidate_model)
                        if has_next_model:
                            break
                        if has_next_key:
                            rotate_key = True
                            break
                        raise
                    if _is_key_auth_or_permission_error(exc):
                        if has_next_key:
                            rotate_key = True
                            break
                        raise
                    if not _is_retryable_gemini_error(exc):
                        raise
                    if attempt >= max_retries:
                        if has_next_model:
                            break
                        if has_next_key:
                            rotate_key = True
                            break
                        raise
                    time.sleep(backoff_base_sec * (2**attempt))

        if rotate_key:
            continue

    if last_exc is not None:
        raise last_exc
    raise RuntimeError(
        "All configured Gemini models and API keys have exhausted their daily quota (RPD)."
    )
