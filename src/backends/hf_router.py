"""OpenAI-compatible HuggingFace Inference Router backend for CoT judge scoring."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import httpx

from src.generate_rollouts import GenerationRequest, GenerationResult

DEFAULT_HF_BASE_URL = "https://router.huggingface.co/v1/chat/completions"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"


class HFRouterBackendError(RuntimeError):
    """Raised when HuggingFace Inference Router setup, request, or parsing fails."""


def resolve_hf_token() -> str | None:
    """Resolve an HF token from environment variables or the standard HF cache file."""
    for env_key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    token_path = Path.home() / ".cache/huggingface/token"
    if token_path.is_file():
        val = token_path.read_text(encoding="utf-8").strip()
        if val:
            return val
    return None


def resolve_gemini_api_key() -> str | None:
    """Resolve a Gemini API key from GEMINI_API_KEY or GOOGLE_API_KEY."""
    for env_key in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    return None


class HFRouterBackend:
    """TextGenerationBackend backed by HuggingFace Inference Router (/v1/chat/completions)."""

    def __init__(
        self,
        model: str,
        *,
        token: str | None = None,
        base_url: str = DEFAULT_HF_BASE_URL,
        timeout_seconds: float = 120.0,
        max_retries: int = 3,
        json_mode: bool = True,
        reasoning_effort: str | None = None,
        client: httpx.Client | None = None,
    ):
        """Initialize the HF Router client with bounded retries and timeout."""
        resolved_token = token or resolve_hf_token()
        if not resolved_token:
            raise HFRouterBackendError(
                "No HuggingFace token found in HF_TOKEN, HUGGINGFACE_HUB_TOKEN, "
                "or ~/.cache/huggingface/token"
            )
        self.model = model
        self.token = resolved_token
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.json_mode = json_mode
        self.reasoning_effort = reasoning_effort
        self._client = client or httpx.Client(timeout=timeout_seconds)

    def generate(self, request: GenerationRequest) -> GenerationResult:
        """Send one chat-completion request and return a normalized GenerationResult."""
        if request.model != self.model:
            raise HFRouterBackendError(
                f"request model {request.model!r} does not match backend model {self.model!r}"
            )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": request.prompt}],
            "temperature": request.temperature,
            "top_p": request.top_p,
            "max_tokens": request.max_new_tokens,
        }
        if "generativelanguage.googleapis.com" in self.base_url:
            if self.json_mode:
                payload["response_format"] = {"type": "json_object"}
            if self.reasoning_effort:
                payload["reasoning_effort"] = self.reasoning_effort
        else:
            payload["seed"] = request.seed
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }
        started = time.monotonic()
        last_error: str = "unknown error"
        data: dict[str, Any] | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.post(self.base_url, headers=headers, json=payload)
            except httpx.HTTPError as exc:
                last_error = f"HTTP transport error: {exc}"
                if attempt < self.max_retries:
                    time.sleep(min(2.0**attempt, 8.0))
                continue
            if response.status_code in {429, 500, 502, 503, 504}:
                last_error = f"HTTP {response.status_code}: {response.text[:300]}"
                if attempt < self.max_retries:
                    time.sleep(min(2.0 ** (attempt + 1), 16.0))
                continue
            if response.status_code >= 400:
                raise HFRouterBackendError(
                    f"HF Router HTTP {response.status_code}: {response.text[:500]}"
                )
            try:
                data = response.json()
            except ValueError as exc:
                raise HFRouterBackendError(f"HF Router returned invalid JSON: {exc}") from exc
            break

        if data is None:
            raise HFRouterBackendError(f"HF Router failed after retries: {last_error}")

        choices = data.get("choices") or []
        if not choices:
            raise HFRouterBackendError("HF Router returned empty choices")
        choice = choices[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        finish_reason = str(choice.get("finish_reason") or "stop")
        termination_clean = finish_reason in {"stop", "eos"}
        raw_usage = data.get("usage") or {}
        usage = {
            k: int(v)
            for k, v in raw_usage.items()
            if isinstance(v, int | float) and not isinstance(v, bool)
        }
        request_id = str(data.get("id") or f"hf-{request.seed}-{int(time.time() * 1000)}")
        return GenerationResult(
            text=str(content).strip(),
            reasoning=str(reasoning).strip() if reasoning else None,
            finish_reason=finish_reason,
            termination_clean=termination_clean,
            usage=usage,
            provider_request_id=request_id,
            provider_model=str(data.get("model") or self.model),
            latency_seconds=time.monotonic() - started,
        )
