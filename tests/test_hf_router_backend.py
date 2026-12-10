"""Unit tests for the HuggingFace Inference Router backend."""

from __future__ import annotations

import httpx
import pytest

from src.backends.hf_router import HFRouterBackend, HFRouterBackendError
from src.generate_rollouts import GenerationRequest


def test_hf_router_backend_parses_chat_completion() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer hf_test"
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-123",
                "model": "Qwen/Qwen2.5-72B-Instruct",
                "choices": [
                    {
                        "message": {
                            "content": '{"rationale":"ok","causal_error_probability":0.2}'
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 15, "total_tokens": 25},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    backend = HFRouterBackend("Qwen/Qwen2.5-72B-Instruct", token="hf_test", client=client)
    res = backend.generate(
        GenerationRequest(
            model="Qwen/Qwen2.5-72B-Instruct",
            prompt="hello",
            seed=1,
            temperature=0.2,
            top_p=0.95,
            max_new_tokens=128,
        )
    )
    assert res.termination_clean is True
    assert res.provider_request_id == "chatcmpl-123"
    assert res.usage["total_tokens"] == 25


def test_hf_router_backend_raises_on_402_billing_error() -> None:
    client = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(402, text="Payment required"))
    )
    backend = HFRouterBackend("Qwen/Qwen2.5-72B-Instruct", token="hf_test", client=client)
    with pytest.raises(HFRouterBackendError, match="402"):
        backend.generate(
            GenerationRequest(
                model="Qwen/Qwen2.5-72B-Instruct",
                prompt="hello",
                seed=1,
                temperature=0.2,
                top_p=0.95,
                max_new_tokens=128,
            )
        )
