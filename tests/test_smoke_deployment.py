import json
import runpy
from pathlib import Path

import httpx
import pytest


def load_smoke_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "smoke-deployment.py"
    return runpy.run_path(str(path))


def test_model_smoke_uses_streaming_completion_not_catalogue():
    smoke = load_smoke_module()
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        payload = json.loads(request.content)
        assert payload == {
            "model": "kimi-k3.1:nvidia-b300",
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        }
        event = {"choices": [{"delta": {"content": "Hi!"}}]}
        return httpx.Response(
            200,
            text=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n",
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        smoke["verify_streaming_completion"](client, "kimi-k3.1:nvidia-b300")

    assert len(requests) == 1
    assert requests[0].method == "POST"
    assert requests[0].url.path == "/v1/chat/completions"


def test_model_smoke_rejects_empty_stream():
    smoke = load_smoke_module()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="data: [DONE]\n\n")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(RuntimeError, match="returned no streamed content"):
            smoke["verify_streaming_completion"](client, "kimi-k3.1:nvidia-b300")
