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


def test_model_smoke_uses_structured_json_and_reasoning_effort(monkeypatch):
    smoke = load_smoke_module()
    monkeypatch.setattr(smoke["settings"], "kimi_reasoning_effort", "low")
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        payload = json.loads(request.content)
        assert payload == {
            "model": "kimi-k3.1:nvidia-b300",
            "messages": [
                {"role": "system", "content": "Return only the requested JSON object."},
                {"role": "user", "content": 'Return {"ok":true}.'},
            ],
            "max_tokens": 512,
            "response_format": {"type": "json_object"},
            "reasoning_effort": "low",
        }
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": '{"ok":true}'}}]},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        smoke["verify_structured_completion"](client, "kimi-k3.1:nvidia-b300")

    assert len(requests) == 1


@pytest.mark.parametrize(
    ("choice", "error"),
    [
        ({"finish_reason": "length", "message": {"content": '{"ok":'}}, "was truncated"),
        ({"finish_reason": "stop", "message": {"content": ""}}, "empty content"),
        ({"finish_reason": "stop", "message": {"content": '{"ok":false}'}}, "unexpected JSON"),
    ],
)
def test_structured_model_smoke_rejects_unusable_completions(choice, error):
    smoke = load_smoke_module()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [choice]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(RuntimeError, match=error):
            smoke["verify_structured_completion"](client, "kimi-k3.1:nvidia-b300")


def test_overnight_smoke_checks_calendar_eligibility_quotes_and_snapshots():
    smoke = load_smoke_module()
    paths = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append((request.url.path, request.url.params.get("feed")))
        if request.url.path == "/v2/account/configurations":
            return httpx.Response(200, json={"disable_overnight_trading": False})
        if request.url.path == "/v2/calendar":
            return httpx.Response(
                200,
                json=[{"date": "2026-12-18", "open": "09:30", "close": "16:00"}],
            )
        if request.url.path == "/v2/assets":
            return httpx.Response(
                200,
                json=[{"symbol": "AAPL", "attributes": ["overnight_tradable"]}],
            )
        if request.url.path == "/v2/stocks/AAPL/quotes/latest":
            assert request.url.params["feed"] == "overnight"
            return httpx.Response(200, json={"quote": {"bp": 100, "ap": 100.1}})
        if request.url.path == "/v2/stocks/snapshots":
            assert request.url.params["feed"] == "overnight"
            return httpx.Response(
                200,
                json={"AAPL": {"latestQuote": {"bp": 100, "ap": 100.1}}},
            )
        raise AssertionError(f"Unexpected read-only request: {request.url}")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        smoke["verify_overnight_access"](client, {"authorization": "test-only"})

    assert [path for path, _feed in paths] == [
        "/v2/account/configurations",
        "/v2/calendar",
        "/v2/assets",
        "/v2/stocks/AAPL/quotes/latest",
        "/v2/stocks/snapshots",
    ]


def test_overnight_smoke_fails_closed_when_account_disables_overnight():
    smoke = load_smoke_module()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"disable_overnight_trading": True})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(RuntimeError, match="does not have overnight trading enabled"):
            smoke["verify_overnight_access"](client, {})
