from __future__ import annotations

import asyncio
from io import StringIO
import json
import logging

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from omnirt.server import request_logging
from omnirt.telemetry.log import JsonFormatter


@pytest.fixture
def records(monkeypatch):
    output = StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(JsonFormatter())
    logger = logging.Logger("test-request")
    logger.addHandler(handler)
    monkeypatch.setattr(request_logging, "get_logger", lambda: logger)
    return lambda: [json.loads(line) for line in output.getvalue().splitlines()]


@pytest.mark.parametrize("service", ["full", "text2audio", "avatar"])
def test_service_logs_requests_before_validation_or_inference(service, records):
    if service == "full":
        from omnirt.server.app import create_app

        app = create_app(default_backend="cpu-stub")
        path = "/v1/generate"
    elif service == "text2audio":
        from omnirt.server.text2audio_app import create_text2audio_app

        app = create_text2audio_app()
        path = "/v1/text2audio/indextts"
    else:
        from omnirt.server.avatar_app import create_avatar_app

        app = create_avatar_app(default_backend="cpu-stub")
        path = "/v1/request-test"

        @app.post(path)
        async def echo(payload: dict):
            return payload

    payload = {"text": "你好", "config": {"api_key": "body-secret", "guidance": 1.5}}
    with TestClient(app) as client:
        response = client.post(
            path, json=payload, params={"format": "wav", "access_token": "query-secret"},
            headers={"Authorization": "Bearer header-secret", "Cookie": "id=cookie-secret"},
        )
    if service == "avatar":
        assert response.json() == payload
    received, body = records()
    assert [received["event"], body["event"]] == ["request.received", "request.body"]
    assert received["data"]["path"] == path
    assert received["data"]["method"] == "POST"
    assert received["data"]["query"] == [["format", "wav"], ["access_token", "[redacted]"]]
    assert received["data"]["request_id"] == body["data"]["request_id"]
    assert body["data"]["body"] == {"text": "你好", "config": {"api_key": "[redacted]", "guidance": 1.5}}
    assert "secret" not in json.dumps(records())


@pytest.mark.parametrize(("chunks", "body", "state"), [
    ([b'{"text":', b'"hello"}'], {"text": "hello"}, None),
    ([b'{"text":', b'"malformed-secret"'], None, "invalid_json"),
    ([b'{"text": "', b'x' * request_logging.MAX_BODY_BYTES, b'"}'], None, "size_limit"),
])
def test_logs_chunked_json_without_changing_request_messages(chunks, body, state, records):
    scope = {"type": "http", "method": "POST", "path": "/test", "headers": [(b"content-type", b"application/json")]}
    messages = [
        {"type": "http.request", "body": chunk, "more_body": index < len(chunks) - 1}
        for index, chunk in enumerate(chunks)
    ]
    incoming = iter(messages)
    transmitted = []

    async def receive():
        return next(incoming)

    async def send(_message):
        pass

    async def downstream(_scope, receive, _send):
        assert [row["event"] for row in records()] == ["request.received"]
        while True:
            message = await receive()
            transmitted.append(message)
            if not message.get("more_body"):
                break
        assert records()[-1]["event"] == "request.body"

    asyncio.run(request_logging.RequestLoggingMiddleware(downstream)(scope, receive, send))
    assert transmitted == messages
    assert records()[-1]["data"].get("body") == body
    assert records()[-1]["data"].get("body_state") == state
    assert "malformed-secret" not in json.dumps(records())
