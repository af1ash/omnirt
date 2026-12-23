"""Record incoming HTTP requests without consuming the ASGI request stream."""

from __future__ import annotations

import json
import logging
from urllib.parse import parse_qsl
from uuid import uuid4

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from omnirt.telemetry.log import get_logger

MAX_BODY_BYTES = 64 * 1024
MAX_QUERY_BYTES = 4096
_REDACTED = "[redacted]"


def _sensitive(key: str) -> bool:
    name = "".join(character for character in key.lower() if character.isalnum())
    return name in {
        "authorization", "proxyauthorization", "cookie", "setcookie",
        "credentials", "credential", "passwd", "privatekey", "sig",
    } or name.endswith(("apikey", "password", "secret", "signature", "token"))


def _redact(value, depth: int = 0):
    if isinstance(value, (dict, list)) and depth >= 24:
        return "[omitted: nesting limit]"
    if isinstance(value, dict):
        return {
            key: _REDACTED if _sensitive(key) else _redact(item, depth + 1)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact(item, depth + 1) for item in value]
    return value


class RequestLoggingMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        try:
            self.logger = get_logger()
        except OSError:
            self.logger = None

    def _log(self, event: str, **data) -> None:
        if self.logger is not None:
            self.logger.info(event, extra=data)
        else:
            logging.getLogger("uvicorn.error").info("%s %s", event, json.dumps(data, ensure_ascii=False))

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        content_type = headers.get("content-type", "").partition(";")[0].strip().lower()
        query = scope.get("query_string", b"")
        if len(query) > MAX_QUERY_BYTES:
            logged_query = "[omitted: size limit]"
        else:
            logged_query = [
                [key, _REDACTED if _sensitive(key) else value]
                for key, value in parse_qsl(query.decode("utf-8", errors="replace"), keep_blank_values=True)
            ]
        context = {"request_id": uuid4().hex, "method": scope["method"], "path": scope["path"]}
        self._log(
            "request.received",
            **context,
            query=logged_query,
            content_type=content_type,
            content_length=headers.get("content-length"),
        )

        json_body = not content_type or content_type == "application/json" or content_type.endswith("+json")
        if not json_body:
            await self.app(scope, receive, send)
            return

        buffer = bytearray()
        finished = False

        async def receive_logged() -> Message:
            nonlocal finished
            message = await receive()
            if finished or message["type"] != "http.request":
                return message

            chunk = message.get("body", b"")
            if len(buffer) + len(chunk) > MAX_BODY_BYTES:
                buffer.clear()
                finished = True
                self._log("request.body", **context, body_state="size_limit")
            else:
                buffer.extend(chunk)
                if not message.get("more_body", False):
                    finished = True
                    if buffer:
                        try:
                            payload = json.loads(buffer, parse_constant=str)
                        except (ValueError, RecursionError):
                            self._log("request.body", **context, body_state="invalid_json")
                        else:
                            self._log("request.body", **context, body=_redact(payload))
                        buffer.clear()
            return message

        await self.app(scope, receive_logged, send)
