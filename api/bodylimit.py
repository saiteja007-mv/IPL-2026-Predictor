"""Reject oversized request bodies with a 413 before FastAPI parses them."""
import json

MAX_BODY_BYTES = 64 * 1024
_BODY = json.dumps({"detail": [{"field": "body", "message": "Request body is too large."}]}).encode()


async def _reply_413(send) -> None:
    await send({"type": "http.response.start", "status": 413,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(_BODY)).encode())]})
    await send({"type": "http.response.body", "body": _BODY})


class BodyLimit:
    def __init__(self, app, max_bytes: int = MAX_BODY_BYTES):
        self.app, self.max = app, max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        declared = dict(scope["headers"]).get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > self.max:
            return await _reply_413(send)

        total, rejected = 0, False

        async def limited_receive():
            nonlocal total, rejected
            msg = await receive()
            if msg["type"] == "http.request" and not rejected:
                total += len(msg.get("body", b""))
                if total > self.max:  # chunked body with no honest Content-Length
                    rejected = True
                    await _reply_413(send)
            return {"type": "http.disconnect"} if rejected else msg

        async def guarded_send(msg):
            if not rejected:
                await send(msg)

        await self.app(scope, limited_receive, guarded_send)
