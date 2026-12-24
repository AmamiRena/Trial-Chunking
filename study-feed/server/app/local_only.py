"""Only the app's own pages, in a browser on this computer, may ask the server."""

from __future__ import annotations

import re

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

HERE = re.compile(r"(127\.0\.0\.1|localhost)(:\d+)?")
HEADERS = {
    # the pages load nothing from elsewhere, send forms nowhere, and can't be put into another website
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; form-action 'none'; base-uri 'none'; "
    "frame-ancestors 'none'",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-cache",  # after an update the browser must not go on showing the old screens
}


class LocalOnly:
    """Any website that is open in your browser could send commands to this address. They are refused here."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        host, origin = headers.get("host", ""), headers.get("origin")

        async def protected(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).update(HEADERS)
            await send(message)

        if not HERE.fullmatch(host):
            problem = "Open the app through 127.0.0.1 or localhost."
        elif origin not in (None, f"http://{host}"):
            problem = "This request came from another website."
        else:
            await self.app(scope, receive, protected)
            return
        await JSONResponse({"message": problem}, 403)(scope, receive, protected)
