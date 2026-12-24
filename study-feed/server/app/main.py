"""The server: the screens, and the paths under `/v1` that they ask."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .api import Changed, OtherEdition, router
from .domain.profiles import PreparedProfile
from .domain.records import Refused, problems
from .goals.stored import NotThere
from .local_only import LocalOnly


def create_app(data: Path, prepared: Mapping[str, PreparedProfile], screens: Path) -> FastAPI:
    app = FastAPI(openapi_url=None)  # no page /docs: it loads programs from the internet
    app.state.data = data
    app.state.prepared = prepared
    app.add_middleware(LocalOnly)
    app.include_router(router)

    @app.exception_handler(Refused)
    def refused(_: Request, e: Refused) -> JSONResponse:
        return JSONResponse({"problems": e.problems}, 422)

    @app.exception_handler(RequestValidationError)
    def malformed(_: Request, e: RequestValidationError) -> JSONResponse:
        return JSONResponse({"problems": problems(e.errors())}, 422)

    @app.exception_handler(NotThere)
    def not_there(_: Request, e: NotThere) -> JSONResponse:
        return JSONResponse({"message": str(e)}, 404)

    @app.exception_handler(Changed)
    def changed(_: Request, e: Changed) -> JSONResponse:
        return JSONResponse({"now": jsonable_encoder(e.now)}, 409)

    @app.exception_handler(OtherEdition)
    def other_edition(_: Request, e: OtherEdition) -> JSONResponse:
        return JSONResponse({"changes": jsonable_encoder(e.changes)}, 409)

    app.mount("/", StaticFiles(directory=screens, html=True))
    return app
