"""FastAPI app behind `immich-moments serve`: one page, one search box, scene thumbnails."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool

from ..config import Config
from ..errors import ConfigError, MomentsError
from ..immich import ImmichClient
from ..ml import MLClient
from ..search import (
    Filters,
    date_range,
    nothing_close,
    resolve_albums,
    resolve_people,
    validate_search_options,
)
from ..search import search as run_search
from ..search import similar as run_similar
from ..store import Store
from ..subtitles import format_vtt
from .playback import play_video, validate_asset_id

log = logging.getLogger(__name__)

HERE = Path(__file__).parent
MAX_LIMIT = 100


def create_app(
    config: Config,
    *,
    immich_transport: httpx.BaseTransport | None = None,
    ml_transport: httpx.BaseTransport | None = None,
    playback_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """The transports are the same test seam the clients have; `serve` passes neither."""
    config.require_credentials()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        immich = ImmichClient(config, transport=immich_transport)
        clip_model, face_model = immich.model_names()
        app.state.config = config
        app.state.store = Store(config)
        app.state.immich = immich
        app.state.ml = MLClient(config, clip_model, face_model, transport=ml_transport)
        app.state.clip_model = clip_model
        app.state.store.assert_model(clip_model)
        # One search at a time: it is the only thing that touches the store off the event loop.
        app.state.searching = asyncio.Lock()
        async with httpx.AsyncClient(
            base_url=config.api_base,
            headers={"x-api-key": config.immich_api_key},
            timeout=config.request_timeout,
            follow_redirects=False,
            transport=playback_transport,
        ) as playback:
            app.state.playback = playback
            try:
                yield
            finally:
                app.state.ml.close()
                immich.close()
                app.state.store.close()

    app = FastAPI(title="immich-moments", version=_version(), lifespan=lifespan)
    templates = Jinja2Templates(directory=str(HERE / "templates"))
    app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")

    @app.exception_handler(MomentsError)
    async def _moments_error(_request: Request, exc: MomentsError) -> JSONResponse:
        return JSONResponse({"error": str(exc)}, status_code=503)

    @app.get("/")
    async def home(request: Request):
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"stats": await _stats(request.app)},
        )

    @app.get("/api/stats")
    async def stats(request: Request):
        return await _stats(request.app)

    @app.get("/api/overview")
    async def overview(
        request: Request,
        limit: int = Query(12, ge=1, le=50),
        recent_limit: int = Query(8, ge=1, le=24),
    ):
        state = request.app.state
        async with state.searching:
            data = await run_in_threadpool(state.store.overview, limit=limit, recent_limit=recent_limit)
        return {
            "stats": _format_stats(state, data["counts"]),
            "top_people": data["top_people"],
            "top_albums": data["top_albums"],
            "top_labels": data["top_labels"],
            "recent_videos": data["recent_videos"],
            "health": data["health"],
        }

    @app.get("/api/people")
    async def people(request: Request):
        async with request.app.state.searching:
            rows = await run_in_threadpool(request.app.state.store.people_in_index)
        return {"people": [{"name": row["name"], "scenes": row["scenes"]} for row in rows]}

    @app.get("/api/albums")
    async def albums(request: Request):
        async with request.app.state.searching:
            rows = await run_in_threadpool(request.app.state.store.albums_in_index)
        return {"albums": [{"name": row["name"], "videos": row["videos"]} for row in rows]}

    @app.get("/api/assets/{asset_id}")
    async def asset_inspector(request: Request, asset_id: str):
        validate_asset_id(asset_id)
        state = request.app.state
        async with state.searching:
            detail = await run_in_threadpool(state.store.asset_detail, asset_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="no such indexed video")
        return detail

    @app.get("/api/assets/{asset_id}/subtitles.vtt")
    async def asset_subtitles(request: Request, asset_id: str):
        validate_asset_id(asset_id)
        state = request.app.state
        async with state.searching:
            body = await run_in_threadpool(_load_subtitles, state.store, asset_id)
        if body is None:
            raise HTTPException(status_code=404, detail="no such indexed video")
        return Response(
            content=body,
            media_type="text/vtt; charset=utf-8",
            headers={
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/api/search")
    async def search(
        request: Request,
        q: str = Query("", description="What you are looking for."),
        limit: int = Query(24, ge=1, le=MAX_LIMIT),
        offset: int = Query(0, ge=0),
        group_by: str = Query("scenes", description="scenes or video."),
        sort: str = Query("newest", description="newest or oldest when browsing."),
        weight: float | None = Query(None, ge=0.0, le=1.0),
        asset: str | None = Query(None),
        person: list[str] = Query([], description="Only scenes this person appears in."),
        album: list[str] = Query([], description="Only videos in this Immich album."),
        like: int | None = Query(None, description="Scene id to find more of, instead of a query."),
        since: str | None = Query(None, description="Only videos taken on or after this day."),
        until: str | None = Query(None, description="Only videos taken on or before this day."),
    ):
        state = request.app.state
        try:
            first, last = date_range(since, until)
            validate_search_options(group_by, sort, offset)
        except ConfigError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if like is not None and q.strip():
            raise HTTPException(status_code=400, detail="like ranks against one scene, so it takes no query")
        if like is None and not any((q.strip(), person, album, asset, first, last)):
            raise HTTPException(status_code=400, detail="give me a query, or a person to browse")
        # A search is an HTTP call to the ML container and then SQLite, both blocking. On the event
        # loop it would freeze the page and every thumbnail behind one query.
        reference = None
        no_answer = False
        blend = config.visual_weight if weight is None else weight
        async with state.searching:
            try:
                people = await run_in_threadpool(resolve_people, state.store, person)
                in_albums = await run_in_threadpool(resolve_albums, state.store, album)
                filters = Filters(
                    asset_id=asset,
                    people=tuple(people),
                    albums=tuple(in_albums),
                    since=first,
                    until=last,
                )
                if like is not None:
                    reference, hits = await run_in_threadpool(
                        run_similar,
                        state.store,
                        like,
                        limit=limit,
                        offset=offset,
                        filters=filters,
                        group_by=group_by,
                    )
                else:
                    hits = await run_in_threadpool(
                        run_search,
                        state.store,
                        state.ml,
                        q,
                        limit=limit,
                        offset=offset,
                        visual_weight=blend,
                        filters=filters,
                        group_by=group_by,
                        sort=sort,
                    )
                    no_answer = await run_in_threadpool(
                        nothing_close, state.store, state.ml, hits, filters, blend
                    )
            except ConfigError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        total = getattr(hits, "total", len(hits))
        return {
            "query": q,
            "people": people,
            "albums": in_albums,
            "since": first,
            "until": last,
            "like": reference.as_dict(config.browser_url) if reference else None,
            "weight": blend,
            "group_by": group_by,
            "sort": sort,
            "offset": offset,
            "limit": limit,
            "total": total,
            "has_more": offset + len(hits) < total,
            "count": len(hits),
            "nothing_close": no_answer,
            "hits": [hit.as_dict(config.browser_url) for hit in hits],
        }

    @app.get("/thumbs/{name}")
    async def thumb(request: Request, name: str):
        path = (request.app.state.config.thumbs_dir / name).resolve()
        if path.parent != config.thumbs_dir.resolve() or not path.is_file():
            raise HTTPException(status_code=404, detail="no such thumbnail")
        return FileResponse(path, media_type="image/jpeg")

    app.add_api_route("/api/videos/{asset_id}", play_video, methods=["GET"])

    return app


def _load_subtitles(store: Store, asset_id: str) -> str | None:
    asset = store.asset(asset_id)
    if asset is None or asset["status"] == "unavailable":
        return None
    return format_vtt(store.transcript_for(asset_id))


def _format_stats(state, counts: dict[str, int]) -> dict:
    return {
        "assets": counts["assets"],
        "scenes": counts["scenes"],
        "segments": counts["segments"],
        "people": counts["people"],
        "visual_done": counts["visual_done"],
        "audio_done": counts["audio_done"],
        "pending_visual": counts["pending_visual"],
        "pending_audio": counts["pending_audio"],
        "failed": counts["failed"],
        "retryable_failed": counts["retryable_failed"],
        "exhausted_failed": counts["exhausted_failed"],
        "unavailable": counts["unavailable"],
        "clip_model": state.clip_model,
        "visual_weight": state.config.visual_weight,
    }


async def _stats(app: FastAPI) -> dict:
    async with app.state.searching:
        counts = await run_in_threadpool(app.state.store.counts)
    return _format_stats(app.state, counts)


def _version() -> str:
    from .. import __version__

    return __version__
