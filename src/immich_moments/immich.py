"""Immich REST client. Everything here goes through the public API; nothing touches Postgres."""

from __future__ import annotations

import contextlib
import random
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .config import Config
from .errors import AssetUnavailable, ImmichError

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
PAGE_SIZE = 250


@dataclass(frozen=True, slots=True)
class Annotations:
    """The description and tag paths Immich already holds for one asset."""

    description: str
    tags: frozenset[str] | set[str]


class ImmichClient:
    """Thin, retrying wrapper over the Immich API.

    `transport` exists so tests can replay recorded responses; in the shipped product it is
    always None and httpx talks to the real server.
    """

    def __init__(self, config: Config, transport: httpx.BaseTransport | None = None) -> None:
        config.require_credentials()
        self.config = config
        self._last_request = 0.0
        self._throttle_lock = threading.Lock()
        self.config_endpoint: str | None = None
        self.search_shape: str | None = None
        self.client = httpx.Client(
            base_url=config.api_base,
            headers={
                "x-api-key": config.immich_api_key,
                "Accept": "application/json",
                "User-Agent": "immich-moments",
            },
            timeout=httpx.Timeout(config.request_timeout, read=config.request_timeout),
            transport=transport,
            # httpx does not strip custom API-key headers on cross-origin redirects.
            follow_redirects=False,
        )

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> ImmichClient:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    # ---- transport -------------------------------------------------------

    def _throttle(self) -> None:
        gap = self.config.min_request_interval
        if gap <= 0:
            return
        with self._throttle_lock:
            wait = gap - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()

    def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        """Send one request, retrying 429/5xx and connection errors with backoff."""
        last_error: str = ""
        for attempt in range(self.config.max_retries):
            self._throttle()
            try:
                response = self.client.request(method, url, **kwargs)
            except httpx.TimeoutException as exc:
                last_error = f"timed out after {self.config.request_timeout:g}s ({exc.__class__.__name__})"
            except httpx.TransportError as exc:
                last_error = f"cannot reach {self.config.immich_url}: {exc}"
            else:
                if response.status_code not in RETRY_STATUSES:
                    return self._checked(response, method, url)
                last_error = f"HTTP {response.status_code}"
                if attempt < self.config.max_retries - 1:
                    self._sleep_for(response, attempt)
                continue
            if attempt < self.config.max_retries - 1:
                self._sleep_for(None, attempt)
        raise ImmichError(
            f"{method} {url} failed after {self.config.max_retries} attempts: {last_error}", url=url
        )

    def _sleep_for(self, response: httpx.Response | None, attempt: int) -> None:
        delay = min(2.0**attempt, 30.0) + random.random() * 0.5  # noqa: S311
        if response is not None:
            header = response.headers.get("retry-after")
            if header:
                with contextlib.suppress(ValueError):
                    delay = max(delay, float(header))
        time.sleep(delay)

    def _checked(self, response: httpx.Response, method: str, url: str) -> httpx.Response:
        if response.is_success:
            return response
        if response.is_redirect:
            raise ImmichError(
                "Immich returned a redirect. Set IMMICH_URL to the final server address; "
                "redirects are not followed because requests carry your API key.",
                status=response.status_code,
                url=url,
            )
        detail = _detail(response)
        if response.status_code == 401:
            raise ImmichError(
                "Immich rejected the API key (401). Check IMMICH_API_KEY and that it has not been revoked.",
                status=401,
                url=url,
            )
        if response.status_code == 403:
            raise ImmichError(
                f"Immich denied {method} {url} (403). "
                f"Check that IMMICH_API_KEY has the required permissions: {detail}",
                status=403,
                url=url,
            )
        raise ImmichError(
            f"{method} {url} returned {response.status_code}: {detail}",
            status=response.status_code,
            url=url,
        )

    def get_json(self, url: str, **kwargs: Any) -> Any:
        return _json(self.request("GET", url, **kwargs))

    def post_json(self, url: str, payload: dict[str, Any]) -> Any:
        return _json(self.request("POST", url, json=payload))

    def put_json(self, url: str, payload: dict[str, Any]) -> Any:
        return _json(self.request("PUT", url, json=payload))

    def patch_json(self, url: str, payload: dict[str, Any]) -> Any:
        return _json(self.request("PATCH", url, json=payload))

    # ---- server ----------------------------------------------------------

    def server_version(self) -> str:
        data = self.get_json("/server/version")
        if isinstance(data, dict) and "major" in data:
            return f"v{data['major']}.{data.get('minor', 0)}.{data.get('patch', 0)}"
        return "unknown"

    def server_features(self) -> dict[str, Any]:
        """Feature flags from the public endpoint, or empty when an older server lacks it."""
        try:
            data = self.get_json("/server/features")
        except ImmichError as exc:
            if exc.status in (404, 405):
                return {}
            raise
        if not isinstance(data, dict):
            raise ImmichError("GET /api/server/features did not return an object")
        return data

    def system_config(self) -> dict[str, Any]:
        """Read admin config from /admin/config, falling back to deprecated /system-config."""
        primary_error: ImmichError | None = None
        try:
            data = self.get_json("/admin/config")
            endpoint = "/admin/config"
        except ImmichError as exc:
            if exc.status not in (403, 404):
                raise
            primary_error = exc
            try:
                data = self.get_json("/system-config")
                endpoint = "/system-config"
            except ImmichError as fallback_exc:
                if fallback_exc.status == 404 and primary_error.status == 403:
                    raise primary_error from fallback_exc
                if fallback_exc.status == 403:
                    raise ImmichError(
                        "Immich denied server config access (403). Use an admin API key "
                        "with adminConfig.read (or systemConfig.read on older servers).",
                        status=403,
                        url=fallback_exc.url,
                    ) from fallback_exc
                raise
        if not isinstance(data, dict):
            raise ImmichError(f"GET /api{endpoint} did not return an object")
        self.config_endpoint = endpoint
        return data

    def model_names(self, data: dict[str, Any] | None = None) -> tuple[str, str]:
        """(clip model, facial recognition model) as the server has them configured."""
        config_data = self.system_config() if data is None else data
        machine_learning = config_data.get("machineLearning") or {}
        clip = (machine_learning.get("clip") or {}).get("modelName")
        face = (machine_learning.get("facialRecognition") or {}).get("modelName")
        if not clip or not face:
            raise ImmichError(
                "server config has no machineLearning.clip.modelName / "
                "machineLearning.facialRecognition.modelName. "
                "Is the API key an admin key with adminConfig.read?"
            )
        return clip, face

    def face_thresholds(self, data: dict[str, Any] | None = None) -> tuple[float, float]:
        config_data = self.system_config() if data is None else data
        facial = (config_data.get("machineLearning") or {}).get("facialRecognition") or {}
        return float(facial.get("minScore", 0.7)), float(facial.get("maxDistance", 0.5))

    # ---- assets ----------------------------------------------------------

    def iter_videos(
        self, *, updated_after: str | None = None, album_id: str | None = None
    ) -> Iterator[dict[str, Any]]:
        """Page through every non-trashed, non-locked video asset.

        Immich v3.2+ and v4 use a structured `filter` tree with keyset `cursor` pagination,
        avoiding offset drift and deprecated flat fields. On a page-1 400 or a silent legacy
        `nextPage`-without-`nextCursor` response from older servers, discard page 1 and fall
        back to the legacy flat `page`/`nextPage` shape.
        """
        structured = True
        page, cursor = 1, None
        seen_cursors: set[str] = set()
        while True:
            try:
                body = self.post_json(
                    "/search/metadata",
                    _search_body(structured, page, cursor, updated_after, album_id),
                )
            except ImmichError as exc:
                if not structured or cursor is not None or exc.status != 400:
                    raise
                structured = False
                continue
            if not isinstance(body, dict):
                raise ImmichError("POST /api/search/metadata did not return an object")
            bucket = body.get("assets")
            items = bucket.get("items") if isinstance(bucket, dict) else None
            if not isinstance(items, list) or any(
                not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"].strip()
                for item in items
            ):
                raise ImmichError("POST /api/search/metadata returned an invalid asset page")
            # Legacy servers that silently ignore unknown `filter` keys reply with offset
            # `nextPage` and no `nextCursor`, even on a single page where `nextPage` is null.
            if structured and cursor is None and _is_legacy_search_shape(bucket):
                structured = False
                continue
            self.search_shape = "structured" if structured else "flat"
            if structured:
                cursor = bucket.get("nextCursor")
                if cursor is not None:
                    if not isinstance(cursor, str) or not cursor.strip() or cursor in seen_cursors:
                        raise ImmichError(
                            "POST /api/search/metadata returned an invalid or repeated nextCursor"
                        )
                    seen_cursors.add(cursor)
                continuation = cursor
            else:
                next_page = bucket.get("nextPage")
                if next_page == "":
                    next_page = None
                if next_page is not None and (
                    isinstance(next_page, bool)
                    or not isinstance(next_page, (int, str))
                    or str(next_page) != str(page + 1)
                ):
                    raise ImmichError("POST /api/search/metadata returned an invalid nextPage")
                continuation = next_page
                page += 1
            for item in items:
                item_type = item.get("type")
                if item_type is not None and item_type != "VIDEO":
                    continue
                yield item
            if continuation is None:
                return

    def get_asset(self, asset_id: str) -> dict[str, Any]:
        """The asset record. Gone from Immich is `AssetUnavailable`, the same as for its original."""
        try:
            data = self.get_json(f"/assets/{asset_id}")
        except ImmichError as exc:
            if exc.status in (404, 410):
                raise AssetUnavailable(
                    f"asset {asset_id} is no longer in Immich (HTTP {exc.status})"
                ) from exc
            raise
        if not isinstance(data, dict):
            raise ImmichError(f"GET /api/assets/{asset_id} did not return an object")
        return data

    def asset_annotations(self, asset_id: str) -> Annotations:
        """What is already written on an asset, so write-back only plans what is missing.

        `PUT /api/assets/:id` takes `description` at the top level, but the GET only returns it
        under `exifInfo`, so reading the field you write gives you nothing. Trusting that empty
        string would overwrite whatever the owner had typed there.
        """
        asset = self.get_asset(asset_id)
        exif = asset.get("exifInfo")
        if isinstance(exif, dict) and exif.get("description"):
            description = str(exif["description"])
        else:
            description = str(asset.get("description") or "")
        tags = asset.get("tags")
        values = (
            {str(tag["value"]) for tag in tags if isinstance(tag, dict) and tag.get("value")}
            if isinstance(tags, list)
            else set()
        )
        return Annotations(description=description, tags=values)

    def download_original(self, asset_id: str, destination: Path) -> Path:
        """Stream the original file to disk. A 404 means the asset is gone, not that the run failed."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(destination.suffix + ".part")
        url = f"/assets/{asset_id}/original"
        self._throttle()
        try:
            with self.client.stream(
                "GET", url, timeout=httpx.Timeout(self.config.download_timeout)
            ) as response:
                if response.status_code in (404, 410):
                    raise AssetUnavailable(
                        f"original for {asset_id} is not available (HTTP {response.status_code})"
                    )
                if not response.is_success:
                    response.read()
                    self._checked(response, "GET", url)
                with partial.open("wb") as handle:
                    for chunk in response.iter_bytes(1 << 20):
                        handle.write(chunk)
        except httpx.TimeoutException as exc:
            partial.unlink(missing_ok=True)
            raise ImmichError(f"download of {asset_id} timed out: {exc}") from exc
        except httpx.TransportError as exc:
            partial.unlink(missing_ok=True)
            raise ImmichError(f"download of {asset_id} failed: {exc}") from exc
        except OSError as exc:
            partial.unlink(missing_ok=True)
            raise ImmichError(f"cannot write {partial}: {exc}") from exc
        partial.replace(destination)
        return destination

    def update_asset(self, asset_id: str, **fields: Any) -> dict[str, Any]:
        """Update an asset via PATCH (canonical in v4), falling back to PUT on pre-v3 servers."""
        try:
            return self.patch_json(f"/assets/{asset_id}", fields)
        except ImmichError as exc:
            # Only fall back for a missing route, never for a deleted asset returning 404.
            if exc.status == 405 or (exc.status == 404 and "cannot patch" in str(exc).lower()):
                return self.put_json(f"/assets/{asset_id}", fields)
            raise

    # ---- people ----------------------------------------------------------

    def people(self, *, with_hidden: bool = False) -> list[dict[str, Any]]:
        collected: list[dict[str, Any]] = []
        page = 1
        while True:
            body = self.get_json(
                "/people",
                params={"page": page, "size": PAGE_SIZE, "withHidden": str(with_hidden).lower()},
            )
            if not isinstance(body, dict):
                raise ImmichError("GET /api/people did not return an object")
            collected.extend(body.get("people") or [])
            if not body.get("hasNextPage"):
                return collected
            page += 1

    # ---- albums ----------------------------------------------------------

    def albums(self) -> list[dict[str, Any]]:
        body = self.get_json("/albums")
        if not isinstance(body, list):
            raise ImmichError("GET /api/albums did not return a list")
        return body

    def album_video_ids(self, album_id: str) -> list[str]:
        """The videos in one album.

        `GET /albums/<id>` used to embed the member assets and stopped on v3.2, so this goes
        through the same paged video search the walk uses.
        """
        return [asset["id"] for asset in self.iter_videos(album_id=album_id) if asset.get("id")]

    def asset_thumbnail(self, asset_id: str, size: str = "preview") -> bytes | None:
        """A real still from the library, used by `doctor` to round-trip the ML container."""
        return self._thumbnail(f"/assets/{asset_id}/thumbnail", params={"size": size})

    def person_thumbnail(self, person_id: str) -> bytes | None:
        """None when the person has no usable thumbnail, which is not an error."""
        return self._thumbnail(f"/people/{person_id}/thumbnail")

    def _thumbnail(self, url: str, **kwargs: Any) -> bytes | None:
        """Immich answers 404 until its own thumbnail job has run, which is a wait, not a failure."""
        try:
            response = self.request("GET", url, headers={"Accept": "image/*"}, **kwargs)
        except ImmichError as exc:
            if exc.status in (404, 410):
                return None
            raise
        return response.content or None

    # ---- tags ------------------------------------------------------------

    def upsert_tags(self, names: list[str]) -> dict[str, str]:
        """Create tags by full slash path if needed; returns {value: id} for every name asked for."""
        if not names:
            return {}
        created = self.put_json("/tags", {"tags": names})
        if not isinstance(created, list):
            raise ImmichError("PUT /api/tags did not return a list")
        return {tag["value"]: tag["id"] for tag in created if "value" in tag and "id" in tag}

    def bulk_tag_assets(self, tag_ids: list[str], asset_ids: list[str]) -> int:
        if not tag_ids or not asset_ids:
            return 0
        body = self.put_json("/tags/assets", {"tagIds": tag_ids, "assetIds": asset_ids})
        return int(body.get("count", 0)) if isinstance(body, dict) else 0


def _is_legacy_search_shape(bucket: dict[str, Any]) -> bool:
    return ("nextPage" in bucket and "nextCursor" not in bucket) or (
        bucket.get("nextPage") not in (None, "") and not bucket.get("nextCursor")
    )


def _search_body(
    structured: bool,
    page: int,
    cursor: str | None,
    updated_after: str | None,
    album_id: str | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {"withExif": False, "size": PAGE_SIZE}
    if structured:
        filters: dict[str, Any] = {
            "type": {"eq": "VIDEO"},
            # Structured search omits the deleted/locked defaults that legacy flat search applied.
            "trashedAt": {"eq": None},
            "visibility": {"ne": "locked"},
        }
        if updated_after:
            filters["updatedAt"] = {"gt": updated_after}
        if album_id:
            filters["albumIds"] = {"any": [album_id]}
        body["filter"] = filters
        if cursor:
            body["cursor"] = cursor
        return body
    body["type"] = "VIDEO"
    body["page"] = page
    if updated_after:
        body["updatedAfter"] = updated_after
    if album_id:
        body["albumIds"] = [album_id]
    return body


def _json(response: httpx.Response) -> Any:
    if not response.content:
        return None
    try:
        return response.json()
    except ValueError as exc:
        raise ImmichError(
            f"{response.request.method} {response.request.url} returned non-JSON "
            f"({response.headers.get('content-type', 'unknown type')})"
        ) from exc


def _detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return (response.text or "").strip()[:200] or "<empty body>"
    if isinstance(body, dict):
        message = body.get("message") or body.get("error")
        if isinstance(message, list):
            return "; ".join(str(part) for part in message)
        if message:
            return str(message)
    return str(body)[:200]
