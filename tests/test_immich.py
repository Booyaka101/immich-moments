"""Immich client against recorded responses, with no network anywhere."""

from __future__ import annotations

import concurrent.futures
import json
import threading
from pathlib import Path

import httpx
import pytest

from immich_moments.config import Config
from immich_moments.errors import AssetUnavailable, ImmichError
from immich_moments.immich import ImmichClient

RECORDED = json.loads((Path(__file__).parent / "fixtures" / "recorded.json").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def no_backoff_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Backoff is exercised for its arithmetic, not for its wall-clock cost."""
    slept: list[float] = []
    monkeypatch.setattr("immich_moments.immich.time.sleep", slept.append)
    return slept


def client(config: Config, handler) -> ImmichClient:
    return ImmichClient(config, transport=httpx.MockTransport(handler))


def json_response(payload, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=payload)


def test_server_version_and_models(config: Config) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path.endswith("/server/version"):
            return json_response(RECORDED["server_version"])
        if request.url.path.endswith("/admin/config"):
            return json_response(RECORDED["system_config"])
        raise AssertionError(f"unexpected path {request.url.path}")

    with client(config, handler) as immich:
        assert immich.server_version() == "v3.2.2"
        server_config = immich.system_config()
        assert immich.config_endpoint == "/admin/config"
        assert immich.model_names(server_config) == ("ViT-B-32__openai", "buffalo_l")
        assert immich.face_thresholds(server_config) == (0.7, 0.5)
    assert seen == ["/api/server/version", "/api/admin/config"]


@pytest.mark.parametrize("primary_status", [403, 404])
def test_system_config_falls_back_to_legacy_endpoint(config: Config, primary_status: int) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path.endswith("/admin/config"):
            return json_response({"message": "unavailable"}, status=primary_status)
        return json_response(RECORDED["system_config"])

    with client(config, handler) as immich:
        assert immich.model_names() == ("ViT-B-32__openai", "buffalo_l")
        assert immich.config_endpoint == "/system-config"
    assert seen == ["/api/admin/config", "/api/system-config"]


def test_system_config_preserves_403_when_legacy_endpoint_is_removed(config: Config) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        status = 403 if request.url.path.endswith("/admin/config") else 404
        return json_response({"message": "forbidden" if status == 403 else "not found"}, status=status)

    with client(config, handler) as immich, pytest.raises(ImmichError) as error:
        immich.system_config()
    assert error.value.status == 403


def test_system_config_explains_permissions_when_both_endpoints_forbid(config: Config) -> None:
    with (
        client(config, lambda _r: json_response({"message": "forbidden"}, status=403)) as immich,
        pytest.raises(ImmichError, match=r"adminConfig\.read") as error,
    ):
        immich.system_config()
    assert error.value.status == 403


def test_server_features_returns_flags_or_empty_when_missing(config: Config) -> None:
    flags = {"smartSearch": True, "facialRecognition": False}
    with client(config, lambda _r: json_response(flags)) as immich:
        assert immich.server_features() == flags
    with client(config, lambda _r: json_response({"message": "not found"}, status=404)) as immich:
        assert immich.server_features() == {}


@pytest.mark.parametrize("download", [False, True])
@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_redirects_never_forward_the_api_key(
    config: Config, tmp_path: Path, download: bool, status: int
) -> None:
    requests = []

    def handler(request):
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(status, headers={"location": "https://elsewhere.test/collect"})
        return httpx.Response(200, json={"major": 3, "minor": 2, "patch": 2})

    with client(config, handler) as immich, pytest.raises(ImmichError, match="redirect"):
        if download:
            immich.download_original("a1", tmp_path / "video.mp4")
        else:
            immich.server_version()
    assert len(requests) == 1
    assert requests[0].headers["x-api-key"] == config.immich_api_key
    assert not (tmp_path / "video.mp4").exists()


def test_model_names_without_admin_rights(config: Config) -> None:
    with client(config, lambda _r: json_response({"machineLearning": {}})) as immich:
        with pytest.raises(ImmichError, match="admin key"):
            immich.model_names()


def test_iter_videos_follows_continuation_on_an_empty_page(config: Config) -> None:
    pages = iter(
        [
            {"assets": {"items": [], "nextCursor": "cur-2"}},
            {"assets": {"items": [{"id": "keep"}], "nextCursor": None}},
        ]
    )
    with client(config, lambda _: json_response(next(pages))) as immich:
        assert list(immich.iter_videos()) == [{"id": "keep"}]
        assert immich.search_shape == "structured"


def test_iter_videos_does_not_switch_formats_after_the_first_page(config: Config) -> None:
    pages = iter(
        [
            json_response({"assets": {"items": [{"id": "keep"}], "nextCursor": "cur-2"}}),
            json_response({"message": "bad request"}, 400),
        ]
    )
    with client(config, lambda _: next(pages)) as immich, pytest.raises(ImmichError) as error:
        list(immich.iter_videos())
    assert error.value.status == 400


def test_iter_videos_rejects_a_repeated_cursor(config: Config) -> None:
    page = {"assets": {"items": [{"id": "keep"}], "nextCursor": "repeat"}}
    pages = iter([json_response(page), json_response(page)])
    with (
        client(config, lambda _: next(pages)) as immich,
        pytest.raises(ImmichError, match="repeated nextCursor"),
    ):
        list(immich.iter_videos())


def test_iter_videos_pages_the_structured_shape_first(config: Config) -> None:
    """v3.2+ and v4 use keyset cursor pagination and need explicit trashed/locked guards."""
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if "cursor" not in body:
            page = dict(RECORDED["search_page"])
            page["assets"] = {
                "count": len(page["assets"]["items"]),
                "items": page["assets"]["items"],
                "nextCursor": "cur-2",
            }
            return json_response(page)
        return json_response({"assets": {"count": 0, "items": [], "nextCursor": None}})

    with client(config, handler) as immich:
        videos = list(immich.iter_videos(updated_after="2026-01-01T00:00:00Z"))
        assert immich.search_shape == "structured"

    assert [v["originalFileName"] for v in videos] == ["umbra-short.mp4", "rotated_phone_clip.mp4"]
    assert seen[0]["filter"] == {
        "type": {"eq": "VIDEO"},
        "trashedAt": {"eq": None},
        "visibility": {"ne": "locked"},
        "updatedAt": {"gt": "2026-01-01T00:00:00Z"},
    }
    assert seen[1]["cursor"] == "cur-2"


def test_iter_videos_falls_back_to_the_flat_shape(config: Config) -> None:
    """An older server (< v3.2) rejects `filter` with 400; we switch to flat paging."""
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if "filter" in body:
            return json_response({"message": ["property filter should not exist"]}, status=400)
        if body["page"] == 1:
            page = dict(RECORDED["search_page"])
            page["assets"] = dict(page["assets"], nextPage=2)
            return json_response(page)
        return json_response({"assets": {"items": [], "nextPage": None}})

    with client(config, handler) as immich:
        videos = list(immich.iter_videos(updated_after="2026-01-01T00:00:00Z"))
        assert immich.search_shape == "flat"

    assert len(videos) == 2
    assert "filter" in seen[0]
    assert seen[1]["type"] == "VIDEO"
    assert seen[1]["updatedAfter"] == "2026-01-01T00:00:00Z"
    assert [b["page"] for b in seen[1:]] == [1, 2]


def test_iter_videos_falls_back_on_silent_legacy_shape_and_filters_type(config: Config) -> None:
    """A server ignoring `filter` returns `nextPage` without `nextCursor` (even on 1 page)."""
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if "filter" in body:
            return json_response(
                {
                    "assets": {
                        "items": [{"id": "photo-1", "type": "IMAGE"}],
                        "nextPage": 2,
                    }
                }
            )
        if body["page"] == 1:
            return json_response(
                {
                    "assets": {
                        "items": [
                            {"id": "v1", "type": "VIDEO"},
                            {"id": "photo-ignored", "type": "IMAGE"},
                            {"id": "v-no-type"},
                        ],
                        "nextPage": 2,
                    }
                }
            )
        return json_response({"assets": {"items": [{"id": "v2", "type": "VIDEO"}], "nextPage": ""}})

    with client(config, handler) as immich:
        videos = list(immich.iter_videos(updated_after="2026-01-01T00:00:00Z"))
        assert immich.search_shape == "flat"

    assert [item["id"] for item in videos] == ["v1", "v-no-type", "v2"]
    assert "filter" in seen[0]
    assert seen[1]["type"] == "VIDEO"
    assert seen[1]["updatedAfter"] == "2026-01-01T00:00:00Z"
    assert [b["page"] for b in seen[1:]] == [1, 2]


@pytest.mark.parametrize(
    "first_page,expected_shape",
    [
        ({"items": [{"id": "v1", "type": "VIDEO"}], "nextPage": None}, "flat"),
        ({"items": [{"id": "v1", "type": "VIDEO"}], "nextPage": 2, "nextCursor": None}, "flat"),
        ({"items": [{"id": "v1", "type": "VIDEO"}], "nextPage": "2", "nextCursor": ""}, "flat"),
        ({"items": [{"id": "v1", "type": "VIDEO"}], "nextPage": "", "nextCursor": None}, "structured"),
        ({"items": [{"id": "v1", "type": "VIDEO"}], "nextPage": 2, "nextCursor": "c2"}, "structured"),
    ],
)
def test_iter_videos_detects_legacy_shape_variants(
    config: Config, first_page: dict, expected_shape: str
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "cursor" in body:
            return json_response({"assets": {"items": [{"id": "v2", "type": "VIDEO"}], "nextCursor": None}})
        if "filter" in body:
            return json_response({"assets": first_page})
        if body["page"] == 1:
            return json_response(
                {
                    "assets": {
                        "items": [{"id": "v1", "type": "VIDEO"}],
                        "nextPage": 2 if first_page.get("nextPage") in (2, "2") else None,
                    }
                }
            )
        return json_response({"assets": {"items": [{"id": "v2", "type": "VIDEO"}], "nextPage": None}})

    with client(config, handler) as immich:
        videos = list(immich.iter_videos())
        assert immich.search_shape == expected_shape
    expected_ids = ["v1", "v2"] if first_page.get("nextPage") in (2, "2") else ["v1"]
    assert [v["id"] for v in videos] == expected_ids


def test_silent_legacy_fallback_prevents_prune_from_deleting_later_pages(config: Config, store) -> None:
    from immich_moments.indexer import Indexer

    for asset_id in ("page1-vid", "page2-vid"):
        store.upsert_asset(
            asset_id, original_file_name=f"{asset_id}.mp4", file_created_at=None, updated_at=None
        )
    store.upsert_asset("really-gone", original_file_name="gone.mp4", file_created_at=None, updated_at=None)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "filter" in body:
            return json_response({"assets": {"items": [{"id": "page1-vid", "type": "VIDEO"}], "nextPage": 2}})
        if body["page"] == 1:
            return json_response({"assets": {"items": [{"id": "page1-vid", "type": "VIDEO"}], "nextPage": 2}})
        return json_response({"assets": {"items": [{"id": "page2-vid", "type": "VIDEO"}], "nextPage": None}})

    with client(config, handler) as immich:
        found, gone = Indexer(config, store, immich, ml=None).discover(None, prune=True)
        assert immich.search_shape == "flat"

    assert found == 2
    assert gone == ["gone.mp4"]
    assert store.asset("page1-vid") is not None
    assert store.asset("page2-vid") is not None
    assert store.asset("really-gone") is None


def test_rate_limit_is_retried_and_honours_retry_after(config: Config, no_backoff_sleep: list[float]) -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"retry-after": "7"}, json={"message": "slow down"})
        if attempts == 2:
            return json_response({"message": "boom"}, status=503)
        return json_response(RECORDED["server_version"])

    config.max_retries = 5
    with client(config, handler) as immich:
        assert immich.server_version() == "v3.2.2"

    assert attempts == 3
    assert no_backoff_sleep[0] >= 7.0


def test_giving_up_names_the_last_failure(config: Config, no_backoff_sleep: list[float]) -> None:
    config.max_retries = 4
    with client(config, lambda _r: json_response({"message": "nope"}, status=503)) as immich:
        with pytest.raises(ImmichError, match=r"after 4 attempts: HTTP 503"):
            immich.server_version()

    # Sleeping after the last attempt is pure dead wait before an exception nobody can act on.
    assert len(no_backoff_sleep) == 3


def test_a_thumbnail_that_does_not_exist_yet_is_none_not_an_error(config: Config) -> None:
    """Immich 404s until its own thumbnail job has run, and `doctor` walks every named person."""
    with client(config, lambda _r: json_response({"message": "Not found"}, status=404)) as immich:
        assert immich.person_thumbnail("p1") is None
        assert immich.asset_thumbnail("a1") is None


def test_a_thumbnail_failure_that_is_not_a_404_still_raises(config: Config) -> None:
    with client(config, lambda _r: json_response({"message": "boom"}, status=422)) as immich:
        with pytest.raises(ImmichError, match="422"):
            immich.person_thumbnail("p1")


def test_a_rejected_key_says_so_in_english(config: Config) -> None:
    with client(config, lambda _r: json_response({"message": "Invalid API key"}, status=401)) as immich:
        with pytest.raises(ImmichError, match="IMMICH_API_KEY") as caught:
            immich.server_version()
    assert caught.value.status == 401


def test_a_forbidden_endpoint_blames_permissions_not_revocation(config: Config) -> None:
    with client(config, lambda _r: json_response({"message": "Missing asset.view"}, status=403)) as immich:
        with pytest.raises(ImmichError, match=r"permissions.*Missing asset\.view") as caught:
            immich.asset_thumbnail("a1")
    assert caught.value.status == 403
    assert "revoked" not in str(caught.value)


def test_other_errors_carry_the_server_detail(config: Config) -> None:
    with client(config, lambda _r: json_response({"message": ["bad", "worse"]}, status=422)) as immich:
        with pytest.raises(ImmichError, match="returned 422: bad; worse"):
            immich.server_version()


def test_download_original_streams_to_disk(config: Config, tmp_path: Path) -> None:
    payload = b"\x00\x01binary video bytes" * 100

    with client(config, lambda _r: httpx.Response(200, content=payload)) as immich:
        destination = immich.download_original("asset-1", tmp_path / "out" / "video.mp4")

    assert destination.read_bytes() == payload
    assert not list(destination.parent.glob("*.part"))


def test_a_missing_original_is_not_a_failed_run(config: Config, tmp_path: Path) -> None:
    with client(config, lambda _r: httpx.Response(404, json={"message": "Not found"})) as immich:
        with pytest.raises(AssetUnavailable, match="asset-gone"):
            immich.download_original("asset-gone", tmp_path / "video.mp4")
    assert not list(tmp_path.glob("video.mp4*"))


def test_people_pages_until_the_server_says_stop(config: Config) -> None:
    pages = [
        dict(RECORDED["people_page"], hasNextPage=True),
        {"people": [{"id": "c3", "name": "Walter"}], "hasNextPage": False},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(pages[int(request.url.params["page"]) - 1])

    with client(config, handler) as immich:
        assert [p["name"] for p in immich.people()] == ["Martin", "Elena", "Walter"]


def test_thumbnails_return_none_when_empty(config: Config) -> None:
    with client(config, lambda _r: httpx.Response(200, content=b"")) as immich:
        assert immich.person_thumbnail("p1") is None
        assert immich.asset_thumbnail("a1") is None


def test_tag_upsert_and_bulk_assign(config: Config) -> None:
    sent: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append((request.url.path, body))
        if request.url.path.endswith("/tags/assets"):
            return json_response({"count": len(body["assetIds"])})
        return json_response([{"id": f"tag-{i}", "value": value} for i, value in enumerate(body["tags"])])

    with client(config, handler) as immich:
        ids = immich.upsert_tags(["moments/people/Anna", "moments/scene/birthday cake"])
        assert ids == {"moments/people/Anna": "tag-0", "moments/scene/birthday cake": "tag-1"}
        assert immich.bulk_tag_assets(["tag-0"], ["a1", "a2"]) == 2
        assert immich.upsert_tags([]) == {}

    assert sent[-1][1] == {"tagIds": ["tag-0"], "assetIds": ["a1", "a2"]}


def test_no_request_is_made_for_an_empty_tag_assignment(config: Config) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not run
        raise AssertionError("an empty assignment must not hit the server")

    with client(config, handler) as immich:
        assert immich.bulk_tag_assets([], ["a1"]) == 0
        assert immich.bulk_tag_assets(["t1"], []) == 0


def test_a_non_json_body_is_reported_as_such(config: Config) -> None:
    response = httpx.Response(200, text="<html>proxy error</html>", headers={"content-type": "text/html"})
    with client(config, lambda _r: response) as immich:
        with pytest.raises(ImmichError, match="non-JSON"):
            immich.server_version()


def test_the_description_is_read_from_where_immich_actually_puts_it(config: Config) -> None:
    """PUT takes `description` at the top level; GET only ever returns it under `exifInfo`."""
    body = {"id": "a1", "exifInfo": {"description": "Grandma's camcorder tape"}}
    with client(config, lambda _r: httpx.Response(200, json=body)) as immich:
        assert immich.asset_annotations("a1").description == "Grandma's camcorder tape"


def test_an_asset_with_no_description_reads_as_empty(config: Config) -> None:
    body = {"id": "a1", "exifInfo": {"description": None, "make": "Canon"}}
    with client(config, lambda _r: httpx.Response(200, json=body)) as immich:
        assert immich.asset_annotations("a1").description == ""


def test_a_top_level_description_is_still_honoured(config: Config) -> None:
    """Cheap insurance in case a release starts returning it where the PUT expects it."""
    body = {"id": "a1", "description": "from the top", "exifInfo": {}}
    with client(config, lambda _r: httpx.Response(200, json=body)) as immich:
        assert immich.asset_annotations("a1").description == "from the top"


def test_the_tags_an_asset_already_carries_are_read_back(config: Config) -> None:
    """Write-back plans against these, so a second run has nothing left to add."""
    body = {
        "id": "a1",
        "exifInfo": {},
        "tags": [{"id": "t1", "value": "moments/people/Anna"}, {"id": "t2", "name": "orphan"}],
    }
    with client(config, lambda _r: httpx.Response(200, json=body)) as immich:
        assert immich.asset_annotations("a1").tags == {"moments/people/Anna"}


@pytest.mark.parametrize("structured_works", [True, False])
def test_album_members_are_asked_for_in_whichever_shape_the_server_takes(
    config: Config, structured_works: bool
) -> None:
    """v3.2 stopped embedding assets in the album detail, so membership is a filtered search."""
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if "filter" in body and not structured_works:
            return json_response({"message": ["property filter should not exist"]}, status=400)
        if structured_works:
            return json_response(
                {"assets": {"items": RECORDED["search_page"]["assets"]["items"], "nextCursor": None}}
            )
        return json_response(RECORDED["search_page"])

    with client(config, handler) as immich:
        assert len(immich.album_video_ids("al1")) == 2

    if structured_works:
        assert seen[-1]["filter"]["albumIds"] == {"any": ["al1"]}
        assert seen[-1]["filter"]["trashedAt"] == {"eq": None}
        assert seen[-1]["filter"]["visibility"] == {"ne": "locked"}
    else:
        assert seen[-1]["albumIds"] == ["al1"]


def test_update_asset_uses_patch_and_falls_back_only_for_missing_route(config: Config) -> None:
    methods: list[str] = []

    def patch_ok(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        return json_response({"id": "a1"})

    with client(config, patch_ok) as immich:
        assert immich.update_asset("a1", description="hello") == {"id": "a1"}
    assert methods == ["PATCH"]

    for status, message in ((405, "Method Not Allowed"), (404, "Cannot PATCH /api/assets/a1")):
        recorded: list[str] = []

        def fallback(
            request: httpx.Request,
            status: int = status,
            message: str = message,
            recorded: list[str] = recorded,
        ) -> httpx.Response:
            recorded.append(request.method)
            if request.method == "PATCH":
                return json_response({"message": message}, status=status)
            return json_response({"id": "a1"})

        with client(config, fallback) as immich:
            assert immich.update_asset("a1", description="hello") == {"id": "a1"}
        assert recorded == ["PATCH", "PUT"]

    methods = []

    def deleted_asset(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        return json_response({"message": "Asset not found"}, status=404)

    with client(config, deleted_asset) as immich, pytest.raises(ImmichError) as error:
        immich.update_asset("gone", description="hello")
    assert error.value.status == 404
    assert methods == ["PATCH"]


def test_v4_response_contract_without_total_and_with_nullable_fields(config: Config) -> None:
    """Immich v4 removed `assets.total`, defaults to SigLIP2, and allows null empty strings."""

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/admin/config"):
            return json_response(
                {
                    "machineLearning": {
                        "clip": {"modelName": "ViT-B-16-SigLIP2__webli"},
                        "facialRecognition": {"modelName": "buffalo_l", "minScore": 0.7, "maxDistance": 0.5},
                    }
                }
            )
        if path.endswith("/search/metadata"):
            return json_response(
                {
                    "assets": {
                        "count": 1,
                        "items": [{"id": "v1", "originalFileName": "clip.mp4", "duration": 12000}],
                        "nextCursor": None,
                    }
                }
            )
        if path.endswith("/assets/v1"):
            return json_response({"id": "v1", "exifInfo": {"description": None}, "tags": []})
        return json_response({"people": [{"id": "p1", "name": None}], "hasNextPage": False})

    with client(config, handler) as immich:
        assert immich.model_names() == ("ViT-B-16-SigLIP2__webli", "buffalo_l")
        assert list(immich.iter_videos()) == [{"id": "v1", "originalFileName": "clip.mp4", "duration": 12000}]
        assert immich.asset_annotations("v1").description == ""
        assert immich.people() == [{"id": "p1", "name": None}]


def test_throttle_is_thread_safe_across_concurrent_requests(
    config: Config, monkeypatch: pytest.MonkeyPatch, no_backoff_sleep: list[float]
) -> None:
    now = 100.0

    def fake_monotonic() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        no_backoff_sleep.append(seconds)
        now += seconds

    monkeypatch.setattr("immich_moments.immich.time.monotonic", fake_monotonic)
    monkeypatch.setattr("immich_moments.immich.time.sleep", fake_sleep)
    config.min_request_interval = 0.05

    barrier = threading.Barrier(4)
    with client(config, lambda _r: json_response(RECORDED["server_version"])) as immich:

        def call() -> None:
            barrier.wait(timeout=5)
            immich.server_version()

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for future in [pool.submit(call) for _ in range(4)]:
                future.result()

    assert len(no_backoff_sleep) == 3
    assert all(delay == pytest.approx(0.05) for delay in no_backoff_sleep)
    assert now == pytest.approx(100.15)
