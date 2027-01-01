"""The web UI over a seeded index, driven through FastAPI's TestClient."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from immich_moments.config import Config
from immich_moments.errors import DimensionMismatch
from immich_moments.store import FaceRecord, SceneRecord, Store, TranscriptRecord, VectorFile
from immich_moments.web.app import create_app

from conftest import unit

NOW = "2026-09-16T10:00:00Z"
DIM = 8
CANDLES = unit(11, DIM)
CAKE = unit(12, DIM)

SYSTEM_CONFIG = {
    "machineLearning": {
        "clip": {"modelName": "ViT-B-32__openai"},
        "facialRecognition": {"modelName": "buffalo_l", "minScore": 0.7, "maxDistance": 0.5},
    }
}


def immich_transport() -> httpx.MockTransport:
    return httpx.MockTransport(lambda _request: httpx.Response(200, json=SYSTEM_CONFIG))


def ml_transport(vector: np.ndarray) -> httpx.MockTransport:
    payload = {"clip": json.dumps([float(x) for x in vector])}
    return httpx.MockTransport(lambda _request: httpx.Response(200, json=payload))


@pytest.fixture
def seeded(config: Config) -> Config:
    with Store(config) as store:
        store.check_model("ViT-B-32__openai", DIM, reindex=False)
        vectors = VectorFile(config.vectors_path, DIM)
        store.upsert_asset(
            "birthday",
            original_file_name="birthday.mp4",
            file_created_at="2026-06-01T00:00:00Z",
            updated_at="2026-06-01T00:00:00Z",
            duration_seconds=930.0,
        )
        store.replace_scenes(
            "birthday",
            [
                SceneRecord(0, 0.0, 462.0, vector=CAKE, label="a living room", thumb_path="birthday-0.jpg"),
                SceneRecord(
                    1,
                    462.0,
                    480.0,
                    vector=CANDLES,
                    label="blowing out candles",
                    thumb_path="birthday-1.jpg",
                    faces=[
                        FaceRecord("p1", "Anna", 0.18, 0.99, (1, 2, 3, 4)),
                        FaceRecord("p2", "Tom", 0.24, 0.97, (5, 6, 7, 8)),
                    ],
                ),
            ],
            vectors,
            indexed_at=NOW,
        )
        store.replace_transcript(
            "birthday",
            [
                TranscriptRecord(10.0, 12.0, "is the camera on"),
                TranscriptRecord(30.0, 32.0, "put it on the table"),
                TranscriptRecord(463.0, 466.0, "happy birthday to you"),
            ],
            indexed_at=NOW,
            has_audio=True,
        )
        store.replace_albums([("birthday", "al1", "Family 2026")])
    (config.thumbs_dir / "birthday-1.jpg").write_bytes(b"\xff\xd8\xff\xdbnot really a jpeg\xff\xd9")
    return config


@pytest.fixture
def client(seeded: Config) -> Iterator[TestClient]:
    app = create_app(seeded, immich_transport=immich_transport(), ml_transport=ml_transport(CANDLES))
    with TestClient(app) as opened:
        yield opened


def test_the_page_renders_with_the_index_stats(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    body = response.text
    assert "immich-moments" in body
    assert "2 scenes" in body or ">2<" in body
    assert "/static/app.js" in body


def test_the_page_carries_its_own_icon_and_help(client: TestClient) -> None:
    body = client.get("/").text
    assert 'href="/static/icon.svg"' in body
    assert 'id="shortcuts" popover' in body
    icon = client.get("/static/icon.svg")
    assert icon.status_code == 200
    assert icon.headers["content-type"].startswith("image/svg+xml")


def test_stats_reports_what_is_indexed(client: TestClient) -> None:
    stats = client.get("/api/stats").json()
    assert stats["assets"] == 1
    assert stats["scenes"] == 2
    assert stats["segments"] == 3
    assert stats["visual_done"] == 1
    assert stats["clip_model"] == "ViT-B-32__openai"
    assert stats["visual_weight"] == 0.65


def test_search_returns_a_serialised_hit(client: TestClient) -> None:
    body = client.get("/api/search", params={"q": "blowing out candles"}).json()

    assert body["query"] == "blowing out candles"
    assert body["weight"] == 0.65
    assert body["count"] == 2
    top = body["hits"][0]
    assert top["asset_id"] == "birthday"
    assert top["scene_index"] == 1
    assert top["timestamp"] == "07:42"
    assert top["moment_seconds"] == 462.0
    assert top["duration"] == "00:18"
    assert top["label"] == "blowing out candles"
    assert top["people"] == ["Anna", "Tom"]
    assert top["transcript"] == "happy birthday to you"
    assert top["thumb"] == "/thumbs/birthday-1.jpg"
    assert top["immich_url"] == "http://immich.test/photos/birthday"


def test_the_card_links_to_the_public_url_not_the_api_one(seeded: Config) -> None:
    """In compose the API is a service name, and a link to it opens nothing anywhere."""
    seeded.immich_url = "http://immich-server:2283"
    seeded.immich_public_url = "http://nas.local:2283"
    app = create_app(seeded, immich_transport=immich_transport(), ml_transport=ml_transport(CANDLES))
    with TestClient(app) as client:
        body = client.get("/api/search", params={"q": "blowing out candles"}).json()

    assert body["hits"][0]["immich_url"] == "http://nas.local:2283/photos/birthday"


def test_the_weight_slider_reaches_the_ranking(client: TestClient) -> None:
    text_only = client.get("/api/search", params={"q": "happy birthday", "weight": 0.0}).json()
    assert text_only["weight"] == 0.0
    assert text_only["hits"][0]["visual_score"] == 0.0
    assert text_only["hits"][0]["text_score"] != 0.0
    assert text_only["hits"][0]["moment_seconds"] == 463.0


def test_search_can_be_pinned_to_one_asset(client: TestClient) -> None:
    body = client.get("/api/search", params={"q": "candles", "asset": "nothing-here"}).json()
    assert body["count"] == 0


def test_a_bad_query_is_a_422_not_a_traceback(client: TestClient) -> None:
    assert client.get("/api/search", params={"q": "x", "limit": 0}).status_code == 422
    assert client.get("/api/search", params={"q": "x", "limit": 1000}).status_code == 422
    assert client.get("/api/search", params={"q": "x", "weight": 2}).status_code == 422


def test_an_empty_search_says_what_is_missing(client: TestClient) -> None:
    response = client.get("/api/search", params={"q": ""})
    assert response.status_code == 400
    assert "person" in response.json()["detail"]


def test_a_person_filter_narrows_the_hits(client: TestClient) -> None:
    body = client.get("/api/search", params={"q": "candles", "person": "Anna"}).json()
    assert body["people"] == ["Anna"]
    assert [hit["scene_index"] for hit in body["hits"]] == [1]


def test_a_person_the_index_does_not_know_is_a_400_not_an_empty_page(client: TestClient) -> None:
    """A hand-edited URL should say the name is unknown rather than look like no matches."""
    response = client.get("/api/search", params={"q": "candles", "person": "Nobody"})

    assert response.status_code == 400
    assert "Nobody" in response.json()["detail"]
    assert "Anna" in response.json()["detail"]


def test_a_person_with_no_query_browses_that_person(client: TestClient) -> None:
    body = client.get("/api/search", params={"person": "Tom"}).json()
    assert body["count"] == 1
    assert body["hits"][0]["scene_index"] == 1
    assert body["hits"][0]["file_created_at"] == "2026-06-01T00:00:00Z"


def test_more_like_this_ranks_against_one_scene(client: TestClient) -> None:
    candles = client.get("/api/search", params={"q": "candles"}).json()["hits"][0]

    body = client.get("/api/search", params={"like": candles["scene_id"], "limit": 5}).json()

    assert body["like"]["scene_id"] == candles["scene_id"]
    assert body["like"]["label"] == "blowing out candles"
    assert [hit["scene_index"] for hit in body["hits"]] == [0]
    assert body["hits"][0]["score"] == body["hits"][0]["visual_score"]


def test_a_query_and_a_scene_to_rank_against_is_a_400(client: TestClient) -> None:
    response = client.get("/api/search", params={"q": "candles", "like": 1})
    assert response.status_code == 400
    assert "no query" in response.json()["detail"]


def test_a_scene_id_that_is_not_indexed_is_a_400(client: TestClient) -> None:
    response = client.get("/api/search", params={"like": 9999})
    assert response.status_code == 400
    assert "9999" in response.json()["detail"]


def test_the_people_endpoint_lists_who_the_index_knows(client: TestClient) -> None:
    body = client.get("/api/people").json()
    assert body["people"] == [
        {"name": "Anna", "scenes": 1},
        {"name": "Tom", "scenes": 1},
    ]


def test_thumbnails_are_served_from_the_data_directory(client: TestClient) -> None:
    response = client.get("/thumbs/birthday-1.jpg")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content.startswith(b"\xff\xd8")


def test_a_missing_thumbnail_is_a_404(client: TestClient) -> None:
    assert client.get("/thumbs/nope.jpg").status_code == 404


@pytest.mark.parametrize("name", ["..%2f..%2fmoments.sqlite3", "..%5c..%5cmoments.sqlite3"])
def test_a_traversing_thumbnail_name_cannot_escape(client: TestClient, name: str) -> None:
    assert client.get(f"/thumbs/{name}").status_code == 404


def test_a_dead_ml_container_answers_503_with_a_message(seeded: Config) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    seeded.max_retries = 1
    app = create_app(seeded, immich_transport=immich_transport(), ml_transport=httpx.MockTransport(refuse))
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/api/search", params={"q": "candles"})

    assert response.status_code == 503
    assert "cannot reach" in response.json()["error"]


def test_serving_without_credentials_fails_before_the_port_is_opened(tmp_path: Path) -> None:
    from immich_moments.errors import ConfigError

    with pytest.raises(ConfigError, match="IMMICH_URL"):
        create_app(Config(data_dir=tmp_path))


def test_a_search_does_not_run_on_the_event_loop(client: TestClient, monkeypatch) -> None:
    """It is blocking HTTP then SQLite: on the loop, one query freezes the page and the thumbnails."""
    import immich_moments.web.app as web

    on_loop: list[bool] = []
    real = web.run_search

    def record(*args, **kwargs):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            on_loop.append(False)
        else:
            on_loop.append(True)
        return real(*args, **kwargs)

    monkeypatch.setattr(web, "run_search", record)
    assert client.get("/api/search", params={"q": "candles"}).status_code == 200

    assert on_loop == [False]


def test_an_index_built_with_another_model_refuses_to_serve(seeded: Config) -> None:
    with Store(seeded) as store:
        store.set_state("clip_model", "ViT-L-14__openai")

    app = create_app(seeded, immich_transport=immich_transport(), ml_transport=ml_transport(CANDLES))
    with pytest.raises(DimensionMismatch, match="--reindex"), TestClient(app):
        pass  # pragma: no cover - startup raises


def test_a_date_range_keeps_only_the_videos_taken_inside_it(client: TestClient) -> None:
    """The one seeded video was filmed on 2026-06-01."""
    inside = client.get("/api/search", params={"q": "candles", "since": "2026-06-01"}).json()
    outside = client.get("/api/search", params={"q": "candles", "until": "2026-05-31"}).json()

    assert inside["since"] == "2026-06-01"
    assert inside["count"] == 2
    assert outside["count"] == 0


def test_a_date_range_alone_browses_those_videos(client: TestClient) -> None:
    body = client.get("/api/search", params={"since": "2026-01-01", "until": "2026-12-31"}).json()
    assert body["count"] == 2


def test_a_day_that_is_not_a_date_is_a_400(client: TestClient) -> None:
    response = client.get("/api/search", params={"q": "candles", "since": "last summer"})
    assert response.status_code == 400
    assert "2019-07-04" in response.json()["detail"]


def test_the_albums_endpoint_lists_what_the_index_can_filter_by(client: TestClient) -> None:
    body = client.get("/api/albums").json()
    assert body["albums"] == [{"name": "Family 2026", "videos": 1}]


def test_an_album_narrows_a_search_and_is_named_back(client: TestClient) -> None:
    body = client.get("/api/search", params={"q": "candles", "album": "Family 2026"}).json()
    assert body["albums"] == ["Family 2026"]
    assert [hit["scene_index"] for hit in body["hits"]] == [1, 0]

    empty = client.get("/api/search", params={"q": "candles", "album": "family 2026", "asset": "nope"})
    assert empty.json()["hits"] == []


def test_an_album_on_its_own_browses_without_a_query(client: TestClient) -> None:
    body = client.get("/api/search", params={"album": "Family 2026"}).json()
    assert body["count"] == 2
    assert body["query"] == ""


def test_an_album_the_index_does_not_know_is_a_400(client: TestClient) -> None:
    response = client.get("/api/search", params={"q": "candles", "album": "Holiday"})
    assert response.status_code == 400
    assert "Holiday" in response.json()["detail"]


def ml_by_phrase(answers: dict[str, np.ndarray], fallback: np.ndarray) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        text = parse_qs(request.content.decode())["text"][0]
        return httpx.Response(200, json={"clip": json.dumps([float(x) for x in answers.get(text, fallback)])})

    return httpx.MockTransport(handler)


LUKEWARM = (CANDLES + CAKE) / np.linalg.norm(CANDLES + CAKE)


def test_a_query_the_library_has_no_answer_for_says_so(seeded: Config) -> None:
    """Something always comes top, so a page of results is not on its own a match."""
    app = create_app(seeded, immich_transport=immich_transport(), ml_transport=ml_by_phrase({}, LUKEWARM))
    with TestClient(app) as client:
        body = client.get("/api/search", params={"q": "a helicopter"}).json()

    assert body["hits"]
    assert body["nothing_close"] is True


def test_a_query_it_does_answer_does_not(seeded: Config) -> None:
    app = create_app(
        seeded,
        immich_transport=immich_transport(),
        ml_transport=ml_by_phrase({"blowing out candles": CANDLES}, LUKEWARM),
    )
    with TestClient(app) as client:
        body = client.get("/api/search", params={"q": "blowing out candles"}).json()

    assert body["nothing_close"] is False


def test_overview_returns_stats_facets_recent_videos_and_health(seeded: Config) -> None:
    with Store(seeded) as store:
        store.upsert_asset(
            "broken",
            original_file_name="broken.mp4",
            file_created_at="2026-06-02T00:00:00Z",
            updated_at="2026-06-02T00:00:00Z",
        )
        store.set_asset_status("broken", "failed", "moov atom not found")

    app = create_app(seeded, immich_transport=immich_transport(), ml_transport=ml_transport(CANDLES))
    with TestClient(app) as client:
        body = client.get("/api/overview").json()

    assert body["stats"]["assets"] == 2
    assert body["stats"]["failed"] == 1
    assert body["stats"]["retryable_failed"] == 1
    assert body["stats"]["exhausted_failed"] == 0
    assert body["top_people"] == [{"name": "Anna", "scenes": 1}, {"name": "Tom", "scenes": 1}]
    assert body["top_albums"] == [{"name": "Family 2026", "videos": 1}]
    assert [row["label"] for row in body["top_labels"]] == ["a living room", "blowing out candles"]
    assert len(body["recent_videos"]) == 1
    recent = body["recent_videos"][0]
    assert recent["asset_id"] == "birthday"
    assert recent["label"] == "a living room"
    assert recent["scenes"] == 2
    assert recent["segments"] == 3
    assert recent["immich_url"] == "http://immich.test/photos/birthday"
    assert body["health"]["failed"] == 1
    assert body["health"]["retryable_failed"] == 1
    assert body["health"]["exhausted_failed"] == 0
    assert body["health"]["problems"] == [
        {
            "asset_id": "broken",
            "file_name": "broken.mp4",
            "status": "failed",
            "error": "moov atom not found",
        }
    ]


def test_asset_inspector_and_subtitles_vtt_endpoints(seeded: Config) -> None:
    with Store(seeded) as store:
        store.upsert_asset(
            "silent",
            original_file_name="silent.mp4",
            file_created_at="2026-06-02T00:00:00Z",
            updated_at="2026-06-02T00:00:00Z",
            duration_seconds=5.0,
        )
        store.replace_transcript("silent", [], indexed_at=NOW, has_audio=False)
        store.upsert_asset(
            "gone",
            original_file_name="gone.mp4",
            file_created_at="2026-06-03T00:00:00Z",
            updated_at="2026-06-03T00:00:00Z",
        )
        store.set_asset_status("gone", "unavailable", "HTTP 404")

    app = create_app(seeded, immich_transport=immich_transport(), ml_transport=ml_transport(CANDLES))
    with TestClient(app) as client:
        detail = client.get("/api/assets/birthday")
        assert detail.status_code == 200
        data = detail.json()
        assert data["asset_id"] == "birthday"
        assert data["duration"] == "15:30"
        assert data["albums"] == ["Family 2026"]
        assert data["video_url"] == "/api/videos/birthday"
        assert data["subtitles_url"] == "/api/assets/birthday/subtitles.vtt"
        assert data["immich_url"] == "http://immich.test/photos/birthday"
        assert [s["scene_index"] for s in data["scenes"]] == [0, 1]
        assert data["scenes"][1]["people"] == ["Anna", "Tom"]
        assert len(data["transcript_segments"]) == 3

        vtt = client.get("/api/assets/birthday/subtitles.vtt")
        assert vtt.status_code == 200
        assert vtt.headers["content-type"].startswith("text/vtt")
        assert vtt.headers["cache-control"] == "no-store"
        assert vtt.headers["x-content-type-options"] == "nosniff"
        assert vtt.text.startswith("WEBVTT\n\n")
        assert "00:07:43.000 --> 00:07:46.000\nhappy birthday to you" in vtt.text

        empty_vtt = client.get("/api/assets/silent/subtitles.vtt")
        assert empty_vtt.status_code == 200
        assert empty_vtt.text == "WEBVTT\n\n"

        for bad_id in ("missing", "gone", "bad..id"):
            assert client.get(f"/api/assets/{bad_id}").status_code == 404
            assert client.get(f"/api/assets/{bad_id}/subtitles.vtt").status_code == 404


def test_search_endpoint_supports_grouping_pagination_and_sort(seeded: Config) -> None:
    app = create_app(seeded, immich_transport=immich_transport(), ml_transport=ml_transport(CANDLES))
    with TestClient(app) as client:
        grouped = client.get("/api/search", params={"q": "candles", "group_by": "video"}).json()
        assert grouped["group_by"] == "video"
        assert grouped["total"] == 1
        assert grouped["has_more"] is False
        assert grouped["hits"][0]["more_in_video"] == 1

        page1 = client.get("/api/search", params={"q": "candles", "limit": 1, "offset": 0}).json()
        page2 = client.get("/api/search", params={"q": "candles", "limit": 1, "offset": 1}).json()
        assert page1["total"] == 2
        assert page1["has_more"] is True
        assert page2["offset"] == 1
        assert page2["has_more"] is False
        assert page1["hits"][0]["scene_id"] != page2["hits"][0]["scene_id"]

        browsed = client.get("/api/search", params={"album": "Family 2026", "sort": "oldest"}).json()
        assert browsed["sort"] == "oldest"
        assert browsed["total"] == 2

        assert client.get("/api/search", params={"q": "candles", "group_by": "bad"}).status_code == 400
        assert client.get("/api/search", params={"album": "Family 2026", "sort": "bad"}).status_code == 400
        assert client.get("/api/search", params={"q": "candles", "offset": -1}).status_code == 422
