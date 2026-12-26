"""The visual pass end to end over a real generated video.

ffmpeg, PySceneDetect, the frame grabs, the thumbnails and the SQLite writes are all the
shipped code running for real. Only the two HTTP endpoints are replayed, because a test suite
cannot assume an Immich server and a GPU.
"""

from __future__ import annotations

import hashlib
import json
import threading
import zlib
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs

import httpx
import numpy as np
import pytest

from immich_moments.config import Config
from immich_moments.errors import ConfigError, ImmichError, MediaError
from immich_moments.immich import ImmichClient
from immich_moments.indexer import Indexer, IndexReport, _duration, in_shard, run_index
from immich_moments.ml import MLClient
from immich_moments.store import Store, TranscriptRecord, VectorFile

from conftest import COLOURS, SEGMENT_SECONDS

DIM = 32
ASSET_ID = "3f7b0b1a-0000-4000-8000-000000000001"
FRAME_LABEL = "a colour card"
FACE = json.dumps([1.0] + [0.0] * (DIM - 1))


def portrait_jpeg() -> bytes:
    """Any JPEG will do for a person thumbnail: the replayed ML container finds a face in it."""
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (256, 256), (180, 140, 120)).save(buffer, format="JPEG")
    return buffer.getvalue()


PORTRAIT = portrait_jpeg()


def stable_vector(text: str) -> np.ndarray:
    """A deterministic unit vector per string, so the same text always embeds the same way."""
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
    vector = np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)
    return vector / np.linalg.norm(vector)


def ml_transport() -> httpx.MockTransport:
    """Every frame embeds as the label vector, so the label path is exercised for real."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8", "replace")
        if "facial-recognition" in body:
            face = {"boundingBox": {"x1": 1, "y1": 1, "x2": 9, "y2": 9}, "score": 0.95, "embedding": FACE}
            return httpx.Response(200, json={"facial-recognition": [face]})
        if request.headers.get("content-type", "").startswith("multipart/"):
            return httpx.Response(200, json={"clip": json.dumps(stable_vector(FRAME_LABEL).tolist())})
        text = parse_qs(body)["text"][0]
        return httpx.Response(200, json={"clip": json.dumps(stable_vector(text).tolist())})

    return httpx.MockTransport(handler)


def immich_transport(
    video: Path,
    *,
    missing: bool = False,
    people: tuple[dict, ...] = (),
    albums: tuple[tuple[str, list[str]], ...] = (),
) -> httpx.MockTransport:
    """`albums` is (name, asset ids); membership comes back through the video search."""

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/albums"):
            return httpx.Response(
                200, json=[{"id": f"al{n}", "albumName": name} for n, (name, _) in enumerate(albums)]
            )
        if path.endswith("/thumbnail"):
            return httpx.Response(200, content=PORTRAIT, headers={"content-type": "image/jpeg"})
        if path.endswith("/search/metadata"):
            body = json.loads(request.content)
            wanted = ((body.get("filter") or {}).get("albumIds") or {}).get("any") or []
            items = [
                {
                    "id": ASSET_ID,
                    "originalFileName": "colour-cards.mp4",
                    "type": "VIDEO",
                    "duration": 18000,
                    "fileCreatedAt": "2026-06-01T12:00:00.000Z",
                    "updatedAt": "2026-06-01T12:00:00.000Z",
                }
            ]
            if wanted:
                members = albums[int(wanted[0].removeprefix("al"))][1]
                items = [item for item in items if item["id"] in members]
            if body.get("cursor") or not items:
                return httpx.Response(200, json={"assets": {"items": [], "nextCursor": None}})
            return httpx.Response(200, json={"assets": {"items": items, "nextCursor": "c2"}})
        if path.endswith("/people"):
            return httpx.Response(200, json={"people": list(people), "hasNextPage": False})
        if path.endswith("/original"):
            if missing:
                return httpx.Response(404, json={"message": "Not found"})
            return httpx.Response(200, content=video.read_bytes())
        raise AssertionError(f"unexpected {request.method} {path}")

    return httpx.MockTransport(handler)


@pytest.fixture
def labels_file(tmp_path: Path) -> Path:
    path = tmp_path / "labels.txt"
    path.write_text(f"# a comment\n{FRAME_LABEL}\na birthday cake\n\na dog\n", encoding="utf-8")
    return path


def index(
    config: Config,
    store: Store,
    video: Path,
    labels_file: Path,
    *,
    missing: bool = False,
    people: tuple[dict, ...] = (),
    albums: tuple[tuple[str, list[str]], ...] = (),
    prune: bool = False,
):
    store.check_model("test-clip", DIM, reindex=False)
    # Three labels cannot put any of them 2.3 deviations above the other two, and these tests
    # are about the indexing around the labels rather than about the floor.
    config.label_min_zscore = 1.0
    with (
        ImmichClient(
            config, transport=immich_transport(video, missing=missing, people=people, albums=albums)
        ) as immich,
        MLClient(config, "test-clip", "test-faces", transport=ml_transport()) as ml,
    ):
        return run_index(
            config,
            store,
            immich,
            ml,
            since=None,
            limit=None,
            phases=("visual",),
            labels_path=labels_file,
            reindex=False,
            prune=prune,
        )


def test_the_visual_pass_indexes_a_real_video(
    config: Config, store: Store, colour_video: Path, labels_file: Path
) -> None:
    report = index(config, store, colour_video, labels_file)

    assert report.discovered == 1
    assert report.visual_indexed == 1
    assert report.unavailable == []
    assert report.failed == []
    assert report.scenes == len(COLOURS)

    scenes = store.scenes_for(ASSET_ID)
    assert [scene["idx"] for scene in scenes] == [0, 1, 2]
    assert scenes[1]["start_seconds"] == pytest.approx(SEGMENT_SECONDS, abs=0.5)
    assert all(scene["label"] == FRAME_LABEL for scene in scenes)
    assert all(scene["vector_row"] is not None for scene in scenes)

    thumbs = sorted(path.name for path in config.thumbs_dir.glob("*.jpg"))
    assert thumbs == [f"{ASSET_ID}-000{i}.jpg" for i in range(3)]
    assert all((config.thumbs_dir / name).stat().st_size > 0 for name in thumbs)

    assert store.vectors().read_all().shape == (3, DIM)
    assert store.asset(ASSET_ID)["duration_seconds"] == pytest.approx(18.0, abs=0.3)
    assert store.asset(ASSET_ID)["has_audio"] == 1


def test_the_audio_sidecar_is_written_while_the_video_is_already_open(
    config: Config, store: Store, colour_video: Path, labels_file: Path
) -> None:
    index(config, store, colour_video, labels_file)
    sidecar = config.audio_dir / f"{ASSET_ID}.flac"
    assert sidecar.exists()
    assert sidecar.stat().st_size > 0


def test_a_video_without_audio_leaves_no_sidecar(
    config: Config, store: Store, silent_video: Path, labels_file: Path
) -> None:
    report = index(config, store, silent_video, labels_file)
    assert report.visual_indexed == 1
    assert not list(config.audio_dir.glob("*.flac"))
    assert store.asset(ASSET_ID)["has_audio"] == 0


def test_a_second_run_skips_what_is_already_indexed(
    config: Config, store: Store, colour_video: Path, labels_file: Path
) -> None:
    index(config, store, colour_video, labels_file)
    second = index(config, store, colour_video, labels_file)

    assert second.discovered == 1
    assert second.visual_indexed == 0
    assert store.vectors().read_all().shape == (3, DIM)


def test_a_404_original_is_recorded_and_the_run_carries_on(
    config: Config, store: Store, colour_video: Path, labels_file: Path
) -> None:
    report = index(config, store, colour_video, labels_file, missing=True)

    assert report.unavailable == ["colour-cards.mp4"]
    assert report.failed == []
    assert report.visual_indexed == 0
    assert store.asset(ASSET_ID)["status"] == "unavailable"
    assert store.assets_needing("visual") == []


def test_the_label_cache_is_reused_between_runs(
    config: Config, store: Store, colour_video: Path, labels_file: Path
) -> None:
    index(config, store, colour_video, labels_file)
    caches = list(config.data_dir.glob("labels-*.npz"))
    assert len(caches) == 1
    stamp = caches[0].stat().st_mtime_ns

    index(config, store, colour_video, labels_file)
    assert caches[0].stat().st_mtime_ns == stamp


def test_phase_timings_are_reported(
    config: Config, store: Store, colour_video: Path, labels_file: Path
) -> None:
    report = index(config, store, colour_video, labels_file)
    named = {timing.name: timing for timing in report.timings}
    assert set(named) >= {"discover", "people", "visual"}
    assert named["visual"].assets == 1
    assert named["visual"].seconds > 0


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (44100, 44.1),
        (15626, 15.626),
        (0, None),
        (None, None),
        ("", None),
        ("00:00:44.100000", 44.1),
        ("01:02:03.000000", 3723.0),
        ("not a duration", None),
    ],
)
def test_duration_parsing_covers_both_server_shapes(raw: object, expected: float | None) -> None:
    """Immich 3.2 sends integer milliseconds; older releases sent HH:MM:SS.ssssss."""
    result = _duration(raw)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)


# ---- the speech pass -----------------------------------------------------


class SilentTranscriber:
    """Stands in for Whisper: the audio pass is being tested, not the model."""

    def __init__(self) -> None:
        self.seen: list[Path] = []

    def transcribe(self, audio: Path):
        self.seen.append(audio)
        return [TranscriptRecord(1.0, 2.0, "happy birthday to you")]

    def unload(self) -> None:
        pass


def audio_pass(config: Config, store: Store, video: Path, transcriber, *, missing: bool = False):
    report = IndexReport()
    with (
        ImmichClient(config, transport=immich_transport(video, missing=missing)) as immich,
        MLClient(config, "test-clip", "test-faces", transport=ml_transport()) as ml,
    ):
        indexer = Indexer(config, store, immich, ml)
        with patch("immich_moments.transcribe.Transcriber", lambda _config: transcriber):
            indexer.audio_pass(report)
    return report


def test_speech_on_its_own_says_why_it_did_nothing(config: Config, store: Store, colour_video: Path) -> None:
    """`index --phase audio` before any visual pass has no sidecar to read, and said so with a 0."""
    store.check_model("test-clip", DIM, reindex=False)
    transcriber = SilentTranscriber()
    with (
        ImmichClient(config, transport=immich_transport(colour_video)) as immich,
        MLClient(config, "test-clip", "test-faces", transport=ml_transport()) as ml,
        patch("immich_moments.transcribe.Transcriber", lambda _config: transcriber),
    ):
        report = run_index(
            config,
            store,
            immich,
            ml,
            since=None,
            limit=None,
            phases=("audio",),
            labels_path=None,
            reindex=False,
        )

    assert report.discovered == 1
    assert report.audio_indexed == 0
    assert report.speech_needs_visual is True
    assert transcriber.seen == []


def test_a_video_the_visual_pass_has_not_reached_is_still_reported(config: Config, store: Store) -> None:
    """Half a library indexed is the ordinary case, and the half that was skipped went unsaid."""
    store.check_model("test-clip", DIM, reindex=False)
    for asset_id, name in (("ready", "done.mp4"), ("raw", "new.mp4")):
        store.upsert_asset(
            asset_id,
            original_file_name=name,
            file_created_at="2026-06-01T12:00:00Z",
            updated_at="2026-06-01T12:00:00Z",
            duration_seconds=10.0,
        )
    store.replace_scenes("ready", [], VectorFile(config.vectors_path, DIM), indexed_at="2026-06-01T12:00:00Z")

    report = IndexReport()
    with (
        patch("immich_moments.transcribe.Transcriber", lambda _config: SilentTranscriber()),
        patch.object(Indexer, "_index_one_audio", return_value=0) as transcribed,
    ):
        Indexer(config, store, None, None).audio_pass(report)

    assert report.speech_needs_visual is True
    assert [call.args[0] for call in transcribed.call_args_list] == ["ready"]


def test_a_missing_sidecar_is_taken_from_the_original_again(
    config: Config, store: Store, colour_video: Path, labels_file: Path
) -> None:
    """An interrupted run deletes the sidecar; believing it would file a talkative video as silent."""
    index(config, store, colour_video, labels_file)
    sidecar = config.audio_dir / f"{ASSET_ID}.flac"
    sidecar.unlink()

    transcriber = SilentTranscriber()
    report = audio_pass(config, store, colour_video, transcriber)

    assert report.segments == 1
    assert report.no_audio_track == 0
    assert report.speech_needs_visual is False
    assert transcriber.seen == [sidecar]
    assert store.asset(ASSET_ID)["has_audio"] == 1
    assert not sidecar.exists()  # tidied up once it has been read


def test_a_video_with_no_audio_track_is_recorded_as_such(
    config: Config, store: Store, silent_video: Path, labels_file: Path
) -> None:
    index(config, store, silent_video, labels_file)

    transcriber = SilentTranscriber()
    report = audio_pass(config, store, silent_video, transcriber)

    assert report.no_audio_track == 1
    assert report.no_speech == 0
    assert transcriber.seen == []
    assert store.asset(ASSET_ID)["audio_indexed_at"] is not None


def test_a_video_with_sound_but_no_speech_is_not_called_trackless(
    config: Config, store: Store, colour_video: Path, labels_file: Path
) -> None:
    class Speechless(SilentTranscriber):
        def transcribe(self, audio: Path):
            self.seen.append(audio)
            return []

    index(config, store, colour_video, labels_file)
    report = audio_pass(config, store, colour_video, Speechless())

    assert (report.no_speech, report.no_audio_track, report.segments) == (1, 0, 0)
    assert store.asset(ASSET_ID)["has_audio"] == 1


def test_a_404_during_re_extraction_is_recorded_not_raised(
    config: Config, store: Store, colour_video: Path, labels_file: Path
) -> None:
    index(config, store, colour_video, labels_file)
    (config.audio_dir / f"{ASSET_ID}.flac").unlink()

    report = audio_pass(config, store, colour_video, SilentTranscriber(), missing=True)

    assert report.unavailable == ["colour-cards.mp4"]
    assert report.failed == []


def test_a_speech_failure_is_written_down_and_cleared_by_the_run_that_works(
    config: Config, store: Store, colour_video: Path, labels_file: Path
) -> None:
    """Without a status, a video Whisper choked on is indistinguishable from one with no speech."""

    class Broken(SilentTranscriber):
        def transcribe(self, audio: Path):
            raise MediaError("whisper ran out of memory")

    index(config, store, colour_video, labels_file)
    report = audio_pass(config, store, colour_video, Broken())

    assert report.failed == [("colour-cards.mp4", "whisper ran out of memory")]
    assert [row["error"] for row in store.problem_assets()] == ["whisper ran out of memory"]

    audio_pass(config, store, colour_video, SilentTranscriber())

    assert store.problem_assets() == []


def test_transcript_segments_land_in_the_scene_that_was_playing(
    config: Config, store: Store, colour_video: Path, labels_file: Path
) -> None:
    class AtSeven(SilentTranscriber):
        def transcribe(self, audio: Path):
            self.seen.append(audio)
            return [TranscriptRecord(SEGMENT_SECONDS + 0.3, SEGMENT_SECONDS + 2.0, "blow out the candles")]

    index(config, store, colour_video, labels_file)
    audio_pass(config, store, colour_video, AtSeven())

    segment = store.transcript_for(ASSET_ID)[0]
    scenes = {scene["id"]: scene["idx"] for scene in store.scenes_for(ASSET_ID)}
    assert scenes[segment["scene_id"]] == 1


def catalogue(count: int) -> httpx.MockTransport:
    """A library of `count` videos on one page, for the discovery checkpoint tests."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/albums"):
            return httpx.Response(200, json=[])
        items = [
            {
                "id": f"{ASSET_ID[:-1]}{n}",
                "originalFileName": f"clip-{n}.mp4",
                "type": "VIDEO",
                "duration": 1000,
            }
            for n in range(count)
        ]
        return httpx.Response(200, json={"assets": {"items": items, "nextPage": None}})

    return httpx.MockTransport(handler)


def discover(config: Config, store: Store, *, count: int, limit: int | None) -> int:
    with ImmichClient(config, transport=catalogue(count)) as immich:
        return Indexer(config, store, immich, ml=None).discover(None, limit=limit)[0]


def test_a_truncated_discovery_does_not_move_the_checkpoint(config: Config, store: Store) -> None:
    """Otherwise `index --limit 5` hides the other 95 videos from every later --since auto."""
    assert discover(config, store, count=8, limit=3) == 3

    assert store.get_state("last_discovery") is None


def test_a_complete_discovery_moves_the_checkpoint(config: Config, store: Store) -> None:
    assert discover(config, store, count=8, limit=None) == 8

    assert store.get_state("last_discovery") is not None


def test_discovery_checkpoint_precedes_the_walk(config: Config, store: Store) -> None:
    """An upload during the walk must still be eligible for the next incremental run."""
    clock = {"now": "2026-10-26T10:00:00+00:00"}

    def handler(_request):
        clock["now"] = "2026-10-26T10:05:00+00:00"
        return httpx.Response(200, json={"assets": {"items": [{"id": "a1"}], "nextPage": None}})

    with (
        ImmichClient(config, transport=httpx.MockTransport(handler)) as immich,
        patch("immich_moments.indexer._now", side_effect=lambda: clock["now"]),
    ):
        Indexer(config, store, immich, ml=None).discover(None)
    assert store.get_state("last_discovery") == "2026-10-26T10:00:00+00:00"


def test_naming_someone_after_indexing_reaches_the_scenes_already_indexed(
    config: Config, store: Store, colour_video: Path, labels_file: Path
) -> None:
    """The face embeddings are kept, so a name given in Immich later needs no download."""
    first = index(config, store, colour_video, labels_file)
    assert first.faces_rematched == 0
    assert all(row["person_id"] is None for row in store.faces_with_embeddings())

    second = index(config, store, colour_video, labels_file, people=({"id": "p1", "name": "Anna"},))

    assert second.visual_indexed == 0
    assert second.people_refs == 1
    assert second.faces_rematched == len(COLOURS)
    assert [dict(row) for row in store.people_in_index()] == [{"name": "Anna", "scenes": len(COLOURS)}]


def test_prune_drops_the_videos_immich_no_longer_lists(
    config: Config, store: Store, colour_video: Path, labels_file: Path
) -> None:
    config.ensure_dirs()
    store.upsert_asset("stale", original_file_name="stale.mp4", file_created_at=None, updated_at=None)
    (config.audio_dir / "stale.flac").write_bytes(b"flac")
    (config.thumbs_dir / "stale-0000.jpg").write_bytes(b"jpg")

    report = index(config, store, colour_video, labels_file, prune=True)

    assert report.pruned == ["stale.mp4"]
    assert report.discovered == 1
    assert store.asset("stale") is None
    assert not (config.audio_dir / "stale.flac").exists()
    assert not (config.thumbs_dir / "stale-0000.jpg").exists()
    assert len(list(config.thumbs_dir.glob("*.jpg"))) == len(COLOURS)


def test_prune_refuses_a_partial_walk(config: Config, store: Store) -> None:
    from immich_moments.errors import ConfigError

    with ImmichClient(config, transport=catalogue(3)) as immich:
        indexer = Indexer(config, store, immich, ml=None)
        with pytest.raises(ConfigError, match="whole library"):
            indexer.discover(None, limit=2, prune=True)
        with pytest.raises(ConfigError, match="whole library"):
            indexer.discover("2026-01-01T00:00:00Z", prune=True)
    assert store.counts()["assets"] == 0


@pytest.mark.parametrize(
    "bad_page",
    [{}, {"assets": {}}, {"assets": {"items": [{"id": ""}]}}, {"assets": {"items": [], "nextCursor": "c2"}}],
)
def test_prune_keeps_the_index_if_a_later_catalogue_page_is_invalid(config, store, bad_page) -> None:
    store.upsert_asset("stale", original_file_name="stale.mp4", file_created_at=None, updated_at=None)
    store.set_state("last_discovery", "before")
    pages = iter([{"assets": {"items": [{"id": "keep"}], "nextCursor": "c2"}}, bad_page])
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=next(pages)))
    with ImmichClient(config, transport=transport) as immich:
        with pytest.raises(ImmichError, match=r"invalid asset page|invalid or repeated nextCursor"):
            Indexer(config, store, immich, ml=None).discover(None, prune=True)
    assert store.asset("stale") is not None
    assert store.get_state("last_discovery") == "before"


def test_album_membership_is_read_back_on_every_run(
    config: Config, store: Store, colour_video: Path, labels_file: Path
) -> None:
    """An album Immich holds no video in is not an album this index can filter by."""
    report = index(
        config,
        store,
        colour_video,
        labels_file,
        albums=(("Family 2026", [ASSET_ID]), ("Photos only", []), ("", [ASSET_ID])),
    )

    assert report.albums == 1
    assert [(row["name"], row["videos"]) for row in store.albums_in_index()] == [("Family 2026", 1)]


def test_in_shard_is_deterministic_disjoint_and_covers_all_ids() -> None:
    ids = [f"asset-{i:03d}" for i in range(50)]
    assert all(in_shard(asset_id, None) for asset_id in ids)

    buckets = [{asset_id for asset_id in ids if in_shard(asset_id, (idx, 4))} for idx in range(4)]
    assert set().union(*buckets) == set(ids)
    assert sum(len(bucket) for bucket in buckets) == len(ids)
    for asset_id in ids:
        expected = zlib.crc32(asset_id.encode("utf-8")) % 4
        assert [in_shard(asset_id, (idx, 4)) for idx in range(4)] == [idx == expected for idx in range(4)]


def _seed_assets(store: Store, asset_ids: list[str]) -> None:
    for pos, asset_id in enumerate(asset_ids):
        store.upsert_asset(
            asset_id,
            original_file_name=f"{asset_id}.mp4",
            file_created_at=f"2026-06-{pos + 1:02d}T12:00:00Z",
            updated_at="2026-06-01T12:00:00Z",
            duration_seconds=18.0,
        )


def test_parallel_visual_pass_matches_sequential_and_isolates_failures(
    tmp_path: Path, colour_video: Path, labels_file: Path
) -> None:
    asset_ids = ["ok-1", "ok-2", "ok-3", "missing-1", "broken-1"]
    video_bytes = colour_video.read_bytes()

    def multi_immich_transport() -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path.endswith("/people"):
                return httpx.Response(200, json={"people": [], "hasNextPage": False})
            if path.endswith("/original"):
                asset_id = path.split("/")[-2]
                if asset_id == "missing-1":
                    return httpx.Response(404, json={"message": "Not found"})
                if asset_id == "broken-1":
                    return httpx.Response(200, content=b"not a valid video file")
                return httpx.Response(200, content=video_bytes)
            raise AssertionError(f"unexpected {request.method} {path}")

        return httpx.MockTransport(handler)

    def run_with_workers(data_dir: Path, workers: int) -> tuple[IndexReport, dict[str, list[dict]], list]:
        cfg = Config(
            immich_url="http://immich.test",
            immich_api_key="key",
            ml_url="http://ml.test",
            data_dir=data_dir,
            label_min_zscore=1.0,
        )
        cfg.ensure_dirs()
        seen_progress: list[tuple[str, int, int, str]] = []
        progress_lock = threading.Lock()

        def track(phase: str, position: int, total: int, name: str) -> None:
            with progress_lock:
                seen_progress.append((phase, position, total, name))

        with (
            Store(cfg) as st,
            ImmichClient(cfg, transport=multi_immich_transport()) as immich,
            MLClient(cfg, "test-clip", "test-faces", transport=ml_transport()) as ml,
        ):
            st.check_model("test-clip", DIM, reindex=False)
            _seed_assets(st, asset_ids)
            from immich_moments.labels import build_label_index

            labels = build_label_index(ml, cfg.data_dir, labels_path=labels_file, min_zscore=1.0)
            report = IndexReport()
            Indexer(cfg, st, immich, ml, progress=track).visual_pass(report, labels, workers=workers)
            vectors = st.vectors().read_all()
            per_asset = {
                aid: [
                    {
                        "idx": row["idx"],
                        "label": row["label"],
                        "vector": vectors[row["vector_row"]].tolist(),
                    }
                    for row in st.scenes_for(aid)
                ]
                for aid in asset_ids
            }
            statuses = {aid: st.asset(aid)["status"] for aid in asset_ids}
        return report, per_asset, (seen_progress, statuses)

    seq_report, seq_scenes, (seq_progress, seq_statuses) = run_with_workers(tmp_path / "seq", workers=1)
    par_report, par_scenes, (par_progress, par_statuses) = run_with_workers(tmp_path / "par", workers=3)

    assert par_report.visual_indexed == seq_report.visual_indexed == 3
    assert par_report.scenes == seq_report.scenes == 3 * len(COLOURS)
    assert set(par_report.unavailable) == set(seq_report.unavailable) == {"missing-1.mp4"}
    assert len(par_report.failed) == len(seq_report.failed) == 1
    assert par_report.failed[0][0] == seq_report.failed[0][0] == "broken-1.mp4"
    assert par_statuses == seq_statuses
    assert par_statuses["missing-1"] == "unavailable"
    assert par_statuses["broken-1"] == "failed"
    for aid in ("ok-1", "ok-2", "ok-3"):
        assert par_scenes[aid] == seq_scenes[aid]
    assert sorted(pos for _, pos, _, _ in par_progress) == list(range(1, len(asset_ids) + 1))
    assert len(seq_progress) == len(asset_ids)


def test_shard_partitions_visual_and_audio_passes_before_limit(
    tmp_path: Path, colour_video: Path, labels_file: Path
) -> None:
    asset_ids = [f"vid-{i:02d}" for i in range(9)]
    cfg = Config(
        immich_url="http://immich.test",
        immich_api_key="key",
        ml_url="http://ml.test",
        data_dir=tmp_path / "data",
        label_min_zscore=1.0,
    )
    cfg.ensure_dirs()
    video_bytes = colour_video.read_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/original"):
            return httpx.Response(200, content=video_bytes)
        raise AssertionError(f"unexpected {request.method} {request.url.path}")

    with (
        Store(cfg) as st,
        ImmichClient(cfg, transport=httpx.MockTransport(handler)) as immich,
        MLClient(cfg, "test-clip", "test-faces", transport=ml_transport()) as ml,
    ):
        st.check_model("test-clip", DIM, reindex=False)
        _seed_assets(st, asset_ids)
        from immich_moments.labels import build_label_index

        labels = build_label_index(ml, cfg.data_dir, labels_path=labels_file, min_zscore=1.0)
        indexer = Indexer(cfg, st, immich, ml)

        shard_buckets = {s: [aid for aid in asset_ids if in_shard(aid, (s, 3))] for s in range(3)}
        target_shard = next(s for s, ids in shard_buckets.items() if len(ids) >= 2)
        report_limited = IndexReport()
        indexer.visual_pass(report_limited, labels, limit=1, shard=(target_shard, 3))
        assert report_limited.visual_indexed == 1

        for shard_idx in range(3):
            rep = IndexReport()
            indexer.visual_pass(rep, labels, shard=(shard_idx, 3))
            expected_remaining = (
                len(shard_buckets[shard_idx]) - 1
                if shard_idx == target_shard
                else len(shard_buckets[shard_idx])
            )
            assert rep.visual_indexed == expected_remaining
        assert st.counts()["visual_done"] == len(asset_ids)

        transcriber = SilentTranscriber()
        seen_by_shard: dict[int, set[str]] = {s: set() for s in range(3)}
        with patch("immich_moments.transcribe.Transcriber", lambda _config: transcriber):
            rep_audio_limited = IndexReport()
            indexer.audio_pass(rep_audio_limited, limit=1, shard=(target_shard, 3))
            assert rep_audio_limited.audio_indexed == 1
            seen_by_shard[target_shard].update(p.stem for p in transcriber.seen)

            for shard_idx in range(3):
                before = len(transcriber.seen)
                rep = IndexReport()
                indexer.audio_pass(rep, shard=(shard_idx, 3))
                seen_by_shard[shard_idx].update(p.stem for p in transcriber.seen[before:])
                assert seen_by_shard[shard_idx] == set(shard_buckets[shard_idx])
        assert st.counts()["audio_done"] == len(asset_ids)


def test_run_index_skip_discover_skips_discovery_and_albums(
    config: Config, store: Store, colour_video: Path, labels_file: Path
) -> None:
    store.check_model("test-clip", DIM, reindex=False)
    config.label_min_zscore = 1.0
    _seed_assets(store, [ASSET_ID])

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/people"):
            return httpx.Response(200, json={"people": [], "hasNextPage": False})
        if path.endswith("/original"):
            return httpx.Response(200, content=colour_video.read_bytes())
        raise AssertionError(f"discovery or albums should not be called: {request.method} {path}")

    with (
        ImmichClient(config, transport=httpx.MockTransport(handler)) as immich,
        MLClient(config, "test-clip", "test-faces", transport=ml_transport()) as ml,
    ):
        report = run_index(
            config,
            store,
            immich,
            ml,
            since=None,
            limit=None,
            phases=("visual",),
            labels_path=labels_file,
            reindex=False,
            skip_discover=True,
        )

    assert report.discovered == 0
    assert report.albums == 0
    assert report.visual_indexed == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shard": (0, 2), "prune": True, "reindex": False},
        {"shard": (0, 2), "prune": False, "reindex": True},
        {"skip_discover": True, "prune": True, "reindex": False},
    ],
)
def test_run_index_rejects_incompatible_shard_and_skip_discover(
    config: Config, store: Store, kwargs: dict
) -> None:
    with pytest.raises(ConfigError):
        run_index(
            config,
            store,
            None,
            None,
            since=None,
            limit=None,
            phases=("visual",),
            labels_path=None,
            **kwargs,
        )


def test_indexer_passes_scene_hwaccel_config_to_detect_scenes(
    config: Config, store: Store, colour_video: Path, labels_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config.scene_hwaccel = "auto"
    config.vaapi_device = "/dev/dri/renderD129"
    config.scene_detect_width = 960
    captured: dict[str, object] = {}

    import immich_moments.indexer as indexer_mod

    real_detect_scenes = indexer_mod.detect_scenes

    def spy_detect_scenes(*args, **kwargs):
        captured.update(kwargs)
        return real_detect_scenes(*args, **{**kwargs, "hwaccel": "none"})

    monkeypatch.setattr(indexer_mod, "detect_scenes", spy_detect_scenes)
    index(config, store, colour_video, labels_file)

    assert captured["hwaccel"] == "auto"
    assert captured["vaapi_device"] == "/dev/dri/renderD129"
    assert captured["detect_width"] == 960


def test_run_index_skips_asset_after_max_failures_until_retry_failed(
    config: Config, store: Store, colour_video: Path, labels_file: Path
) -> None:
    store.check_model("test-clip", DIM, reindex=False)
    config.label_min_zscore = 1.0
    config.max_failures = 2

    def run_once(*, missing_audio_fail: bool, retry_failed: bool = False):
        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path.endswith("/people"):
                return httpx.Response(200, json={"people": [], "hasNextPage": False})
            if path.endswith("/albums"):
                return httpx.Response(200, json=[])
            if path.endswith("/search/metadata"):
                body = json.loads(request.content)
                if body.get("cursor"):
                    return httpx.Response(200, json={"assets": {"items": [], "nextCursor": None}})
                return httpx.Response(
                    200,
                    json={
                        "assets": {
                            "items": [
                                {
                                    "id": ASSET_ID,
                                    "originalFileName": "colour-cards.mp4",
                                    "type": "VIDEO",
                                    "duration": 18000,
                                    "fileCreatedAt": "2026-06-01T12:00:00.000Z",
                                    "updatedAt": "2026-06-01T12:00:00.000Z",
                                }
                            ],
                            "nextCursor": "c2",
                        }
                    },
                )
            if path.endswith("/original"):
                if missing_audio_fail:
                    return httpx.Response(200, content=b"not a valid mp4")
                return httpx.Response(200, content=colour_video.read_bytes())
            raise AssertionError(f"unexpected {path}")

        with (
            ImmichClient(config, transport=httpx.MockTransport(handler)) as immich,
            MLClient(config, "test-clip", "test-faces", transport=ml_transport()) as ml,
        ):
            return run_index(
                config,
                store,
                immich,
                ml,
                since=None,
                limit=None,
                phases=("visual",),
                labels_path=labels_file,
                reindex=False,
                retry_failed=retry_failed,
            )

    r1 = run_once(missing_audio_fail=True)
    r2 = run_once(missing_audio_fail=True)
    r3 = run_once(missing_audio_fail=True)
    assert len(r1.failed) == 1
    assert len(r2.failed) == 1
    assert r3.failed == []  # capped after 2 failures
    assert store.asset(ASSET_ID)["failure_count"] == 2

    r4 = run_once(missing_audio_fail=False, retry_failed=True)
    assert r4.visual_indexed == 1
    assert store.asset(ASSET_ID)["failure_count"] == 0
    assert store.asset(ASSET_ID)["status"] == "indexed"
