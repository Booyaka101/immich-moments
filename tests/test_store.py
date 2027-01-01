"""SQLite index, the flat vector file, and the refusal to mix vector spaces."""

from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from immich_moments.config import Config
from immich_moments.errors import DimensionMismatch, MomentsError, StorageError
from immich_moments.store import CompactResult, FaceRecord, SceneRecord, Store, TranscriptRecord, VectorFile

from conftest import unit

NOW = "2026-09-16T10:00:00Z"


def seed_asset(store: Store, asset_id: str = "a1") -> None:
    store.upsert_asset(
        asset_id,
        original_file_name=f"{asset_id}.mp4",
        file_created_at="2026-06-01T00:00:00Z",
        updated_at="2026-06-01T00:00:00Z",
        duration_seconds=30.0,
    )


def assert_write_locked(store: Store, config: Config) -> None:
    assert store.db.in_transaction
    with sqlite3.connect(config.db_path, timeout=0) as other:
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            other.execute("BEGIN IMMEDIATE")


def test_scene_appends_hold_the_write_lock(store: Store, config: Config, monkeypatch) -> None:
    seed_asset(store)
    store.check_model("clip", 8, reindex=False)
    vectors = store.vectors()
    append = vectors.append

    def checked_append(vector):
        assert_write_locked(store, config)
        return append(vector)

    monkeypatch.setattr(vectors, "append", checked_append)
    store.replace_scenes("a1", [SceneRecord(0, 0, 5, vector=unit(1))], vectors, indexed_at=NOW)


def test_reclaim_holds_the_write_lock(store: Store, config: Config, monkeypatch) -> None:
    store.check_model("clip", 8, reindex=False)
    store.vectors().append(unit(1))
    truncate = VectorFile.truncate

    def checked_truncate(vectors, rows):
        assert_write_locked(store, config)
        truncate(vectors, rows)

    monkeypatch.setattr(VectorFile, "truncate", checked_truncate)
    store._reclaim_orphan_vectors()
    assert store.vectors().rows == 0


def test_rediscovered_unavailable_asset_can_be_retried(store: Store) -> None:
    seed_asset(store)
    store.set_asset_status("a1", "unavailable", "original was missing")
    seed_asset(store)
    assert [row["id"] for row in store.assets_needing("visual")] == ["a1"]
    assert store.asset("a1")["error"] is None


def test_rediscovered_failed_asset_keeps_its_diagnostic(store: Store) -> None:
    seed_asset(store)
    store.set_asset_status("a1", "failed", "corrupt video")
    seed_asset(store)
    assert store.asset("a1")["status"] == "failed"
    assert store.asset("a1")["error"] == "corrupt video"


def test_replacing_scenes_invalidates_the_visual_reference_cache(store: Store) -> None:
    seed_asset(store)
    store.check_model("clip", 8, reindex=False)
    store.set_state("visual_reference", '{"stamp": "clip:1", "cosine": 0.1}')
    store.replace_scenes("a1", [SceneRecord(0, 0, 5, vector=unit(1))], store.vectors(), indexed_at=NOW)
    assert store.get_state("visual_reference") is None


def test_reset_invalidates_the_visual_reference_cache(store: Store) -> None:
    store.set_state("visual_reference", '{"stamp": "clip:1", "cosine": 0.1}')
    store.reset_index()
    assert store.get_state("visual_reference") is None


def test_reset_removes_vectors_while_holding_the_write_lock(
    store: Store, config: Config, monkeypatch
) -> None:
    store.check_model("clip", 8, reindex=False)
    store.vectors().append(unit(1))
    path_type = type(config.vectors_path)
    unlink = path_type.unlink

    def checked_unlink(path, *args, **kwargs):
        if path == config.vectors_path:
            assert_write_locked(store, config)
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(path_type, "unlink", checked_unlink)
    store.reset_index()
    assert not config.vectors_path.exists()


def test_vector_file_round_trips_rows(config: Config) -> None:
    vectors = VectorFile(config.vectors_path, 8)
    assert vectors.rows == 0
    rows = [vectors.append(unit(seed)) for seed in range(3)]
    assert rows == [0, 1, 2]
    matrix = vectors.read_all()
    assert matrix.shape == (3, 8)
    assert matrix.dtype == np.float32
    np.testing.assert_allclose(matrix[1], unit(1), rtol=1e-6)


def test_a_mapped_vector_file_reads_the_same_and_lets_go_of_the_file(config: Config) -> None:
    vectors = VectorFile(config.vectors_path, 8)
    for seed in range(3):
        vectors.append(unit(seed))
    with vectors.mapped() as matrix:
        np.testing.assert_array_equal(matrix, vectors.read_all())
        np.testing.assert_allclose(vectors.read_one(2), unit(2), rtol=1e-6)
    # Windows refuses to delete a file that is still mapped, so reindex would break if the map
    # outlived the block.
    config.vectors_path.unlink()


def test_mapping_a_vector_file_that_is_not_there_yet_is_empty(config: Config) -> None:
    with VectorFile(config.vectors_path, 8).mapped() as matrix:
        assert matrix.shape == (0, 8)


def test_vector_file_rejects_the_wrong_shape(config: Config) -> None:
    vectors = VectorFile(config.vectors_path, 8)
    with pytest.raises(DimensionMismatch, match="expected a 8-dim vector"):
        vectors.append(np.zeros(4, dtype=np.float32))


def test_a_truncated_vector_file_is_reported_not_guessed(config: Config) -> None:
    vectors = VectorFile(config.vectors_path, 8)
    vectors.append(unit(0))
    config.vectors_path.write_bytes(config.vectors_path.read_bytes()[:-3])
    with pytest.raises(MomentsError, match="--reindex"):
        _ = vectors.rows


def test_a_model_change_refuses_to_mix_spaces(store: Store) -> None:
    store.check_model("ViT-B-32__openai", 512, reindex=False)
    store.check_model("ViT-B-32__openai", 512, reindex=False)  # unchanged, still fine

    with pytest.raises(DimensionMismatch) as caught:
        store.check_model("ViT-L-14__openai", 768, reindex=False)
    message = str(caught.value)
    assert "ViT-B-32__openai" in message and "ViT-L-14__openai" in message
    assert "--reindex" in message
    assert store.get_state("clip_model") == "ViT-B-32__openai"


def test_check_model_tracks_face_model_and_preserves_it_on_mismatch(store: Store) -> None:
    assert store.check_model("ViT-B-32__openai", 512, reindex=False, face_model="buffalo_l") is None
    assert store.get_state("face_model") == "buffalo_l"

    assert store.check_model("ViT-B-32__openai", 512, reindex=False, face_model="antelopev2") == "buffalo_l"
    assert store.get_state("face_model") == "buffalo_l"

    assert store.check_model("ViT-B-32__openai", 512, reindex=True, face_model="antelopev2") == "buffalo_l"
    assert store.get_state("face_model") == "antelopev2"


def test_searching_against_another_model_is_refused(store: Store) -> None:
    """`search` and `serve` embed the query with whatever the server says today."""
    store.check_model("ViT-B-32__openai", 512, reindex=False)
    store.assert_model("ViT-B-32__openai")

    with pytest.raises(DimensionMismatch, match="--reindex"):
        store.assert_model("ViT-L-14__openai")


def test_searching_an_empty_index_has_no_model_to_disagree_with(store: Store) -> None:
    store.assert_model("ViT-B-32__openai")


def test_vectors_appended_without_a_commit_are_reclaimed(store: Store, config: Config) -> None:
    """A run killed between the append and its transaction leaves rows nothing points at."""
    seed_asset(store)
    store.check_model("ViT-B-32__openai", 8, reindex=False)
    store.replace_scenes(
        "a1",
        [SceneRecord(0, 0.0, 10.0, vector=unit(1))],
        VectorFile(config.vectors_path, 8),
        indexed_at=NOW,
    )
    orphan = VectorFile(config.vectors_path, 8)
    orphan.append(unit(2))
    orphan.append(unit(3))
    assert orphan.rows == 3
    store.close()

    with Store(config) as reopened:
        assert reopened.vectors().rows == 1
        np.testing.assert_allclose(reopened.vectors().read_all()[0], unit(1), rtol=1e-6)


def test_a_torn_write_at_the_tail_is_reclaimed_too(store: Store, config: Config) -> None:
    store.check_model("ViT-B-32__openai", 8, reindex=False)
    config.vectors_path.write_bytes(bytes(13))
    store.close()

    with Store(config) as reopened:
        assert reopened.vectors().rows == 0


def test_reindex_clears_the_old_space(store: Store, config: Config) -> None:
    seed_asset(store)
    vectors = VectorFile(config.vectors_path, 8)
    store.check_model("ViT-B-32__openai", 8, reindex=False)
    store.replace_scenes(
        "a1",
        [SceneRecord(0, 0.0, 10.0, vector=unit(1), label="a cake")],
        vectors,
        indexed_at=NOW,
    )
    store.replace_transcript(
        "a1", [TranscriptRecord(1.0, 2.0, "happy birthday")], indexed_at=NOW, has_audio=True
    )
    assert store.counts()["scenes"] == 1

    store.check_model("ViT-L-14__openai", 768, reindex=True)

    counts = store.counts()
    assert counts["scenes"] == 0
    assert counts["segments"] == 0
    assert counts["assets"] == 1  # the asset list survives, only its derived data goes
    assert counts["visual_done"] == 0
    assert not config.vectors_path.exists()
    assert store.get_state("vector_dim") == "768"
    assert [row["id"] for row in store.assets_needing("visual")] == ["a1"]


def test_replacing_scenes_swaps_faces_too(store: Store, config: Config) -> None:
    seed_asset(store)
    vectors = VectorFile(config.vectors_path, 8)
    first = SceneRecord(
        0,
        0.0,
        5.0,
        vector=unit(1),
        faces=[FaceRecord("p1", "Anna", 0.2, 0.99, (1, 2, 3, 4))],
    )
    ids = store.replace_scenes("a1", [first], vectors, indexed_at=NOW)
    assert store.faces_for_scenes(ids)[ids[0]][0]["person_name"] == "Anna"

    second = SceneRecord(
        0, 0.0, 5.0, vector=unit(2), faces=[FaceRecord("p2", "Tom", 0.1, 0.98, (0, 0, 1, 1))]
    )
    ids = store.replace_scenes("a1", [second], vectors, indexed_at=NOW)
    faces = store.faces_for_scenes(ids)
    assert [face["person_name"] for face in faces[ids[0]]] == ["Tom"]
    assert store.db.execute("SELECT COUNT(*) AS n FROM scene_faces").fetchone()["n"] == 1


def test_the_people_in_the_index_are_counted_by_scene(store: Store, config: Config) -> None:
    """The UI offers these names, so an unmatched face must not become a nameless entry."""
    seed_asset(store)
    vectors = VectorFile(config.vectors_path, 8)
    store.replace_scenes(
        "a1",
        [
            SceneRecord(
                0,
                0.0,
                5.0,
                vector=unit(1),
                faces=[
                    FaceRecord("p1", "Anna", 0.2, 0.99, (1, 2, 3, 4)),
                    FaceRecord(None, None, None, 0.9, (5, 6, 7, 8)),
                ],
            ),
            SceneRecord(
                1, 5.0, 9.0, vector=unit(2), faces=[FaceRecord("p1", "Anna", 0.2, 0.9, (1, 2, 3, 4))]
            ),
        ],
        vectors,
        indexed_at=NOW,
    )

    assert [dict(row) for row in store.people_in_index()] == [{"name": "Anna", "scenes": 2}]


def test_transcript_segments_land_in_the_scene_they_fall_in(store: Store, config: Config) -> None:
    seed_asset(store)
    vectors = VectorFile(config.vectors_path, 8)
    scene_ids = store.replace_scenes(
        "a1",
        [SceneRecord(0, 0.0, 6.0, vector=unit(1)), SceneRecord(1, 6.0, 12.0, vector=unit(2))],
        vectors,
        indexed_at=NOW,
    )
    store.replace_transcript(
        "a1",
        [TranscriptRecord(1.0, 3.0, "first scene"), TranscriptRecord(7.0, 9.0, "second scene")],
        indexed_at=NOW,
        has_audio=True,
    )
    rows = store.transcript_for("a1")
    assert [row["scene_id"] for row in rows] == scene_ids
    assert store.asset("a1")["has_audio"] == 1


def test_a_segment_past_the_last_scene_still_lands_somewhere(store: Store, config: Config) -> None:
    """Whisper timestamps can run a fraction past the container duration."""
    seed_asset(store)
    vectors = VectorFile(config.vectors_path, 8)
    scene_ids = store.replace_scenes(
        "a1", [SceneRecord(0, 0.0, 6.0, vector=unit(1))], vectors, indexed_at=NOW
    )
    store.replace_transcript("a1", [TranscriptRecord(6.4, 7.0, "tail")], indexed_at=NOW, has_audio=True)
    assert store.transcript_for("a1")[0]["scene_id"] == scene_ids[0]


def test_fts_stays_in_step_with_the_segments(store: Store, config: Config) -> None:
    seed_asset(store)
    vectors = VectorFile(config.vectors_path, 8)
    store.replace_scenes("a1", [SceneRecord(0, 0.0, 6.0, vector=unit(1))], vectors, indexed_at=NOW)
    store.replace_transcript(
        "a1", [TranscriptRecord(0.0, 2.0, "happy birthday")], indexed_at=NOW, has_audio=True
    )
    matched = store.db.execute(
        "SELECT COUNT(*) AS n FROM transcript_fts WHERE transcript_fts MATCH ?", ("birthday",)
    ).fetchone()
    assert matched["n"] == 1

    store.replace_transcript("a1", [TranscriptRecord(0.0, 2.0, "goodbye")], indexed_at=NOW, has_audio=True)
    matched = store.db.execute(
        "SELECT COUNT(*) AS n FROM transcript_fts WHERE transcript_fts MATCH ?", ("birthday",)
    ).fetchone()
    assert matched["n"] == 0


def test_people_refs_drop_a_stale_dimension(store: Store) -> None:
    store.put_person_ref("p1", "Anna", unit(1, dim=512), NOW)
    store.put_person_ref("p2", "Tom", unit(2, dim=512), NOW)
    store.put_person_ref("p3", "Old", unit(3, dim=8), NOW)
    identities, matrix = store.people_refs()
    assert [name for _, name in identities] == ["Anna", "Tom"]
    assert matrix.shape == (2, 512)


def test_people_refs_are_empty_before_anything_is_indexed(store: Store) -> None:
    identities, matrix = store.people_refs()
    assert identities == []
    assert matrix.shape == (0, 0)


def test_vectors_without_an_index_says_what_to_run(store: Store) -> None:
    with pytest.raises(MomentsError, match="run `immich-moments index` first"):
        store.vectors()


def test_unavailable_assets_are_not_retried_forever(store: Store) -> None:
    seed_asset(store)
    seed_asset(store, "a2")
    store.set_asset_status("a2", "unavailable", "HTTP 404")
    assert [row["id"] for row in store.assets_needing("visual")] == ["a1"]
    assert store.counts()["unavailable"] == 1


def test_a_failed_transaction_leaves_nothing_behind(store: Store, config: Config) -> None:
    seed_asset(store)
    vectors = VectorFile(config.vectors_path, 8)
    store.replace_scenes("a1", [SceneRecord(0, 0.0, 6.0, vector=unit(1))], vectors, indexed_at=NOW)
    with pytest.raises(RuntimeError), store.transaction() as db:
        db.execute("DELETE FROM scenes")
        raise RuntimeError("something blew up mid-write")
    assert store.counts()["scenes"] == 1


def test_relabelling_rewrites_the_label_and_leaves_the_vector_alone(store: Store, config: Config) -> None:
    """`relabel` reads the vectors back, so a re-label must not disturb the rows they live in."""
    seed_asset(store)
    vectors = VectorFile(config.vectors_path, 8)
    store.replace_scenes(
        "a1",
        [
            SceneRecord(0, 0.0, 5.0, vector=unit(1), label="a garden", label_score=0.3),
            SceneRecord(1, 5.0, 9.0, vector=unit(2)),
            SceneRecord(2, 9.0, 12.0),
        ],
        vectors,
        indexed_at=NOW,
    )

    listed = store.labelled_scenes()
    assert [(row["vector_row"], row["label"]) for row in listed] == [(0, "a garden"), (1, None)]

    store.set_labels([(listed[0]["id"], None, None), (listed[1]["id"], "a birthday cake", 0.42)])

    after = store.labelled_scenes()
    assert [(row["vector_row"], row["label"]) for row in after] == [(0, None), (1, "a birthday cake")]
    assert [dict(row)["label_score"] for row in store.scenes_for("a1")][:2] == [None, 0.42]
    np.testing.assert_allclose(VectorFile(config.vectors_path, 8).read_all()[1], unit(2), rtol=1e-6)


def test_relabelling_nothing_is_not_a_write(store: Store) -> None:
    seed_asset(store)
    store.set_labels([])
    assert store.labelled_scenes() == []


def test_an_index_from_schema_one_gains_the_embedding_column(config: Config) -> None:
    import sqlite3

    from immich_moments.store import SCHEMA

    without = SCHEMA.replace("    bbox        TEXT,\n    embedding   BLOB\n", "    bbox        TEXT\n")
    assert without != SCHEMA
    config.db_path.parent.mkdir(parents=True, exist_ok=True)
    old = sqlite3.connect(config.db_path)
    old.executescript(without)
    old.close()

    with Store(config) as store:
        columns = {row["name"] for row in store.db.execute("PRAGMA table_info(scene_faces)")}
        assert "embedding" in columns
        asset_columns = {row["name"] for row in store.db.execute("PRAGMA table_info(assets)")}
        assert "failure_count" in asset_columns
        assert store.get_state("schema_version") == "4"


def test_pruning_drops_the_asset_with_everything_hanging_off_it(store: Store, config: Config) -> None:
    store.check_model("m", 8, reindex=False)
    vectors = VectorFile(config.vectors_path, 8)
    for asset_id in ("keep", "gone"):
        seed_asset(store, asset_id)
        store.replace_scenes(
            asset_id,
            [
                SceneRecord(
                    0, 0.0, 5.0, vector=unit(1), faces=[FaceRecord("p1", "Anna", 0.1, 0.9, (1, 2, 3, 4))]
                )
            ],
            vectors,
            indexed_at=NOW,
        )
        store.replace_transcript(
            asset_id, [TranscriptRecord(0.0, 2.0, f"spoken in {asset_id}")], indexed_at=NOW, has_audio=True
        )

    gone = store.prune_assets(["keep"])

    assert [row["id"] for row in gone] == ["gone"]
    assert store.asset("gone") is None
    assert store.scenes_for("gone") == []
    assert store.db.execute("SELECT COUNT(*) AS n FROM scene_faces").fetchone()["n"] == 1
    matched = store.db.execute(
        "SELECT COUNT(*) AS n FROM transcript_fts WHERE transcript_fts MATCH ?", ("gone",)
    ).fetchone()
    assert matched["n"] == 0
    assert store.prune_assets(["keep"]) == []


def test_a_rename_reaches_faces_that_have_no_embedding_to_re_match(store: Store, config: Config) -> None:
    store.check_model("m", 8, reindex=False)
    seed_asset(store)
    store.replace_scenes(
        "a1",
        [SceneRecord(0, 0.0, 5.0, vector=unit(1), faces=[FaceRecord("p1", "Anna", 0.1, 0.9, (1, 2, 3, 4))])],
        VectorFile(config.vectors_path, 8),
        indexed_at=NOW,
    )
    store.put_person_ref("p1", "Anna Lee", unit(1), NOW)

    assert store.rename_people() == 1
    (face,) = store.faces_for_scenes([store.scenes_for("a1")[0]["id"]]).popitem()[1]
    assert face["person_name"] == "Anna Lee"
    assert store.rename_people() == 0


def test_people_no_longer_named_lose_their_reference(store: Store) -> None:
    store.put_person_ref("p1", "Anna", unit(1), NOW)
    store.put_person_ref("p2", "Tom", unit(2), NOW)

    assert store.delete_person_refs_except(["p1"]) == 1
    identities, _ = store.people_refs()
    assert identities == [("p1", "Anna")]


def test_what_failed_is_listed_with_its_reason_until_the_asset_indexes(store: Store, config: Config) -> None:
    seed_asset(store)
    seed_asset(store, "a2")
    store.set_asset_status("a1", "failed", "ffmpeg: moov atom not found")
    store.set_asset_status("a2", "unavailable", "HTTP 404")

    listed = [(row["original_file_name"], row["status"], row["error"]) for row in store.problem_assets()]
    assert listed == [
        ("a1.mp4", "failed", "ffmpeg: moov atom not found"),
        ("a2.mp4", "unavailable", "HTTP 404"),
    ]

    store.replace_scenes(
        "a1", [SceneRecord(0, 0.0, 6.0, vector=None)], VectorFile(config.vectors_path, 8), indexed_at=NOW
    )
    assert [row["original_file_name"] for row in store.problem_assets()] == ["a2.mp4"]


def test_a_transcript_clears_the_failure_that_came_before_it(store: Store) -> None:
    """A speech pass that failed once and then worked should not read as broken forever."""
    seed_asset(store)
    store.set_asset_status("a1", "failed", "ffmpeg: no such file")

    store.replace_transcript(
        "a1", [TranscriptRecord(1.0, 2.0, "happy birthday")], has_audio=True, indexed_at=NOW
    )

    assert store.problem_assets() == []
    assert store.asset("a1")["error"] is None


def test_album_membership_is_replaced_not_merged(store: Store) -> None:
    """A video can leave an album at any time, and Immich never says so."""
    seed_asset(store)
    seed_asset(store, "a2")
    store.replace_albums([("a1", "al1", "Holiday"), ("a2", "al1", "Holiday")])

    assert store.replace_albums([("a1", "al1", "Holiday"), ("a1", "al2", "Birthdays")]) == 2

    assert [(row["name"], row["videos"]) for row in store.albums_in_index()] == [
        ("Birthdays", 1),
        ("Holiday", 1),
    ]


def test_albums_ignore_assets_the_index_has_never_seen(store: Store) -> None:
    """Immich albums hold photos and videos this run never walked; neither is searchable here."""
    seed_asset(store)

    assert store.replace_albums([("a1", "al1", "Holiday"), ("photo9", "al2", "Wallpapers")]) == 1

    assert [row["name"] for row in store.albums_in_index()] == ["Holiday"]


def test_store_sets_thirty_second_busy_timeout_on_write_and_read_only(store: Store, config: Config) -> None:
    assert store.db.execute("PRAGMA busy_timeout").fetchone()[0] == 30000
    with Store(config, read_only=True) as reader:
        assert reader.db.execute("PRAGMA busy_timeout").fetchone()[0] == 30000


def test_schema_three_index_migrates_failure_count_to_schema_four(config: Config) -> None:
    from immich_moments.store import SCHEMA

    without = SCHEMA.replace(",\n    failure_count      INTEGER NOT NULL DEFAULT 0", "")
    assert without != SCHEMA
    config.db_path.parent.mkdir(parents=True, exist_ok=True)
    old = sqlite3.connect(config.db_path)
    old.executescript(without)
    old.close()

    with Store(config) as store:
        cols = {row["name"] for row in store.db.execute("PRAGMA table_info(assets)")}
        assert "failure_count" in cols
        assert store.get_state("schema_version") == "4"


def test_failure_retry_cap_skips_exhausted_assets_until_updated_or_reset(
    store: Store, config: Config
) -> None:
    config.max_failures = 3
    seed_asset(store, "broken")
    seed_asset(store, "ok")

    for attempt in range(3):
        assert [row["id"] for row in store.assets_needing("visual")] == ["broken", "ok"]
        store.set_asset_status("broken", "failed", f"error {attempt + 1}")
        assert store.asset("broken")["failure_count"] == attempt + 1

    # Cap reached: skipped by default, still visible when cap disabled.
    assert [row["id"] for row in store.assets_needing("visual")] == ["ok"]
    assert [row["id"] for row in store.assets_needing("visual", max_failures=0)] == ["broken", "ok"]

    # Unchanged updated_at preserves failure_count; changed updated_at resets it.
    seed_asset(store, "broken")
    assert store.asset("broken")["failure_count"] == 3
    store.upsert_asset(
        "broken",
        original_file_name="broken.mp4",
        file_created_at="2026-06-01T00:00:00Z",
        updated_at="2026-06-02T00:00:00Z",
        duration_seconds=30.0,
    )
    assert store.asset("broken")["failure_count"] == 0
    assert store.asset("broken")["status"] == "pending"
    assert store.asset("broken")["error"] is None

    # Exhaust again, then reset_failed restores eligibility.
    for _ in range(3):
        store.set_asset_status("broken", "failed", "still broken")
    assert [row["id"] for row in store.assets_needing("visual")] == ["ok"]
    assert store.reset_failed() == 1
    assert store.asset("broken")["failure_count"] == 0
    assert [row["id"] for row in store.assets_needing("visual")] == ["broken", "ok"]

    # Successful visual or audio indexing resets failure_count.
    store.set_asset_status("broken", "failed", "transient")
    store.check_model("m", 8, reindex=False)
    store.replace_scenes(
        "broken", [SceneRecord(0, 0.0, 5.0, vector=unit(1))], store.vectors(), indexed_at=NOW
    )
    assert store.asset("broken")["failure_count"] == 0
    store.set_asset_status("broken", "failed", "audio error")
    assert store.asset("broken")["failure_count"] == 1
    store.replace_transcript("broken", [], indexed_at=NOW, has_audio=False)
    assert store.asset("broken")["failure_count"] == 0


def test_compact_vectors_reclaims_pruned_rows_without_memmap_and_keeps_live_data(
    store: Store, config: Config
) -> None:
    assert store.compact_vectors() == CompactResult(0, 0, 0, 0)
    store.check_model("clip", 8, reindex=False)
    vectors = store.vectors()
    for asset_id, seed_base in (("a1", 10), ("gone", 20), ("a2", 30)):
        seed_asset(store, asset_id)
        store.replace_scenes(
            asset_id,
            [
                SceneRecord(0, 0.0, 5.0, vector=unit(seed_base)),
                SceneRecord(1, 5.0, 10.0, vector=unit(seed_base + 1)),
            ],
            vectors,
            indexed_at=NOW,
        )

    assert store.compact_vectors() == CompactResult(6, 6, 0, 0)
    store.prune_assets(["a1", "a2"])
    assert vectors.rows == 6

    preview = store.compact_vectors(dry_run=True)
    assert preview == CompactResult(live_rows=4, file_rows=6, reclaimed_rows=2, bytes_saved=2 * 8 * 4)
    assert vectors.rows == 6
    with Store(config, read_only=True) as reader:
        assert reader.compact_vectors(dry_run=True) == preview

    result = store.compact_vectors()
    assert result == CompactResult(live_rows=4, file_rows=6, reclaimed_rows=2, bytes_saved=2 * 8 * 4)
    assert vectors.rows == 4
    assert not config.vectors_path.with_name("vectors.f32.compact.tmp").exists()

    live_a1 = store.scenes_for("a1")
    live_a2 = store.scenes_for("a2")
    assert [row["vector_row"] for row in (*live_a1, *live_a2)] == [0, 1, 2, 3]
    matrix = vectors.read_all()
    np.testing.assert_allclose(matrix[0], unit(10), rtol=1e-6)
    np.testing.assert_allclose(matrix[1], unit(11), rtol=1e-6)
    np.testing.assert_allclose(matrix[2], unit(30), rtol=1e-6)
    np.testing.assert_allclose(matrix[3], unit(31), rtol=1e-6)
    assert store.compact_vectors() == CompactResult(4, 4, 0, 0)


def test_compact_vectors_cleans_up_tmp_and_rolls_back_on_error(
    store: Store, config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.check_model("clip", 8, reindex=False)
    vectors = store.vectors()
    for asset_id, seed_base in (("gone", 10), ("keep", 20)):
        seed_asset(store, asset_id)
        store.replace_scenes(
            asset_id, [SceneRecord(0, 0.0, 5.0, vector=unit(seed_base))], vectors, indexed_at=NOW
        )
    store.prune_assets(["keep"])

    def fail_replace(_src, _dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr("immich_moments.store.os.replace", fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        store.compact_vectors()

    assert not config.vectors_path.with_name("vectors.f32.compact.tmp").exists()
    assert store.scenes_for("keep")[0]["vector_row"] == 1
    assert vectors.rows == 2


def test_compact_vectors_rejects_out_of_range_vector_row(store: Store, config: Config) -> None:
    store.check_model("clip", 8, reindex=False)
    seed_asset(store, "a1")
    store.replace_scenes("a1", [SceneRecord(0, 0.0, 5.0, vector=unit(1))], store.vectors(), indexed_at=NOW)
    store.db.execute("UPDATE scenes SET vector_row = 9 WHERE asset_id = 'a1'")
    with pytest.raises(StorageError, match="outside"):
        store.compact_vectors()


def test_counts_overview_and_asset_detail_capture_library_and_health(store: Store, config: Config) -> None:
    store.check_model("clip", 8, reindex=False)
    vectors = store.vectors()
    store.upsert_asset(
        "v1",
        original_file_name="v1.mp4",
        file_created_at="2026-06-01T00:00:00Z",
        updated_at="2026-06-01T00:00:00Z",
        duration_seconds=120.0,
    )
    store.replace_scenes(
        "v1",
        [
            SceneRecord(
                0,
                0.0,
                60.0,
                vector=unit(1),
                label="a birthday cake",
                label_score=3.2,
                thumb_path="v1-0.jpg",
                faces=[FaceRecord("p1", "Anna", 0.2, 0.99, (1, 2, 3, 4))],
            ),
            SceneRecord(1, 60.0, 120.0, vector=unit(2), label="blowing out candles", thumb_path="v1-1.jpg"),
        ],
        vectors,
        indexed_at=NOW,
    )
    store.replace_transcript(
        "v1",
        [TranscriptRecord(10.0, 12.0, "make a wish"), TranscriptRecord(2.0, 4.0, "look here")],
        indexed_at=NOW,
        has_audio=True,
    )
    store.replace_albums([("v1", "al2", "Summer"), ("v1", "al1", "Birthdays")])
    store.upsert_asset(
        "pending_v",
        original_file_name="pending.mp4",
        file_created_at="2026-06-02T00:00:00Z",
        updated_at="2026-06-02T00:00:00Z",
    )
    for idx in range(25):
        aid = f"fail_{idx:02d}"
        store.upsert_asset(
            aid,
            original_file_name=f"{aid}.mp4",
            file_created_at=f"2026-05-{(idx % 28) + 1:02d}T00:00:00Z",
            updated_at="2026-06-01T00:00:00Z",
        )
        store.set_asset_status(aid, "failed", f"err {idx}")
    store.upsert_asset(
        "exhausted",
        original_file_name="exhausted.mp4",
        file_created_at="2026-05-30T00:00:00Z",
        updated_at="2026-06-01T00:00:00Z",
    )
    for attempt in range(config.max_failures):
        store.set_asset_status("exhausted", "failed", f"fatal {attempt + 1}")
    store.upsert_asset(
        "gone",
        original_file_name="gone.mp4",
        file_created_at="2026-05-29T00:00:00Z",
        updated_at="2026-06-01T00:00:00Z",
    )
    store.set_asset_status("gone", "unavailable", "404")

    counts = store.counts()
    assert counts["pending_visual"] == len(store.assets_needing("visual")) == 26
    assert counts["pending_audio"] == len(store.assets_needing("audio")) == 26
    assert counts["failed"] == 26
    assert counts["retryable_failed"] == 25
    assert counts["exhausted_failed"] == 1
    assert counts["unavailable"] == 1

    overview = store.overview(limit=5, recent_limit=4)
    assert overview["top_people"] == [{"name": "Anna", "scenes": 1}]
    assert overview["top_albums"] == [{"name": "Birthdays", "videos": 1}, {"name": "Summer", "videos": 1}]
    assert [row["label"] for row in overview["top_labels"]] == ["a birthday cake", "blowing out candles"]
    assert len(overview["recent_videos"]) == 1
    recent = overview["recent_videos"][0]
    assert recent["asset_id"] == "v1"
    assert recent["label"] == "a birthday cake"
    assert recent["scenes"] == 2
    assert recent["segments"] == 2
    assert recent["thumb"] == "/thumbs/v1-0.jpg"
    assert recent["duration"] == "02:00"
    assert recent["first_scene_id"] == store.scenes_for("v1")[0]["id"]
    assert len(overview["health"]["problems"]) == 20
    assert overview["health"]["failed"] == 26
    assert overview["health"]["retryable_failed"] == 25
    assert overview["health"]["exhausted_failed"] == 1

    config.max_failures = 0
    uncapped = store.counts()
    assert uncapped["pending_visual"] == len(store.assets_needing("visual")) == 27
    assert uncapped["retryable_failed"] == 26
    assert uncapped["exhausted_failed"] == 0

    assert store.asset_detail("missing") is None
    assert store.asset_detail("gone") is None
    detail = store.asset_detail("v1")
    assert detail is not None
    assert detail["albums"] == ["Birthdays", "Summer"]
    assert [s["scene_index"] for s in detail["scenes"]] == [0, 1]
    assert detail["scenes"][0]["people"] == ["Anna"]
    assert [seg["text"] for seg in detail["transcript_segments"]] == ["look here", "make a wish"]
