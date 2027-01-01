"""SQLite index plus a flat float32 vector file living beside it."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Collection, Iterable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Config
from .errors import DimensionMismatch, MomentsError, StorageError

SCHEMA_VERSION = 4

SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
    id                 TEXT PRIMARY KEY,
    original_file_name TEXT NOT NULL DEFAULT '',
    file_created_at    TEXT,
    updated_at         TEXT,
    duration_seconds   REAL,
    has_audio          INTEGER,
    visual_indexed_at  TEXT,
    audio_indexed_at   TEXT,
    status             TEXT NOT NULL DEFAULT 'pending',
    error              TEXT,
    failure_count      INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS scenes (
    id             INTEGER PRIMARY KEY,
    asset_id       TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    idx            INTEGER NOT NULL,
    start_seconds  REAL NOT NULL,
    end_seconds    REAL NOT NULL,
    vector_row     INTEGER,
    label          TEXT,
    label_score    REAL,
    thumb_path     TEXT,
    UNIQUE (asset_id, idx)
);
CREATE INDEX IF NOT EXISTS scenes_asset ON scenes(asset_id);

CREATE TABLE IF NOT EXISTS scene_faces (
    id          INTEGER PRIMARY KEY,
    scene_id    INTEGER NOT NULL REFERENCES scenes(id) ON DELETE CASCADE,
    person_id   TEXT,
    person_name TEXT,
    distance    REAL,
    score       REAL,
    bbox        TEXT,
    embedding   BLOB
);
CREATE INDEX IF NOT EXISTS scene_faces_scene ON scene_faces(scene_id);

CREATE TABLE IF NOT EXISTS asset_albums (
    asset_id   TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    album_id   TEXT NOT NULL,
    album_name TEXT NOT NULL,
    PRIMARY KEY (asset_id, album_id)
);
CREATE INDEX IF NOT EXISTS asset_albums_name ON asset_albums(album_name);

CREATE TABLE IF NOT EXISTS people_refs (
    person_id  TEXT PRIMARY KEY,
    name       TEXT NOT NULL,
    vector     BLOB NOT NULL,
    dim        INTEGER NOT NULL,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS transcript_segments (
    id            INTEGER PRIMARY KEY,
    asset_id      TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    scene_id      INTEGER REFERENCES scenes(id) ON DELETE SET NULL,
    start_seconds REAL NOT NULL,
    end_seconds   REAL NOT NULL,
    text          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS transcript_asset ON transcript_segments(asset_id);
CREATE INDEX IF NOT EXISTS transcript_scene ON transcript_segments(scene_id);

CREATE VIRTUAL TABLE IF NOT EXISTS transcript_fts USING fts5(
    text,
    content='transcript_segments',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS transcript_ai AFTER INSERT ON transcript_segments BEGIN
    INSERT INTO transcript_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS transcript_ad AFTER DELETE ON transcript_segments BEGIN
    INSERT INTO transcript_fts(transcript_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS transcript_au AFTER UPDATE ON transcript_segments BEGIN
    INSERT INTO transcript_fts(transcript_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO transcript_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TABLE IF NOT EXISTS run_state (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


@dataclass(slots=True)
class FaceRecord:
    person_id: str | None
    person_name: str | None
    distance: float | None
    score: float
    bbox: tuple[int, int, int, int]
    embedding: np.ndarray | None = None


@dataclass(slots=True)
class SceneRecord:
    idx: int
    start_seconds: float
    end_seconds: float
    vector: np.ndarray | None = None
    label: str | None = None
    label_score: float | None = None
    thumb_path: str | None = None
    faces: list[FaceRecord] | None = None


@dataclass(slots=True)
class TranscriptRecord:
    start_seconds: float
    end_seconds: float
    text: str


@dataclass(frozen=True, slots=True)
class CompactResult:
    live_rows: int
    file_rows: int
    reclaimed_rows: int
    bytes_saved: int


class VectorFile:
    """Append-only float32 matrix. Row indices are handed out by `append`."""

    def __init__(self, path: Path, dim: int) -> None:
        self.path = path
        self.dim = dim

    @property
    def rows(self) -> int:
        if not self.path.exists():
            return 0
        size = self.path.stat().st_size
        stride = self.dim * 4
        if size % stride:
            raise MomentsError(
                f"{self.path} is {size} bytes, not a whole number of {self.dim}-dim vectors. "
                "Run `immich-moments index --reindex` to rebuild it."
            )
        return size // stride

    def append(self, vector: np.ndarray) -> int:
        vec = np.ascontiguousarray(vector, dtype=np.float32)
        if vec.shape != (self.dim,):
            raise DimensionMismatch(f"expected a {self.dim}-dim vector, got shape {vec.shape}")
        row = self.rows
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("ab") as handle:
            handle.write(vec.tobytes())
        return row

    def truncate(self, rows: int) -> None:
        """Drop everything past `rows`, including a half-written vector at the tail."""
        if not self.path.exists():
            return
        wanted = rows * self.dim * 4
        if self.path.stat().st_size > wanted:
            with self.path.open("r+b") as handle:
                handle.truncate(wanted)

    def read_all(self) -> np.ndarray:
        if not self.path.exists():
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.fromfile(self.path, dtype=np.float32).reshape(-1, self.dim)

    def read_one(self, row: int) -> np.ndarray:
        """One vector, without paying for the rest of the file."""
        stride = self.dim * 4
        with self.path.open("rb") as handle:
            handle.seek(row * stride)
            return np.frombuffer(handle.read(stride), dtype=np.float32)

    @contextmanager
    def mapped(self) -> Iterator[np.ndarray]:
        """The matrix as a read-only memory map, for a reader that only needs it briefly.

        Unlike `read_all` this costs page cache rather than heap, which matters because a search
        touches every row. Windows will not truncate or delete a mapped file, so the array must
        not outlive the block: `index --prune` and `--reindex` both rewrite this file.
        """
        rows = self.rows
        if rows == 0:
            yield np.zeros((0, self.dim), dtype=np.float32)
            return
        matrix = np.memmap(self.path, dtype=np.float32, mode="r", shape=(rows, self.dim))
        try:
            yield matrix
        finally:
            matrix._mmap.close()


class Store:
    def __init__(self, config: Config, *, read_only: bool = False) -> None:
        self.config = config
        self.path = config.db_path
        if read_only:
            self.db = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True, timeout=30.0)
            self.db.row_factory = sqlite3.Row
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # The web app runs searches in a worker thread, so the connection outlives its
        # creating thread. sqlite3.threadsafety is 3 on every build we support, and the app
        # holds a lock so only one thread is ever inside it.
        self.db = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False, timeout=30.0)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA busy_timeout=30000")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        self._migrate()
        self.set_state("schema_version", str(SCHEMA_VERSION))
        self._reclaim_orphan_vectors()

    def _migrate(self) -> None:
        """Apply additive schema migrations for older local indexes."""
        face_cols = {row["name"] for row in self.db.execute("PRAGMA table_info(scene_faces)")}
        if "embedding" not in face_cols:
            self.db.execute("ALTER TABLE scene_faces ADD COLUMN embedding BLOB")
        asset_cols = {row["name"] for row in self.db.execute("PRAGMA table_info(assets)")}
        if "failure_count" not in asset_cols:
            self.db.execute("ALTER TABLE assets ADD COLUMN failure_count INTEGER NOT NULL DEFAULT 0")

    def _reclaim_orphan_vectors(self) -> None:
        """Recover an uncommitted tail without truncating another process's active append."""
        with self.transaction():
            stored_dim = self.get_state("vector_dim")
            if stored_dim is None:
                return
            top = self.db.execute("SELECT MAX(vector_row) AS top FROM scenes").fetchone()["top"]
            rows = 0 if top is None else int(top) + 1
            VectorFile(self.config.vectors_path, int(stored_dim)).truncate(rows)

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        # All these transactions write. Acquire the lock before touching the vector file too.
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield self.db
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        else:
            self.db.execute("COMMIT")

    # ---- run state -------------------------------------------------------

    def get_state(self, key: str, default: str | None = None) -> str | None:
        row = self.db.execute("SELECT value FROM run_state WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def set_state(self, key: str, value: str) -> None:
        self.db.execute(
            "INSERT INTO run_state(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def vectors(self, dim: int | None = None) -> VectorFile:
        stored = self.get_state("vector_dim")
        if dim is None:
            if stored is None:
                raise MomentsError("nothing has been indexed yet; run `immich-moments index` first")
            dim = int(stored)
        return VectorFile(self.config.vectors_path, dim)

    def check_model(
        self, clip_model: str, dim: int, *, reindex: bool, face_model: str | None = None
    ) -> str | None:
        """Refuse to mix CLIP vector spaces and track `face_model`; returns the prior `face_model`."""
        stored_model = self.get_state("clip_model")
        stored_dim = self.get_state("vector_dim")
        stored_face = self.get_state("face_model")
        changed = (stored_model is not None and stored_model != clip_model) or (
            stored_dim is not None and int(stored_dim) != dim
        )
        if changed and not reindex:
            raise DimensionMismatch(
                f"the index was built with CLIP model {stored_model!r} ({stored_dim}-dim) but the "
                f"server now reports {clip_model!r} ({dim}-dim). Mixing the two would make every "
                "score meaningless. Re-run with --reindex to rebuild from scratch."
            )
        if reindex:
            self.reset_index()
        self.set_state("clip_model", clip_model)
        self.set_state("vector_dim", str(dim))
        # Preserve the recorded face model on a mismatch without --reindex so status/doctor keep warning.
        if face_model is not None and (stored_face is None or reindex or stored_face == face_model):
            self.set_state("face_model", face_model)
        return stored_face

    def assert_model(self, clip_model: str) -> None:
        """Searching is the other half of check_model: the query and the index share a space."""
        stored = self.get_state("clip_model")
        if stored is not None and stored != clip_model:
            raise DimensionMismatch(
                f"the index was built with CLIP model {stored!r} but the server now reports "
                f"{clip_model!r}. Every score would be meaningless. Run "
                "`immich-moments index --reindex` to rebuild."
            )

    def reset_index(self) -> None:
        with self.transaction() as db:
            db.execute("DELETE FROM transcript_segments")
            db.execute("DELETE FROM scenes")
            db.execute("DELETE FROM people_refs")
            db.execute(
                "UPDATE assets SET visual_indexed_at = NULL, audio_indexed_at = NULL, "
                "status = 'pending', error = NULL, failure_count = 0"
            )
            db.execute("DELETE FROM run_state WHERE key = 'visual_reference'")
            db.execute("INSERT INTO transcript_fts(transcript_fts) VALUES ('rebuild')")
            self.config.vectors_path.unlink(missing_ok=True)

    # ---- assets ----------------------------------------------------------

    def upsert_asset(
        self,
        asset_id: str,
        *,
        original_file_name: str,
        file_created_at: str | None,
        updated_at: str | None,
        duration_seconds: float | None = None,
    ) -> None:
        self.db.execute(
            """
            INSERT INTO assets (id, original_file_name, file_created_at, updated_at, duration_seconds)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                original_file_name = excluded.original_file_name,
                file_created_at    = excluded.file_created_at,
                updated_at         = excluded.updated_at,
                duration_seconds   = COALESCE(excluded.duration_seconds, assets.duration_seconds),
                failure_count      = CASE WHEN assets.updated_at IS NOT excluded.updated_at
                    THEN 0 ELSE assets.failure_count END,
                status             = CASE
                    WHEN assets.status = 'unavailable' THEN
                        CASE WHEN assets.visual_indexed_at IS NULL THEN 'pending' ELSE 'indexed' END
                    WHEN assets.status = 'failed' AND assets.updated_at IS NOT excluded.updated_at THEN
                        CASE WHEN assets.visual_indexed_at IS NULL THEN 'pending' ELSE 'indexed' END
                    ELSE assets.status END,
                error              = CASE
                    WHEN assets.status = 'unavailable' THEN NULL
                    WHEN assets.status = 'failed' AND assets.updated_at IS NOT excluded.updated_at THEN NULL
                    ELSE assets.error END
            """,
            (asset_id, original_file_name, file_created_at, updated_at, duration_seconds),
        )

    def set_media_info(self, asset_id: str, duration_seconds: float, has_audio: bool) -> None:
        """What ffprobe says about the file, which beats what the API said about the asset."""
        self.db.execute(
            "UPDATE assets SET duration_seconds = ?, has_audio = ? WHERE id = ?",
            (duration_seconds, int(has_audio), asset_id),
        )

    def set_asset_status(self, asset_id: str, status: str, error: str | None = None) -> None:
        if status == "failed":
            self.db.execute(
                "UPDATE assets SET status = ?, error = ?, failure_count = failure_count + 1 WHERE id = ?",
                (status, error, asset_id),
            )
            return
        self.db.execute("UPDATE assets SET status = ?, error = ? WHERE id = ?", (status, error, asset_id))

    def asset(self, asset_id: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()

    def assets_needing(self, phase: str, *, max_failures: int | None = None) -> list[sqlite3.Row]:
        column = {"visual": "visual_indexed_at", "audio": "audio_indexed_at"}[phase]
        cap = self.config.max_failures if max_failures is None else max_failures
        cap_clause, params = _retry_clause(cap)
        return self.db.execute(
            f"SELECT * FROM assets WHERE {column} IS NULL AND status != 'unavailable'{cap_clause} "  # noqa: S608
            "ORDER BY file_created_at DESC, id",
            params,
        ).fetchall()

    def reset_failed(self) -> int:
        """Reset failure counters on failed assets so the next pass retries them."""
        cursor = self.db.execute("UPDATE assets SET failure_count = 0 WHERE status = 'failed'")
        return cursor.rowcount

    def missing_assets(self, keep: Collection[str]) -> list[sqlite3.Row]:
        rows = self.db.execute("SELECT id, original_file_name FROM assets ORDER BY file_created_at")
        wanted = set(keep)
        return [row for row in rows if row["id"] not in wanted]

    def prune_assets(self, keep: Collection[str]) -> list[sqlite3.Row]:
        """Drop every asset not in `keep`, with its scenes, faces and transcript. Returns what went."""
        gone = self.missing_assets(keep)
        if gone:
            with self.transaction() as db:
                db.executemany("DELETE FROM assets WHERE id = ?", [(row["id"],) for row in gone])
                db.execute("DELETE FROM run_state WHERE key = 'visual_reference'")
        return gone

    def problem_assets(self, *, limit: int | None = None) -> list[sqlite3.Row]:
        """Assets whose last run left an error, so `doctor`, `status`, and `/api/overview` can report them."""
        sql = (
            "SELECT id AS asset_id, original_file_name, status, failure_count, error FROM assets "
            "WHERE status IN ('failed', 'unavailable') ORDER BY file_created_at, id"
        )
        if limit is not None:
            return self.db.execute(f"{sql} LIMIT ?", (limit,)).fetchall()
        return self.db.execute(sql).fetchall()

    def indexed_asset_ids(self) -> list[str]:
        """Assets with a visual index, oldest first, which is what write-back walks."""
        rows = self.db.execute(
            "SELECT id FROM assets WHERE visual_indexed_at IS NOT NULL ORDER BY file_created_at"
        ).fetchall()
        return [row["id"] for row in rows]

    def thumbnail_names(self) -> set[str]:
        """Thumbnail filenames still referenced by a scene, so the rest can be deleted."""
        rows = self.db.execute("SELECT thumb_path FROM scenes WHERE thumb_path IS NOT NULL").fetchall()
        return {row["thumb_path"] for row in rows}

    def counts(self) -> dict[str, int]:
        cap = self.config.max_failures
        cap_clause, cap_params = _retry_clause(cap)
        if cap > 0:
            exhausted_sql = "(SELECT COUNT(*) FROM assets WHERE status = 'failed' AND failure_count >= ?)"
            params: tuple[int, ...] = (*cap_params, *cap_params, *cap_params, cap)
        else:
            exhausted_sql = "0"
            params = ()
        one = self.db.execute(
            f"""
            SELECT (SELECT COUNT(*) FROM assets)                                     AS assets,
                   (SELECT COUNT(*) FROM scenes)                                     AS scenes,
                   (SELECT COUNT(*) FROM transcript_segments)                        AS segments,
                   (SELECT COUNT(*) FROM people_refs)                                AS people,
                   (SELECT COUNT(*) FROM assets WHERE visual_indexed_at IS NOT NULL) AS visual_done,
                   (SELECT COUNT(*) FROM assets WHERE audio_indexed_at IS NOT NULL)  AS audio_done,
                   (SELECT COUNT(*) FROM assets
                    WHERE visual_indexed_at IS NULL
                      AND status != 'unavailable'{cap_clause})                       AS pending_visual,
                   (SELECT COUNT(*) FROM assets
                    WHERE audio_indexed_at IS NULL
                      AND status != 'unavailable'{cap_clause})                       AS pending_audio,
                   (SELECT COUNT(*) FROM assets WHERE status = 'failed')             AS failed,
                   (SELECT COUNT(*) FROM assets
                    WHERE status = 'failed'{cap_clause})                             AS retryable_failed,
                   {exhausted_sql}                                                   AS exhausted_failed,
                   (SELECT COUNT(*) FROM assets WHERE status = 'unavailable')        AS unavailable
            """,  # noqa: S608
            params,
        ).fetchone()
        return dict(one)

    def overview(self, *, limit: int = 12, recent_limit: int = 8) -> dict:
        """Library summary, recent videos, and health problems for `/api/overview`."""
        counts = self.counts()
        label_rows = self.db.execute(
            "SELECT label, COUNT(*) AS scenes FROM scenes "
            "WHERE label IS NOT NULL AND label <> '' "
            "GROUP BY label ORDER BY scenes DESC, label LIMIT ?",
            (limit,),
        ).fetchall()
        recent_assets = self.db.execute(
            "SELECT id, original_file_name, file_created_at, duration_seconds FROM assets "
            "WHERE visual_indexed_at IS NOT NULL AND status != 'unavailable' "
            "ORDER BY file_created_at DESC, id LIMIT ?",
            (recent_limit,),
        ).fetchall()
        recent_videos = self._recent_video_entries(recent_assets)
        return {
            "counts": counts,
            "top_people": [
                {"name": row["name"], "scenes": row["scenes"]} for row in self.people_in_index()[:limit]
            ],
            "top_albums": [
                {"name": row["name"], "videos": row["videos"]} for row in self.albums_in_index()[:limit]
            ],
            "top_labels": [{"label": row["label"], "scenes": row["scenes"]} for row in label_rows],
            "recent_videos": recent_videos,
            "health": {
                "pending_visual": counts["pending_visual"],
                "pending_audio": counts["pending_audio"],
                "failed": counts["failed"],
                "retryable_failed": counts["retryable_failed"],
                "exhausted_failed": counts["exhausted_failed"],
                "unavailable": counts["unavailable"],
                "problems": [
                    {
                        "asset_id": row["asset_id"],
                        "file_name": row["original_file_name"],
                        "status": row["status"],
                        "error": row["error"],
                    }
                    for row in self.problem_assets(limit=20)
                ],
            },
        }

    def _recent_video_entries(self, recent_assets: Sequence[sqlite3.Row]) -> list[dict]:
        if not recent_assets:
            return []
        asset_ids = [row["id"] for row in recent_assets]
        placeholders = ",".join("?" * len(asset_ids))
        scene_rows = self.db.execute(
            f"SELECT id, asset_id, idx, label, thumb_path FROM scenes "  # noqa: S608
            f"WHERE asset_id IN ({placeholders}) ORDER BY asset_id, idx ASC",
            tuple(asset_ids),
        ).fetchall()
        scene_counts: dict[str, int] = {}
        first_scene: dict[str, sqlite3.Row] = {}
        for s in scene_rows:
            aid = s["asset_id"]
            scene_counts[aid] = scene_counts.get(aid, 0) + 1
            if aid not in first_scene:
                first_scene[aid] = s
        seg_rows = self.db.execute(
            f"SELECT asset_id, COUNT(*) AS n FROM transcript_segments "  # noqa: S608
            f"WHERE asset_id IN ({placeholders}) GROUP BY asset_id",
            tuple(asset_ids),
        ).fetchall()
        seg_counts = {row["asset_id"]: int(row["n"]) for row in seg_rows}
        entries: list[dict] = []
        for asset in recent_assets:
            aid = asset["id"]
            lead = first_scene.get(aid)
            dur = asset["duration_seconds"]
            entries.append(
                {
                    "asset_id": aid,
                    "file_name": asset["original_file_name"],
                    "file_created_at": asset["file_created_at"],
                    "duration_seconds": round(float(dur), 2) if dur is not None else None,
                    "duration": format_timestamp(dur) if dur is not None else None,
                    "scenes": scene_counts.get(aid, 0),
                    "segments": seg_counts.get(aid, 0),
                    "label": lead["label"] if lead is not None else None,
                    "thumb": f"/thumbs/{lead['thumb_path']}" if lead and lead["thumb_path"] else None,
                    "first_scene_id": int(lead["id"]) if lead is not None else None,
                    "immich_url": immich_asset_url(self.config.browser_url, aid),
                }
            )
        return entries

    def asset_detail(self, asset_id: str) -> dict | None:
        """Full scene timeline, faces, albums, and transcript for one indexed video."""
        row = self.asset(asset_id)
        if row is None or row["status"] == "unavailable":
            return None
        album_rows = self.db.execute(
            "SELECT album_name FROM asset_albums WHERE asset_id = ? ORDER BY album_name ASC",
            (asset_id,),
        ).fetchall()
        scenes = self.scenes_for(asset_id)
        faces = self.faces_for_scenes([int(s["id"]) for s in scenes])
        segments = self.transcript_for(asset_id)
        dur = row["duration_seconds"]
        return {
            "asset_id": row["id"],
            "file_name": row["original_file_name"],
            "file_created_at": row["file_created_at"],
            "duration_seconds": round(float(dur), 2) if dur is not None else None,
            "duration": format_timestamp(dur) if dur is not None else None,
            "has_audio": None if row["has_audio"] is None else bool(row["has_audio"]),
            "status": row["status"],
            "visual_indexed_at": row["visual_indexed_at"],
            "audio_indexed_at": row["audio_indexed_at"],
            "albums": [a["album_name"] for a in album_rows],
            "video_url": f"/api/videos/{asset_id}",
            "subtitles_url": f"/api/assets/{asset_id}/subtitles.vtt",
            "immich_url": immich_asset_url(self.config.browser_url, asset_id),
            "scenes": [
                {
                    "scene_id": int(s["id"]),
                    "scene_index": int(s["idx"]),
                    "start_seconds": round(float(s["start_seconds"]), 2),
                    "end_seconds": round(float(s["end_seconds"]), 2),
                    "timestamp": format_timestamp(float(s["start_seconds"])),
                    "duration": format_timestamp(float(s["end_seconds"]) - float(s["start_seconds"])),
                    "label": s["label"],
                    "label_score": round(float(s["label_score"]), 3)
                    if s["label_score"] is not None
                    else None,
                    "people": unique_names([f["person_name"] for f in faces.get(int(s["id"]), [])]),
                    "thumb": f"/thumbs/{s['thumb_path']}" if s["thumb_path"] else None,
                }
                for s in scenes
            ],
            "transcript_segments": [
                {
                    "id": int(seg["id"]),
                    "scene_id": int(seg["scene_id"]) if seg["scene_id"] is not None else None,
                    "start_seconds": round(float(seg["start_seconds"]), 2),
                    "end_seconds": round(float(seg["end_seconds"]), 2),
                    "timestamp": format_timestamp(float(seg["start_seconds"])),
                    "text": seg["text"],
                }
                for seg in segments
            ],
        }

    def compact_vectors(self, *, dry_run: bool = False) -> CompactResult:
        """Drop dead rows left by `--prune` or re-indexes from `vectors.f32` atomically."""
        # Skip BEGIN IMMEDIATE for dry runs so read-only SQLite connections (e.g. `status`) succeed.
        tx = nullcontext(self.db) if dry_run else self.transaction()
        with tx as db:
            stored_dim = self.get_state("vector_dim")
            if stored_dim is None or not self.config.vectors_path.exists():
                return CompactResult(live_rows=0, file_rows=0, reclaimed_rows=0, bytes_saved=0)
            dim = int(stored_dim)
            file_rows = VectorFile(self.config.vectors_path, dim).rows
            scenes = db.execute(
                "SELECT id, vector_row FROM scenes "
                "WHERE vector_row IS NOT NULL ORDER BY vector_row ASC, id ASC"
            ).fetchall()
            for scene in scenes:
                vrow = int(scene["vector_row"])
                if vrow < 0 or vrow >= file_rows:
                    raise StorageError(
                        f"scene {scene['id']} points to vector row {vrow}, outside {file_rows} row(s)"
                    )
            live_rows = len(scenes)
            already_compact = live_rows == file_rows and all(
                int(scene["vector_row"]) == idx for idx, scene in enumerate(scenes)
            )
            if already_compact:
                return CompactResult(
                    live_rows=live_rows, file_rows=file_rows, reclaimed_rows=0, bytes_saved=0
                )

            stride = dim * 4
            reclaimed_rows = file_rows - live_rows
            bytes_saved = max(0, reclaimed_rows * stride)
            if dry_run:
                return CompactResult(
                    live_rows=live_rows,
                    file_rows=file_rows,
                    reclaimed_rows=reclaimed_rows,
                    bytes_saved=bytes_saved,
                )

            tmp_path = self.config.vectors_path.with_name(f"{self.config.vectors_path.name}.compact.tmp")
            try:
                _copy_live_vector_rows(self.config.vectors_path, tmp_path, scenes, stride)
                os.replace(tmp_path, self.config.vectors_path)
                db.executemany(
                    "UPDATE scenes SET vector_row = ? WHERE id = ?",
                    [(idx, int(scene["id"])) for idx, scene in enumerate(scenes)],
                )
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise
            return CompactResult(
                live_rows=live_rows,
                file_rows=file_rows,
                reclaimed_rows=reclaimed_rows,
                bytes_saved=bytes_saved,
            )

    # ---- scenes ----------------------------------------------------------

    def replace_scenes(
        self, asset_id: str, scenes: Sequence[SceneRecord], vectors: VectorFile, *, indexed_at: str
    ) -> list[int]:
        """Swap in a fresh set of scenes for one asset and mark its visual phase done."""
        scene_ids: list[int] = []
        with self.transaction() as db:
            rows = [vectors.append(s.vector) if s.vector is not None else None for s in scenes]
            db.execute("DELETE FROM run_state WHERE key = 'visual_reference'")
            db.execute("DELETE FROM scenes WHERE asset_id = ?", (asset_id,))
            for scene, row in zip(scenes, rows, strict=True):
                cursor = db.execute(
                    "INSERT INTO scenes (asset_id, idx, start_seconds, end_seconds, vector_row, "
                    "label, label_score, thumb_path) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        asset_id,
                        scene.idx,
                        scene.start_seconds,
                        scene.end_seconds,
                        row,
                        scene.label,
                        scene.label_score,
                        scene.thumb_path,
                    ),
                )
                scene_id = int(cursor.lastrowid)
                scene_ids.append(scene_id)
                for face in scene.faces or []:
                    db.execute(
                        "INSERT INTO scene_faces (scene_id, person_id, person_name, distance, score, bbox, "
                        "embedding) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            scene_id,
                            face.person_id,
                            face.person_name,
                            face.distance,
                            face.score,
                            json.dumps(list(face.bbox)),
                            _blob(face.embedding),
                        ),
                    )
            db.execute(
                "UPDATE assets SET visual_indexed_at = ?, status = 'indexed', error = NULL, "
                "failure_count = 0 WHERE id = ?",
                (indexed_at, asset_id),
            )
        return scene_ids

    def scenes_for(self, asset_id: str) -> list[sqlite3.Row]:
        return self.db.execute("SELECT * FROM scenes WHERE asset_id = ? ORDER BY idx", (asset_id,)).fetchall()

    def labelled_scenes(self) -> list[sqlite3.Row]:
        """Every scene that has a vector, with the label it currently carries."""
        return self.db.execute(
            "SELECT id, vector_row, label FROM scenes WHERE vector_row IS NOT NULL ORDER BY vector_row"
        ).fetchall()

    def set_labels(self, labels: Sequence[tuple[int, str | None, float | None]]) -> None:
        """Re-label scenes in place. The vectors they were derived from do not change."""
        if not labels:
            return
        with self.transaction() as db:
            db.executemany(
                "UPDATE scenes SET label = ?, label_score = ? WHERE id = ?",
                [(label, score, scene_id) for scene_id, label, score in labels],
            )

    def faces_for_scenes(self, scene_ids: Sequence[int]) -> dict[int, list[sqlite3.Row]]:
        if not scene_ids:
            return {}
        placeholders = ",".join("?" * len(scene_ids))
        rows = self.db.execute(
            f"SELECT * FROM scene_faces WHERE scene_id IN ({placeholders}) "  # noqa: S608
            "AND person_id IS NOT NULL ORDER BY distance",
            tuple(scene_ids),
        ).fetchall()
        grouped: dict[int, list[sqlite3.Row]] = {}
        for row in rows:
            grouped.setdefault(row["scene_id"], []).append(row)
        return grouped

    def faces_with_embeddings(self) -> list[sqlite3.Row]:
        """Every stored face that can be matched again without the frame it came from."""
        return self.db.execute(
            "SELECT id, scene_id, person_id, person_name, embedding FROM scene_faces "
            "WHERE embedding IS NOT NULL ORDER BY scene_id, id"
        ).fetchall()

    def set_face_matches(self, matches: Sequence[tuple[str | None, str | None, float | None, int]]) -> None:
        if not matches:
            return
        with self.transaction() as db:
            db.executemany(
                "UPDATE scene_faces SET person_id = ?, person_name = ?, distance = ? WHERE id = ?", matches
            )

    def rename_people(self) -> int:
        """Carry a rename in Immich onto faces that have no embedding to re-match. Rows changed."""
        cursor = self.db.execute(
            "UPDATE scene_faces SET person_name = "
            "(SELECT name FROM people_refs WHERE people_refs.person_id = scene_faces.person_id) "
            "WHERE embedding IS NULL AND person_id IN (SELECT person_id FROM people_refs) "
            "AND person_name IS NOT "
            "(SELECT name FROM people_refs WHERE people_refs.person_id = scene_faces.person_id)"
        )
        return cursor.rowcount

    def replace_albums(self, memberships: Sequence[tuple[str, str, str]]) -> int:
        """Swap in album membership as Immich has it now. Returns the albums that hold a video.

        Albums are cheap to re-read and a video can leave one at any time, so this replaces
        rather than merges. Rows for assets the index has never seen are dropped on the way in.
        """
        with self.transaction() as db:
            db.execute("DELETE FROM asset_albums")
            db.executemany(
                "INSERT OR IGNORE INTO asset_albums (asset_id, album_id, album_name) "
                "SELECT ?, ?, ? WHERE EXISTS (SELECT 1 FROM assets WHERE id = ?)",
                [(asset_id, album_id, name, asset_id) for asset_id, album_id, name in memberships],
            )
        return int(self.db.execute("SELECT COUNT(DISTINCT album_id) AS n FROM asset_albums").fetchone()["n"])

    def albums_in_index(self) -> list[sqlite3.Row]:
        """Albums holding at least one indexed video, with how many each holds."""
        return self.db.execute(
            "SELECT album_name AS name, COUNT(DISTINCT asset_id) AS videos FROM asset_albums "
            "GROUP BY album_name ORDER BY videos DESC, album_name"
        ).fetchall()

    def people_in_index(self) -> list[sqlite3.Row]:
        """Named people who actually appear in a scene, with how many scenes each is in."""
        return self.db.execute(
            "SELECT person_name AS name, COUNT(DISTINCT scene_id) AS scenes FROM scene_faces "
            "WHERE person_name IS NOT NULL AND person_name <> '' "
            "GROUP BY person_name ORDER BY scenes DESC, person_name"
        ).fetchall()

    # ---- transcripts -----------------------------------------------------

    def replace_transcript(
        self, asset_id: str, segments: Sequence[TranscriptRecord], *, indexed_at: str, has_audio: bool
    ) -> None:
        scenes = self.scenes_for(asset_id)
        with self.transaction() as db:
            db.execute("DELETE FROM transcript_segments WHERE asset_id = ?", (asset_id,))
            for segment in segments:
                db.execute(
                    "INSERT INTO transcript_segments (asset_id, scene_id, start_seconds, end_seconds, text) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        asset_id,
                        _scene_at(scenes, segment.start_seconds),
                        segment.start_seconds,
                        segment.end_seconds,
                        segment.text,
                    ),
                )
            db.execute(
                "UPDATE assets SET audio_indexed_at = ?, has_audio = ?, "
                "status = 'indexed', error = NULL, failure_count = 0 WHERE id = ?",
                (indexed_at, int(has_audio), asset_id),
            )

    def transcript_for(self, asset_id: str) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT * FROM transcript_segments WHERE asset_id = ? ORDER BY start_seconds ASC, id ASC",
            (asset_id,),
        ).fetchall()

    # ---- people ----------------------------------------------------------

    def put_person_ref(self, person_id: str, name: str, vector: np.ndarray, updated_at: str) -> None:
        vec = np.ascontiguousarray(vector, dtype=np.float32)
        self.db.execute(
            "INSERT INTO people_refs (person_id, name, vector, dim, updated_at) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(person_id) DO UPDATE SET name = excluded.name, vector = excluded.vector, "
            "dim = excluded.dim, updated_at = excluded.updated_at",
            (person_id, name, vec.tobytes(), vec.shape[0], updated_at),
        )

    def delete_person_refs_except(self, keep: Collection[str]) -> int:
        """Forget people Immich no longer lists by name. Returns how many were dropped."""
        rows = self.db.execute("SELECT person_id FROM people_refs").fetchall()
        gone = [(row["person_id"],) for row in rows if row["person_id"] not in set(keep)]
        if gone:
            self.db.executemany("DELETE FROM people_refs WHERE person_id = ?", gone)
        return len(gone)

    def people_refs(self) -> tuple[list[tuple[str, str]], np.ndarray]:
        rows = self.db.execute(
            "SELECT person_id, name, vector, dim FROM people_refs ORDER BY name"
        ).fetchall()
        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)
        dim = rows[0]["dim"]
        keep = [r for r in rows if r["dim"] == dim]
        matrix = np.stack([np.frombuffer(r["vector"], dtype=np.float32) for r in keep])
        return [(r["person_id"], r["name"]) for r in keep], matrix


def _copy_live_vector_rows(
    src_path: Path, dst_path: Path, scenes: Sequence[sqlite3.Row], stride: int
) -> None:
    """Copy selected vector rows sequentially without `np.memmap`, avoiding Windows file locks."""
    max_batch_rows = 4096
    with src_path.open("rb") as src, dst_path.open("wb") as dst:
        idx = 0
        total = len(scenes)
        while idx < total:
            start_row = int(scenes[idx]["vector_row"])
            run = 1
            while (
                idx + run < total
                and run < max_batch_rows
                and int(scenes[idx + run]["vector_row"]) == start_row + run
            ):
                run += 1
            src.seek(start_row * stride)
            expected = run * stride
            chunk = src.read(expected)
            if len(chunk) != expected:
                raise StorageError(f"unexpected EOF reading {src_path} at row {start_row}")
            dst.write(chunk)
            idx += run
        dst.flush()
        os.fsync(dst.fileno())


def format_timestamp(seconds: float) -> str:
    total = int(max(seconds, 0.0))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def immich_asset_url(base: str, asset_id: str) -> str:
    return f"{base.rstrip('/')}/photos/{asset_id}"


def unique_names(names: Iterable[str | None]) -> list[str]:
    """Names in the order they were detected, once each, with the unnamed faces dropped."""
    seen: list[str] = []
    for name in names:
        if name and name not in seen:
            seen.append(name)
    return seen


def _retry_clause(max_failures: int) -> tuple[str, tuple[int, ...]]:
    return (" AND failure_count < ?", (max_failures,)) if max_failures > 0 else ("", ())


def _blob(vector: np.ndarray | None) -> bytes | None:
    return None if vector is None else np.ascontiguousarray(vector, dtype=np.float32).tobytes()


def _scene_at(scenes: Sequence[sqlite3.Row], seconds: float) -> int | None:
    for scene in scenes:
        if scene["start_seconds"] <= seconds < scene["end_seconds"]:
            return scene["id"]
    return scenes[-1]["id"] if scenes else None
