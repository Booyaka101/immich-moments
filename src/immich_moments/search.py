"""Blended search: cosine similarity over scene vectors plus BM25 over the transcript."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from .errors import ConfigError
from .ml import MLClient
from .store import Store, format_timestamp, immich_asset_url, unique_names

TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
CANDIDATES = 400
# Phrases for nothing anyone films, used to measure what this library pays a query that it
# has no answer for. Some scenes sit near everything (a talking head is a bit like a dog and a
# bit like a helicopter), so that floor is a property of the library and the model, not a
# constant: on ViT-L-16-SigLIP-384 it is about 0.035 of cosine where ViT-B-32 would read far
# higher. Keep these mundane and documentary, and keep the list long enough that one phrase
# that does turn up in someone's videos cannot move a 90th percentile.
REFERENCE_PHRASES = (
    "a tax return",
    "a pension statement",
    "a plumbing invoice",
    "a dentist appointment",
    "a filing cabinet",
    "a library card",
    "a parking meter",
    "a vending machine",
    "a fuse box",
    "a radiator valve",
    "a shipping container",
    "a pallet of cement",
    "a stack of bricks",
    "a traffic cone",
    "a chain link fence",
    "a shopping trolley",
    "a wind turbine",
    "a stapler",
    "a screwdriver set",
    "a roll of carpet",
)
REFERENCE_PERCENTILE = 90
REFERENCE_STATE_KEY = "visual_reference"
# Cosine margin over the library average that counts as a certain visual hit. CLIP is
# trained with a logit scale of 100, so 0.10 of cosine is ten logits, and that holds across
# the OpenCLIP variants Immich ships rather than being fitted to one of them.
VISUAL_DECISIVE_MARGIN = 0.10


@dataclass(frozen=True, slots=True)
class Filters:
    """Narrows the candidate scenes before either channel scores them."""

    asset_id: str | None = None
    people: tuple[str, ...] = ()
    albums: tuple[str, ...] = ()
    since: str | None = None
    until: str | None = None

    def __bool__(self) -> bool:
        return bool(self.asset_id or self.people or self.albums or self.since or self.until)

    def sql(self, asset_column: str, scene_column: str) -> tuple[str, list]:
        """Extra AND clauses for a query that can reach both columns, and their parameters."""
        clauses: list[str] = []
        params: list = []
        if self.asset_id:
            clauses.append(f"{asset_column} = ?")
            params.append(self.asset_id)
        # One clause each, so two names mean both people in the same scene rather than either.
        # Names arrive resolved to the index's own spelling, so the match is exact. Folding
        # case here would be SQLite's lower(), which leaves "Émile" exactly as it found it.
        for name in self.people:
            clauses.append(
                f"{scene_column} IN (SELECT scene_id FROM scene_faces WHERE person_name = ?)"  # noqa: S608
            )
            params.append(name.strip())
        # Membership is per video, so two albums mean a video that is in both of them.
        for album in self.albums:
            clauses.append(
                f"{asset_column} IN (SELECT asset_id FROM asset_albums WHERE album_name = ?)"  # noqa: S608
            )
            params.append(album.strip())
        # Immich stores the capture time, so compare the date part and leave the clock out of it.
        for bound, comparison in ((self.since, ">="), (self.until, "<=")):
            if bound:
                clauses.append(
                    f"{asset_column} IN (SELECT id FROM assets "  # noqa: S608
                    f"WHERE substr(file_created_at, 1, 10) {comparison} ?)"
                )
                params.append(bound)
        return "".join(f" AND {clause}" for clause in clauses), params


def _resolve(wanted: Iterable[str], known: dict[str, str], *, missing: str, have: str) -> list[str]:
    """Names as the index spells them, so a typo is an error instead of an empty result.

    SQLite's lower() is ASCII only, which is the other reason not to send a typed name straight
    into the filter.
    """
    cleaned = [name.strip() for name in wanted if name.strip()]
    absent = [name for name in cleaned if name.lower() not in known]
    if absent:
        listed = ", ".join(sorted(known.values())) or "none yet"
        raise ConfigError(f"{missing.format(', '.join(absent))}. {have}: {listed}")
    return [known[name.lower()] for name in cleaned]


def resolve_people(store: Store, wanted: Iterable[str]) -> list[str]:
    known = {row["name"].lower(): row["name"] for row in store.people_in_index()}
    return _resolve(wanted, known, missing="no indexed scenes name {}", have="Indexed people")


def resolve_albums(store: Store, wanted: Iterable[str]) -> list[str]:
    known = {row["name"].lower(): row["name"] for row in store.albums_in_index()}
    return _resolve(wanted, known, missing="no indexed video is in {}", have="Indexed albums")


def date_range(since: str | None, until: str | None) -> tuple[str | None, str | None]:
    """The two calendar-day bounds, checked here so a typo is an error instead of no matches."""
    bounds = []
    for value, label in ((since, "since"), (until, "until")):
        if value is None or not value.strip():
            bounds.append(None)
            continue
        try:
            bounds.append(date.fromisoformat(value.strip()).isoformat())
        except ValueError as exc:
            raise ConfigError(f"{label} wants a date like 2019-07-04, not {value!r}.") from exc
    first, last = bounds
    if first and last and first > last:
        raise ConfigError(f"the range is backwards: since {first} is after until {last}.")
    return first, last


@dataclass(slots=True)
class TextMatch:
    """The best-scoring transcript segment in one scene, and where it was said."""

    score: float
    start_seconds: float
    text: str


@dataclass(slots=True)
class Hit:
    scene_id: int
    asset_id: str
    original_file_name: str
    scene_index: int
    file_created_at: str | None
    start_seconds: float
    end_seconds: float
    label: str | None
    label_score: float | None
    thumb_path: str | None
    visual_score: float
    text_score: float
    score: float
    people: list[str] = field(default_factory=list)
    transcript: str = ""
    spoken_at_seconds: float | None = None
    more_in_video: int = 0

    @property
    def moment_seconds(self) -> float:
        """Where to send someone: the words if the words matched, otherwise the cut."""
        return self.start_seconds if self.spoken_at_seconds is None else self.spoken_at_seconds

    @property
    def timestamp(self) -> str:
        return format_timestamp(self.moment_seconds)

    def immich_url(self, base: str) -> str:
        return immich_asset_url(base, self.asset_id)

    def as_dict(self, immich_url: str) -> dict:
        """One JSON shape for the web API and `search --json`, so they cannot drift apart."""
        return {
            "scene_id": self.scene_id,
            "asset_id": self.asset_id,
            "file_name": self.original_file_name,
            "file_created_at": self.file_created_at,
            "scene_index": self.scene_index,
            "start_seconds": round(self.start_seconds, 2),
            "end_seconds": round(self.end_seconds, 2),
            "moment_seconds": round(self.moment_seconds, 2),
            "timestamp": self.timestamp,
            "duration": format_timestamp(self.end_seconds - self.start_seconds),
            "label": self.label,
            "people": self.people,
            "transcript": self.transcript,
            "score": round(self.score, 4),
            "visual_score": round(self.visual_score, 4),
            "text_score": round(self.text_score, 4),
            "thumb": f"/thumbs/{self.thumb_path}" if self.thumb_path else None,
            "immich_url": self.immich_url(immich_url),
            "more_in_video": self.more_in_video,
        }


class SearchHits(list[Hit]):
    """A page of hits carrying pagination metadata without breaking `list[Hit]` callers."""

    def __init__(
        self,
        hits: Iterable[Hit] = (),
        *,
        total: int | None = None,
        offset: int = 0,
        limit: int = 20,
        group_by: str = "scenes",
        sort: str = "newest",
        unpaginated_has_speech: bool | None = None,
        unpaginated_max_visual: float | None = None,
    ) -> None:
        super().__init__(hits)
        self.total = len(self) if total is None else total
        self.offset = offset
        self.limit = limit
        self.group_by = group_by
        self.sort = sort
        self.unpaginated_has_speech = unpaginated_has_speech
        self.unpaginated_max_visual = unpaginated_max_visual

    @property
    def has_more(self) -> bool:
        return self.offset + len(self) < self.total


def validate_search_options(
    group_by: str = "scenes", sort: str = "newest", offset: int = 0
) -> tuple[str, str, int]:
    if group_by not in ("scenes", "video"):
        raise ConfigError(f"group_by must be 'scenes' or 'video', not {group_by!r}")
    if sort not in ("newest", "oldest"):
        raise ConfigError(f"sort must be 'newest' or 'oldest', not {sort!r}")
    if offset < 0:
        raise ConfigError(f"offset must be >= 0, got {offset}")
    return group_by, sort, offset


def fts_query(text: str) -> str:
    """FTS5 has its own query syntax; quote every token so user punctuation cannot break it."""
    tokens = TOKEN.findall(text.lower())
    return " OR ".join(f'"{token}"' for token in tokens)


def search(
    store: Store,
    ml: MLClient,
    query: str,
    *,
    limit: int = 20,
    offset: int = 0,
    visual_weight: float = 0.65,
    filters: Filters = Filters(),
    group_by: str = "scenes",
    sort: str = "newest",
) -> SearchHits:
    validate_search_options(group_by, sort, offset)
    query = query.strip()
    if not query:
        if filters:
            return browse(store, filters, limit=limit, offset=offset, group_by=group_by, sort=sort)
        return SearchHits([], total=0, offset=offset, limit=limit, group_by=group_by, sort=sort)

    visual, library_mean = _visual_scores(store, ml, query, filters) if visual_weight > 0 else ({}, 0.0)
    textual = _text_scores(store, query, filters) if visual_weight < 1 else {}
    if not visual and not textual:
        return SearchHits([], total=0, offset=offset, limit=limit, group_by=group_by, sort=sort)

    visual_norm = _normalise_visual(visual, library_mean)
    text_norm = _normalise_text({key: match.score for key, match in textual.items()})
    blended = {
        scene_id: visual_weight * visual_norm.get(scene_id, 0.0)
        + (1 - visual_weight) * text_norm.get(scene_id, 0.0)
        for scene_id in set(visual_norm) | set(text_norm)
    }
    # Both channels saturate, so ties are normal; the stronger raw cosine breaks them rather
    # than whichever scene happens to have been indexed first.
    ranked = sorted(blended.items(), key=lambda item: (-item[1], -visual.get(item[0], 0.0), item[0]))
    unpaginated_has_speech = any(sid in textual for sid, _ in ranked)
    unpaginated_max_visual = max((visual.get(sid, 0.0) for sid, _ in ranked), default=0.0)

    more_map: dict[int, int] = {}
    if group_by == "video":
        ranked, more_map = _collapse_by_video(store, ranked)
    total = len(ranked)
    page = ranked[offset : offset + limit]
    hits = _hydrate(store, page, visual, textual, more_in_video=more_map)
    return SearchHits(
        hits,
        total=total,
        offset=offset,
        limit=limit,
        group_by=group_by,
        sort=sort,
        unpaginated_has_speech=unpaginated_has_speech,
        unpaginated_max_visual=unpaginated_max_visual,
    )


def browse(
    store: Store,
    filters: Filters,
    *,
    limit: int = 20,
    offset: int = 0,
    group_by: str = "scenes",
    sort: str = "newest",
) -> SearchHits:
    """Every scene the filters allow, newest or oldest video first. No query, so nothing is scored."""
    validate_search_options(group_by, sort, offset)
    order_dir = "DESC" if sort == "newest" else "ASC"
    where, params = filters.sql("s.asset_id", "s.id")
    if group_by == "video":
        total = int(
            store.db.execute(
                f"SELECT COUNT(DISTINCT s.asset_id) FROM scenes s JOIN assets a ON a.id = s.asset_id "  # noqa: S608
                f"WHERE 1=1{where}",
                params,
            ).fetchone()[0]
        )
        rows = store.db.execute(
            f"""
            SELECT s.id, COUNT(*) - 1 AS more_in_video, MIN(s.idx) AS min_idx
            FROM scenes s JOIN assets a ON a.id = s.asset_id
            WHERE 1=1{where}
            GROUP BY s.asset_id
            ORDER BY a.file_created_at {order_dir}, s.asset_id
            LIMIT ? OFFSET ?
            """,  # noqa: S608
            (*params, limit, offset),
        ).fetchall()
    else:
        total = int(
            store.db.execute(
                f"SELECT COUNT(*) FROM scenes s JOIN assets a ON a.id = s.asset_id WHERE 1=1{where}",  # noqa: S608
                params,
            ).fetchone()[0]
        )
        rows = store.db.execute(
            f"""
            SELECT s.id, 0 AS more_in_video
            FROM scenes s JOIN assets a ON a.id = s.asset_id
            WHERE 1=1{where}
            ORDER BY a.file_created_at {order_dir}, s.asset_id, s.idx
            LIMIT ? OFFSET ?
            """,  # noqa: S608
            (*params, limit, offset),
        ).fetchall()
    more_map = {int(row["id"]): int(row["more_in_video"]) for row in rows}
    hits = _hydrate(store, [(int(row["id"]), 0.0) for row in rows], {}, {}, more_in_video=more_map)
    return SearchHits(hits, total=total, offset=offset, limit=limit, group_by=group_by, sort=sort)


def _collapse_by_video(
    store: Store, ranked: list[tuple[int, float]]
) -> tuple[list[tuple[int, float]], dict[int, int]]:
    """Keep the highest-ranked scene per video and count the other matching scenes in that video."""
    if not ranked:
        return [], {}
    scene_ids = [scene_id for scene_id, _ in ranked]
    placeholders = ",".join("?" * len(scene_ids))
    asset_for = {
        int(row["id"]): row["asset_id"]
        for row in store.db.execute(
            f"SELECT id, asset_id FROM scenes WHERE id IN ({placeholders})",  # noqa: S608
            tuple(scene_ids),
        ).fetchall()
    }
    best: dict[str, tuple[int, float]] = {}
    counts: dict[str, int] = {}
    for scene_id, score in ranked:
        asset_id = asset_for.get(scene_id)
        if asset_id is None:
            continue
        counts[asset_id] = counts.get(asset_id, 0) + 1
        if asset_id not in best:
            best[asset_id] = (scene_id, score)
    collapsed = list(best.values())
    more_map = {scene_id: counts[asset_id] - 1 for asset_id, (scene_id, _) in best.items()}
    return collapsed, more_map


_NOTHING = (np.empty(0, dtype=np.int64), np.empty((0, 0), dtype=np.float32))


def _gather(matrix: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """The vectors at `rows`. A view when they are the leading block, a copy otherwise.

    Unfiltered, `rows` is every row in order, and taking that as a view is what keeps a search
    from doubling the matrix in memory.
    """
    if rows[-1] == rows.size - 1 and np.array_equal(rows, np.arange(rows.size)):
        return matrix[: rows.size]
    return matrix[rows]


@contextmanager
def _candidates(store: Store, filters: Filters) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Scene ids the filters allow, and the vectors that go with them, in id order.

    The vectors are backed by a memory map that closes when the block ends, so nothing here may
    be held past it.
    """
    if store.get_state("vector_dim") is None:
        yield _NOTHING
        return
    with store.vectors().mapped() as vectors:
        if vectors.size == 0:
            yield _NOTHING
            return

        where, params = filters.sql("asset_id", "id")
        found = store.db.execute(
            f"SELECT id, vector_row FROM scenes WHERE vector_row IS NOT NULL{where} ORDER BY id",  # noqa: S608
            params,
        ).fetchall()
        usable = [(r["id"], r["vector_row"]) for r in found if r["vector_row"] < vectors.shape[0]]
        if not usable:
            yield _NOTHING
            return
        scene_ids = np.array([scene_id for scene_id, _ in usable], dtype=np.int64)
        rows = np.array([row for _, row in usable])
        yield scene_ids, _gather(vectors, rows)


def similar(
    store: Store,
    scene_id: int,
    *,
    limit: int = 20,
    offset: int = 0,
    filters: Filters = Filters(),
    group_by: str = "scenes",
) -> tuple[Hit, SearchHits]:
    """The scene itself and the scenes whose CLIP vector is nearest to it.

    The score here is a plain cosine between two scene vectors, not the blended score a query
    produces: there is no query to calibrate it against.
    """
    validate_search_options(group_by, "newest", offset)
    row = store.db.execute("SELECT vector_row FROM scenes WHERE id = ?", (scene_id,)).fetchone()
    if row is None or row["vector_row"] is None:
        raise ConfigError(f"scene {scene_id} is not in the index, or was indexed without a vector.")
    vector_file = store.vectors()
    if row["vector_row"] >= vector_file.rows:
        raise ConfigError(f"scene {scene_id} points past the end of the vector file.")
    reference = _hydrate(store, [(scene_id, 1.0)], {scene_id: 1.0}, {})[0]

    with _candidates(store, filters) as (scene_ids, matrix):
        if scene_ids.size == 0:
            return reference, SearchHits([], total=0, offset=offset, limit=limit, group_by=group_by)
        # Copied out of the map, because the scores are needed after the block closes.
        scores = np.asarray(matrix @ vector_file.read_one(row["vector_row"]))
    ranked = [
        (int(scene_ids[i]), float(scores[i]))
        for i in np.argsort(-scores, kind="stable")
        if int(scene_ids[i]) != scene_id
    ]
    more_map: dict[int, int] = {}
    if group_by == "video":
        ranked, more_map = _collapse_by_video(store, ranked)
    total = len(ranked)
    page = ranked[offset : offset + limit]
    hits = _hydrate(store, page, dict(page), {}, more_in_video=more_map)
    return reference, SearchHits(hits, total=total, offset=offset, limit=limit, group_by=group_by)


def _visual_scores(
    store: Store, ml: MLClient, query: str, filters: Filters
) -> tuple[dict[int, float], float]:
    """The best `CANDIDATES` scenes for this query, and the mean cosine over all of them.

    The mean has to come from every scene the filters allow. Taking it from the survivors of
    the cut instead makes it climb with the library size, which quietly drains the visual
    channel: on a library of 10,000 scenes the top 400 average far above the whole, so a scene
    CLIP is certain about normalises as if it were ordinary.
    """
    with _candidates(store, filters) as (scene_ids, matrix):
        if scene_ids.size == 0:
            return {}, 0.0
        scores = matrix @ ml.embed_text(query)
        top = np.argsort(-scores)[:CANDIDATES]
        return {int(scene_ids[i]): float(scores[i]) for i in top}, float(scores.mean())


def visual_reference(store: Store, ml: MLClient) -> float | None:
    """The cosine a phrase this library has no answer for still scores, or None if unknown.

    A query beating this is one the library has something for; a query that does not is being
    answered with its nearest scenes and nothing more. It is only ever a hint, because the two
    overlap: measured over 28 queries on a 211 scene library it flags 10 of 12 answerable ones
    as answerable and 13 of 16 unanswerable ones as unanswerable. That is worth saying out loud
    and nowhere near worth hiding results over.

    Cached against the model and the scene count, so it is paid once per library rather than
    once per search, and recomputed when either of those moves.
    """
    scenes = store.db.execute("SELECT COUNT(*) FROM scenes WHERE vector_row IS NOT NULL").fetchone()[0]
    stamp = f"{store.get_state('clip_model') or ''}:{scenes}"
    cached = store.get_state(REFERENCE_STATE_KEY)
    if cached:
        try:
            saved = json.loads(cached)
            if saved["stamp"] == stamp:
                return float(saved["cosine"])
        except (ValueError, KeyError, TypeError):
            pass

    with _candidates(store, Filters()) as (scene_ids, matrix):
        if scene_ids.size == 0:
            return None
        # One row per phrase of its best scene, so a hub scene raises the floor for everyone.
        bests = [float((matrix @ ml.embed_text(phrase)).max()) for phrase in REFERENCE_PHRASES]

    cosine = float(np.percentile(bests, REFERENCE_PERCENTILE))
    # `serve` is the first thing to write during a search, and an index run holds the write
    # lock. Losing the cache costs twenty embeds next time; failing the search costs more.
    with suppress(sqlite3.OperationalError):
        store.set_state(REFERENCE_STATE_KEY, json.dumps({"stamp": stamp, "cosine": cosine}))
    return cosine


def nothing_close(
    store: Store,
    ml: MLClient,
    hits: Sequence[Hit],
    filters: Filters,
    visual_weight: float,
) -> bool:
    """Whether these hits are only the library's nearest scenes rather than an answer.

    The claim is about the picture, so a scene the words found is an answer whatever its
    frames scored, and the strongest scene is the one to compare rather than whichever one
    the blend happened to put first. Filters suppress it: the floor is measured over the
    whole library, and against the handful of scenes one person is in, every query scores
    lower than that, answered or not.
    """
    if not hits or visual_weight <= 0 or filters:
        return False
    has_speech = getattr(hits, "unpaginated_has_speech", None)
    if has_speech is None:
        has_speech = any(hit.spoken_at_seconds is not None for hit in hits)
    if has_speech:
        return False
    best_visual = getattr(hits, "unpaginated_max_visual", None)
    if best_visual is None:
        best_visual = max(hit.visual_score for hit in hits)
    floor = visual_reference(store, ml)
    return floor is not None and best_visual <= floor


def _text_scores(store: Store, query: str, filters: Filters) -> dict[int, TextMatch]:
    match = fts_query(query)
    if not match:
        return {}
    where, filter_params = filters.sql("s.asset_id", "s.scene_id")
    sql = f"""
        SELECT s.scene_id AS scene_id, s.start_seconds AS start_seconds, s.text AS text,
               -bm25(transcript_fts) AS score
        FROM transcript_fts
        JOIN transcript_segments s ON s.id = transcript_fts.rowid
        WHERE transcript_fts MATCH ? AND s.scene_id IS NOT NULL{where}
        ORDER BY score DESC LIMIT ?
    """  # noqa: S608
    try:
        rows = store.db.execute(sql, (match, *filter_params, CANDIDATES)).fetchall()
    except sqlite3.OperationalError:
        return {}

    best: dict[int, TextMatch] = {}
    for row in rows:
        scene_id = int(row["scene_id"])
        current = best.get(scene_id)
        if current is None or row["score"] > current.score:
            best[scene_id] = TextMatch(float(row["score"]), float(row["start_seconds"]), row["text"])
    return best


def _normalise_visual(scores: dict[int, float], library_mean: float) -> dict[int, float]:
    """Cosines onto [0, 1] by their margin over the library average for this query.

    The margin has to stay in cosine units. Dividing by the spread instead, which is what
    standard scores do, divides out the signal: a query with a real match in the library has a
    wide spread and one with none has a narrow one, so both ended up with a top scene near 1.0
    and an exact transcript match lost to a scene CLIP had no opinion about. Subtracting the
    mean is still worth doing, because it cancels the per-query offset that makes raw CLIP
    cosines incomparable between queries.
    """
    if not scores:
        return {}
    return {
        key: float(np.clip((value - library_mean) / VISUAL_DECISIVE_MARGIN, 0.0, 1.0))
        for key, value in scores.items()
    }


def _normalise_text(scores: dict[int, float]) -> dict[int, float]:
    """BM25 onto [0, 1] against the best match, which is the only comparable thing about it.

    Only scenes whose transcript matched are in here at all, so the weakest of them still
    matched and must not normalise to zero the way min-max would leave it.
    """
    if not scores:
        return {}
    best = max(scores.values())
    if best <= 0:
        return dict.fromkeys(scores, 1.0)
    return {key: max(value, 0.0) / best for key, value in scores.items()}


def _hydrate(
    store: Store,
    ranked: list[tuple[int, float]],
    visual: dict[int, float],
    textual: dict[int, TextMatch],
    *,
    more_in_video: dict[int, int] | None = None,
) -> list[Hit]:
    if not ranked:
        return []
    scene_ids = [scene_id for scene_id, _ in ranked]
    placeholders = ",".join("?" * len(scene_ids))
    rows = {
        row["id"]: row
        for row in store.db.execute(
            f"""
            SELECT s.*, a.original_file_name, a.file_created_at
            FROM scenes s JOIN assets a ON a.id = s.asset_id
            WHERE s.id IN ({placeholders})
            """,  # noqa: S608
            tuple(scene_ids),
        ).fetchall()
    }
    faces = store.faces_for_scenes(scene_ids)
    snippets = _snippets(store, scene_ids, textual)
    extras = more_in_video or {}

    hits: list[Hit] = []
    for scene_id, score in ranked:
        row = rows.get(scene_id)
        if row is None:
            continue
        hits.append(
            Hit(
                scene_id=scene_id,
                asset_id=row["asset_id"],
                original_file_name=row["original_file_name"],
                scene_index=row["idx"],
                file_created_at=row["file_created_at"],
                start_seconds=row["start_seconds"],
                end_seconds=row["end_seconds"],
                label=row["label"],
                label_score=row["label_score"],
                thumb_path=row["thumb_path"],
                visual_score=visual.get(scene_id, 0.0),
                text_score=textual[scene_id].score if scene_id in textual else 0.0,
                score=score,
                people=unique_names([face["person_name"] for face in faces.get(scene_id, [])]),
                transcript=snippets.get(scene_id, ""),
                spoken_at_seconds=textual[scene_id].start_seconds if scene_id in textual else None,
                more_in_video=extras.get(scene_id, 0),
            )
        )
    return hits


def _snippets(store: Store, scene_ids: list[int], textual: dict[int, TextMatch]) -> dict[int, str]:
    """The scene's speech, starting at the segment that matched so the quote leads with it."""
    placeholders = ",".join("?" * len(scene_ids))
    rows = store.db.execute(
        f"SELECT scene_id, start_seconds, text FROM transcript_segments "  # noqa: S608
        f"WHERE scene_id IN ({placeholders}) ORDER BY start_seconds",
        tuple(scene_ids),
    ).fetchall()
    joined: dict[int, list[str]] = {}
    for row in rows:
        match = textual.get(row["scene_id"])
        if match is not None and row["start_seconds"] < match.start_seconds:
            continue
        joined.setdefault(row["scene_id"], []).append(row["text"])
    return {scene_id: " ".join(parts).strip() for scene_id, parts in joined.items()}
