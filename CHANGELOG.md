# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/spec/v2.0.0.html).

## 1.8.0 - 2027-01-02

### Added

- `?embed=1` mode (`data-embed="1"` hides header, metric bar, and footer chrome for iframe embedding).
- Same-origin `postMessage` theme sync (`{ type: "booyaka:theme", theme }`), ignoring cross-origin messages.
- `Ctrl+Enter` / `Cmd+Enter` shortcut to run search when active.
- Hairline metric ledger showing scenes, videos, transcript lines, people, visual/audio completion, index status, and latest clip date.

### Changed

- Refreshed the web UI and `icon.svg` with the Booyaka v3 design system (Pure Paper light, Crisp Obsidian dark, Signal Terracotta accent, zero CDN dependencies, neutral media canvases).
- Replaced the header with a 46px sticky top instrument bar containing the channel mode tabs (`Speech`, `Balanced`, `Vision`), health indicator pill (with `data-severity` styling), theme toggle, and shortcuts button.
- Switched theme persistence to `localStorage["booyaka:theme"]` storing explicit `"light"` or `"dark"`, honoring `prefers-color-scheme: dark` when unset.
- Extracted `createPlayBadge()` in `app.js` for the inline SVG play badge shared by recent video and result cards.

### Fixed

- `syncSortControl()` now keeps `.active` in sync with `aria-pressed` when switching between `Newest` and `Oldest` while browsing.
- `message` listener uses `location.origin` consistently with the rest of `app.js`.
- Removed unused `cta-btn-inline` class from the search submit button.
- Updated `tests/web/v1_5.test.mjs` with `createElementNS` and aligned assertions with the Booyaka v3 UI and theme contract.

## 1.7.0 - 2027-01-01

### Added

- Offline `immich-moments status [--json]` CLI command (referenced by the Web UI health popover).
  Opens the index read-only with no Immich or ML credentials required, reports database path,
  `clip_model` (`vector_dim`), `face_model`, indexed asset/scene/segment/people counts,
  visual/audio done and pending counts, `retryable_failed` vs `exhausted_failed`, `unavailable`,
  reclaimable dead rows in `vectors.f32`, and up to 10 problem assets.
- `face_model` tracking in `run_state` via `Store.check_model(..., face_model=...)`. Changing the
  server's face model without `--reindex` logs a warning during `index` and surfaces a `Face index`
  warning in `doctor`, while preserving the stored `face_model` until rebuilt.
- `retryable_failed` and `exhausted_failed` counts in `store.counts()`, `/api/overview` `health`,
  and `/api/stats`, sharing the `max_failures` predicate with `assets_needing()`.

### Changed

- `Store.compact_vectors(dry_run=True)` now skips `BEGIN IMMEDIATE` so dry-run compaction works on
  read-only SQLite connections.
- `PROGRESS.md` and the CPU Whisper comment in `docker-compose.example.yml` now match current
  commands and measured timings.

### Fixed

- `ImmichClient.iter_videos()` now detects legacy `/api/search/metadata` responses that silently
  ignore `filter` and return offset `nextPage` without `nextCursor` (including single-page
  responses with `nextPage: null`), discards the unfiltered page 1, retries page 1 with the flat
  payload, treats empty-string `nextPage` as end-of-list, and filters `item["type"] == "VIDEO"`
  client-side when `type` is present. This prevents truncated discovery and accidental pruning on
  older Immich servers.
- `rematch_faces()` now short-circuits when no stored faces or no named people exist, clearing
  assigned `(person_id, person_name)` rows directly instead of crashing with `ValueError` inside
  `np.stack` on mixed-dimension embeddings.
- `store.counts()` now includes retryable failed assets in `pending_visual` and `pending_audio`
  so `/api/overview` and `status` agree with `assets_needing()`.

## 1.6.0 - 2026-12-26

### Added

- Immich v4 API compatibility and live verification against Immich `v4.0.1` (`ViT-B-16-SigLIP2__webli`
  with ML revision `v2`, `doctor`, `index`, `search --album`, `write-back` dry-run/real/idempotent,
  structured `description.like` search, trashed-video exclusion, `--prune --dry-run`, scoped
  `systemConfig.read` fallback, `403` permission errors, and range-seek playback proxy).
- `ImmichClient.server_features()` (`GET /api/server/features`) and `immich-moments doctor` warnings
  when falling back to deprecated `/api/system-config` or flat `/api/search/metadata`, or when
  `smartSearch` / `facialRecognition` are disabled on the server.

### Changed

- `ImmichClient.iter_videos()` now sends structured `filter` + keyset `cursor`/`nextCursor`
  requests first, falling back to legacy flat `page`/`nextPage` only on a page-1 HTTP 400.
- `ImmichClient.system_config()` now reads `GET /api/admin/config` first, falling back to
  deprecated `GET /api/system-config` on `403`/`404` (preserving the original `403` if
  `/system-config` is gone and explaining `adminConfig.read` / `systemConfig.read` if both forbid).
  `model_names()` and `face_thresholds()` accept an optional fetched config dict to avoid duplicate
  calls.
- `ImmichClient.update_asset()` now sends `PATCH /api/assets/{id}` (canonical in v4), falling back
  to deprecated `PUT` only on `405` or a `404` whose message contains `"Cannot PATCH"`.
- README documents Immich API key permissions, v4 ML defaults, `POST /api/search/metadata`, and
  structured `curl` filter syntax.

### Fixed

- Structured `POST /api/search/metadata` requests now include explicit `trashedAt: { eq: null }`
  and `visibility: { ne: "locked" }` filters; Immich `v4.0.1`'s `searchAssetBuilder` does not apply
  those guards implicitly, so omitting them could return trashed or locked videos during discovery,
  pruning, and album sync.
- HTTP `403` responses now report missing API key permissions instead of claiming the key was
  revoked (`401`).

## 1.5.0 - 2026-12-16

### Added

- Video Theater and Moment Inspector modal (`<dialog id="theater">`) with native WebVTT
  `<track>` subtitles, `-5s` / `+5s` / `Restart moment` / `Copy timestamp link` / `Download .vtt` /
  `Open in Immich` actions, interactive scene timeline strip, and synced clickable transcript
  panel with safe `<mark>` highlighting and `Copy transcript`.
- Library-aware discovery landing (`GET /api/overview`) showing top labels, people, albums,
  recent videos, and an index health popover (`pending_visual`, `pending_audio`, `failed`,
  `unavailable`).
- Shared WebVTT/SRT subtitle formatter (`subtitles.py`), `GET /api/assets/{asset_id}`,
  `GET /api/assets/{asset_id}/subtitles.vtt`, and `immich-moments export <asset_id> [--format vtt|srt] [--output PATH]`.
- Grouped and paginated search/browse (`group_by=scenes|video`, `offset`, `sort=newest|oldest`,
  `total`, `has_more`, `more_in_video`), UI blend/date presets (`Speech`/`Balanced`/`Vision`,
  `30d`/`1y`/`All`), `One per video` toggle, `Load more`, keyboard shortcuts (`/`/`Esc`/`J`/`K`/`Enter`/`?`),
  and CLI `--per-video`, `--offset`, and `--sort` flags.
- Atomic vector file compaction (`Store.compact_vectors()` and `immich-moments compact [--dry-run]`)
  using chunked binary copies (`os.fsync` + `os.replace`) without `np.memmap`.
- Failed-asset retry cap (`Config.max_failures`, default `3`; `SCHEMA_VERSION = 4` adding
  `failure_count` to `assets`), reset on index success or changed `updated_at`, plus
  `immich-moments index --retry-failed`.

## 1.4.0 - 2026-12-13

### Added

- Linux VAAPI hardware-accelerated scene decode (`scene_hwaccel` set to `none`, `auto`, or
  `vaapi`, `vaapi_device`, and `scene_detect_width` capped without upscaling) using an `ffmpeg`
  `scale_vaapi` and `hwdownload` NV12 pipe with rotation support, truncated-stream detection,
  automatic CPU OpenCV fallback, and `doctor` readiness reporting.
- Parallel visual indexing (`index --workers`, `IMMICH_MOMENTS_INDEX_WORKERS`), deterministic
  CRC32 sharding (`index --shard INDEX/TOTAL`, `IMMICH_MOMENTS_SHARD`), and `--skip-discover`
  with upfront validation against `--prune` and `--reindex`, serialized SQLite/vector writes,
  thread-safe Immich request throttling, and SQLite `timeout=30.0` with `PRAGMA busy_timeout=30000`.

### Fixed

- Pin `av<19` in package dependencies because `faster-whisper` 1.2.1 passes
  `metadata_errors="ignore"`, which was removed in PyAV 19.

## 1.3.2 - 2026-11-24

### Added

- `index --prune --dry-run` previews removals without changing the index or contacting ML.
- The README explains what happens to transcripts and search results after a video is removed from Immich.

### Fixed

- Invalid asset pages now stop catalogue discovery rather than being mistaken for an empty page during pruning.
- Catalogue walks follow continuation tokens on empty pages and reject invalid or repeated continuations.
- Invalid search weights get consistent configuration errors across Typer versions.
- Malformed ML embeddings and face detections now report ML errors instead of tracebacks or invalid scores.

## 1.3.1 - 2026-10-26

### Added

- `index --fail-on-error` finishes processing and exits 1 when videos fail or are unavailable,
  for scheduled jobs that need a strict result. Default best-effort behaviour is unchanged.

### Fixed

- API and ML clients reject redirects rather than forwarding API keys or private inputs.
- Failed ML health checks now raise an actionable error instead of being silently ignored.
- Discovery checkpoints at the start of its walk so updates during enumeration remain eligible.
- Vector appends, orphan recovery and reset deletion hold the database write lock.
- Replacing scenes or resetting the index clears cached visual search calibration.
- Rediscovered unavailable assets become eligible for retry without erasing other failure diagnostics.
- Exact face matches with zero distance are no longer replaced by weaker matches.
- Numeric configuration and CLI overrides reject nonfinite and out-of-range values before processing.
- Clearing a search or navigating back to an empty search now cancels the pending request
  and loading timer. Late responses, errors and queued view transitions can no longer
  overwrite the empty screen or a newer search.

## 1.3.0 - 2026-10-24

### Added

- Inline playback starts three seconds before the matching scene or spoken line. Seek requests
  use Immich's existing playback endpoint through a streaming proxy; credentials stay server-side.
  The UI remains single-user and unauthenticated, so keep it local or behind authentication.
- Search JSON includes `moment_seconds`, the precise scene or speech timestamp shown to the user.
- `python -m immich_moments.benchmark` measures video and timestamp retrieval and absent-query
  warnings against private JSONL labels, using only a loopback Moments server. The accuracy guide
  explains how to compare denser sampling without rebuilding the normal index.

## 1.2.2 - 2026-09-17

### Added

- `doctor` now checks ffmpeg, the one prerequisite pip does not install. Every other check
  passed without it and the first `index` run was what told you. It also flags an ffmpeg
  built without zscale, which grabs HDR frames at the wrong colours rather than failing.

### Fixed

- `--person` and `--album` matched nothing for any name holding a letter outside ASCII.
  The filter folded case in SQL, and SQLite's `lower()` leaves `É` alone, so a name the
  resolver had already accepted came back with zero scenes and no error. Names arrive
  resolved to the index's own spelling, so the filter now matches them exactly.
- "Nothing in your library looks much like that" could appear above an exact spoken match.
  It read the top hit's cosine, which is 0 for a scene the transcript found and the visual
  channel never scored. It now takes the strongest scene in the results, and says nothing at
  all when the words matched or when a filter is on, because the floor it compares against is
  measured over the whole library.
- `index --phase audio` on a part-indexed library transcribed what it could and said nothing
  about the rest. The "speech skipped" row only appeared when every video was skipped.
- A video trashed in Immich between the write-back plan and the write abandoned every
  description behind it. The plan phase had always tolerated one going away; now the write
  phase does too.
- Falling back from the GPU to the CPU discarded an explicitly set `whisper_compute_type`.
  Only the `default` sentinel means "whatever suits the device".

## 1.2.1 - 2026-09-17

### Fixed

- Setting `whisper_device=cpu` was slower than letting the same CPU be picked automatically.
  The compute type was left to ctranslate2, which read float16 off the checkpoint and settled
  for float32, printing a warning on the way. It now follows the device it lands on, the way
  the automatic path and the GPU fallback already did. Over 28 minutes of audio on `small`
  that is 40 seconds instead of 74.
- `index --phase audio` before any visual pass did nothing and reported a zero. The visual
  pass is what writes the audio speech reads, and the run now says so.
- The example compose file published the web UI on every interface. It has no auth, which the
  README says, so it now binds to `127.0.0.1`.
- Seven settings existed and were documented nowhere: `whisper_compute_type`,
  `whisper_beam_size`, `host`, `request_timeout`, `download_timeout`, `max_retries` and
  `min_request_interval`. `host` is the one the README told you to use without naming.
- The README said Whisper on the CPU runs at "roughly a fifth of real time", which reads as
  either five times faster or five times slower than the video and was neither. It now gives
  the measured figure.
- A release cuts its own GitHub release notes from the CHANGELOG. 1.1.1 reached PyPI and
  GHCR while the Releases page still said 1.1.0.

## 1.2.0 - 2026-09-17

### Added

- Search says when your library has no answer. Ranking always has a top, so asking for a dog in
  a library with no dog in it returned a confident looking page of dark interiors and nothing
  said otherwise. It now measures what your library pays a query it has no answer for, using
  twenty mundane phrases nobody films, and prints "nothing in your library looks much like
  that" above the results when the query does not beat that. The number is a property of your
  library and your CLIP model rather than a constant, measured once and kept until either
  changes. The web API carries it as `nothing_close`.

  It is a hint and not a verdict, and nothing is ever hidden on the strength of it. Over 28
  queries on a 211 scene library it was right about 10 of the 12 that had an answer and 13 of
  the 16 that did not, and every threshold that catches the queries with no answer takes real
  ones with it.

### Fixed

- The README said a query with nothing to look at "scores low". It does not, and measuring that
  is what led to the note above: on a real library an absent "a car driving" outscored a present
  "a restaurant". The scoring section now says what the visual score actually is.
- The README claimed Immich's smart search returns "15 unrelated videos" for a query
  immich-moments answers exactly. It returns all 16 with the right one eighth, which is the
  comparison that was actually measured.
- The configuration table rendered as two tables, because the `immich_public_url` row added in
  1.1.1 went in after a blank line.

## 1.1.1 - 2026-09-16

### Fixed

- "Open in Immich" opens. Beside Immich in compose, which is how the README says to run it,
  `IMMICH_URL` is a service name like `http://immich-server:2283`. That is the right address
  for the API and an address no browser can follow, so every link on every card was dead. Set
  `IMMICH_PUBLIC_URL` to the address you use and links go there; leave it out and nothing
  changes. `doctor` says so when the link would only resolve inside the container network.

## 1.1.0 - 2026-09-16

### Changed

- `label_min_similarity` is now `label_min_zscore`, and `relabel --min-similarity` is
  `--min-zscore`. The old names are refused with a message rather than quietly ignored. Nothing
  else about your index changes and no reindex is needed.

### Fixed

- Scene labels survive a change of CLIP model. The floor a label had to clear was a raw cosine
  tuned for `ViT-B-32__openai`, so pointing Immich at a SigLIP model left every scene with no
  label at all and said nothing about it. The floor is now measured in standard deviations
  above the rest of the vocabulary, which is comparable across models: over the same 211 scenes
  the winning label scores a median 0.256 under ViT-B-32 and 0.066 under
  `ViT-L-16-SigLIP-384__webli`, and 3.26 under both once standardised. The default 2.3
  reproduces what 0.22 did under ViT-B-32 on that library, 210 scenes labelled against 209.
- A vocabulary too short to ever clear the floor is refused when it is read, instead of
  labelling nothing. The best of n labels can only stand sqrt(n-1) deviations above the rest.
- The vision slider travels in the URL, so a link to a result set reproduces the blend it was
  found with. It was the one control on the page that a shared link lost.

## 1.0.5 - 2026-09-16

### Fixed

- Whisper uses the GPU in the `-cuda` image, and anywhere `immich-moments[cuda]` is installed
  on Linux. The nvidia wheels keep their libraries inside site-packages, which the dynamic
  loader does not search, so ctranslate2 reported `libcublas.so.12` missing and every run fell
  back to the CPU with a warning. Windows has been handled since the first release; the same
  now happens elsewhere, by opening those libraries by path before faster-whisper asks for
  them. Three videos out of a test library transcribe in 2.2 seconds on a 4090 against 7.4 on
  the CPU.

## 1.0.4 - 2026-09-16

### Changed

- A search maps the vector file instead of reading it into memory twice. It used to load the
  whole matrix and then copy it again row by row, even when it was keeping every row, so peak
  memory ran at about three times the file and a container with a hard limit saw that peak. At
  250,000 scenes a query now takes 493 ms and peaks at 608 MB, against 755 ms and 1.6 GB
  before, and a date filter that keeps 9% of the library takes 205 ms rather than 400 ms.
  Results are unchanged.

## 1.0.3 - 2026-09-16

### Fixed

- `latest` points at the CPU image again. The GPU build carried the metadata action's
  automatic `latest` tag, which the `-cuda` suffix does not apply to, so it overwrote the
  plain image and a `docker pull ...:latest` fetched a CUDA build that wants a GPU. Both tag
  sets are now explicit about it. No code change.

## 1.0.2 - 2026-09-16

### Fixed

- The GPU image is published again. Its tag was built from `github.repository`, which carries
  the owner's capitalisation, and a registry only takes a lowercase repository name, so the
  `-cuda` variant failed to publish for 1.0.1 while the plain images went up. It now goes
  through the same metadata action as the rest. No code change.

## 1.0.1 - 2026-09-16

### Fixed

- Piping a command into something that stops reading, `immich-moments --help | head` being the
  usual one, no longer prints a disk error. Windows reports a write to a closed pipe as EINVAL
  rather than EPIPE, so the pipe is probed before the message is believed.

## 1.0.0 - 2026-09-16

First release.

### Added

- `index`: scene segmentation with PySceneDetect, one CLIP embedding per scene from the
  Immich ML container, face matching against the people already named in Immich, and Whisper
  transcription. Checkpointed per asset, so an interrupted run continues.
- `search`: cosine over scene vectors blended with FTS5 BM25 over the transcript, with a
  configurable weight (default 0.65 visual, 0.35 text). Speech hits report the second the
  words were said, not the start of the scene.
- `search --person NAME`: narrows either channel to the scenes that person is in. Repeatable,
  and two names mean both of them in one scene. With no query it lists their scenes newest
  video first, and prints the date where the score would go. `--json` prints the same shape
  the web API returns.
- `serve`: a single page on port 8099 with thumbnails, people chips, transcript quotes, a
  blend slider, a menu of the people in the index, and a link into Immich for every scene.
  Clicking a name on a result filters on that person, and the query and filters live in the
  URL.
- `doctor`: verifies the API key, reports the CLIP and face model names the server is actually
  configured with, and round-trips a real image from the library through `/predict`.
- `index --write-back`: tags under `moments/people/` and `moments/scene/`, plus one fenced
  block in the asset description that makes moments findable from the Description filter in
  Immich's own search. A second run replaces the block instead of appending. `--dry-run`
  prints the mutations and sends nothing.
- Scene labels from a built-in vocabulary of zero-shot CLIP phrases, replaceable with
  `--labels`.
- `relabel`: tries a different vocabulary against the vectors already in the index, so it
  costs one embedding pass over the word list instead of another pass over the videos.
  `--dry-run` shows what would move.
- `search --like SCENE_ID`, and "more like this" on every card in the UI: ranks the index
  against one scene's vector instead of a query. Filters still apply, and the score is a
  plain cosine rather than the blended one.
- `index --prune`: walks the whole library and drops the videos Immich no longer has, with
  their scenes, transcript, thumbnails and audio sidecar. It refuses `--limit`, since a
  partial walk cannot say what is gone.
- Face embeddings are kept per scene, and faces are detected even when nobody is named yet.
  Naming, renaming or merging a person in Immich reaches the scenes already indexed on the
  next `index` run, without downloading anything. People Immich no longer lists by name lose
  theirs in the index the same way.
- `--write-back` skips a video that has been trashed since it was indexed and says so,
  instead of ending the run on the first 404.
- `doctor` lists the videos the last run could not index, with the reason. A failed speech
  pass is now recorded like a failed visual one, and either is cleared by the run that works.
- `search --since` and `--until`, and the two date boxes in the UI: bounds the search by the
  day the video was filmed. Inclusive at both ends, and applied before either channel scores
  anything.
- `search --album NAME`, and the album menu in the UI: narrows the search to the videos in an
  Immich album. Membership is per video, repeatable, and re-read on every `index` run, so a
  video that moves between albums follows on the next one.
- The web UI searches as you type, cross-fades the results where the browser supports view
  transitions, follows the system light or dark setting with a toggle that overrides it, drops
  to one column on a phone, and says which side of the blend found each scene with the raw
  cosine or BM25 value in the tooltip. `/`, `Esc` and `?` are bound.
- `index` shows a progress bar per phase with a remaining-time estimate when it is attached to
  a terminal, and keeps the plain one-line-per-video output when it is piped.
- Configuration from environment variables or an `immich-moments.toml`.
- A Docker image and a compose snippet that sits beside an existing Immich stack.

### Notes

- Visual scores are the cosine margin over the average for the same query across the library,
  divided by 0.10. CLIP is trained at a logit scale of 100, so 0.10 of cosine is ten logits and
  counts as certain. Standard scores were tried first and are wrong for this: dividing by the
  per-query spread removes the very signal that says whether CLIP found anything.
- Scores are relative to the scenes that were searched, so a filtered search rescales against
  what the filter left rather than against the whole library.
- The visual channel normalises against every scene the filters allow, not against the best
  few hundred that get scored. Averaging the survivors instead made the baseline climb with
  the library, which drained the visual side of the blend as the index grew.
- The CLIP model name is read from `/api/system-config`; nothing is hardcoded. A model change
  that changes the vector dimension is detected and refuses to mix vector spaces, asking for
  `--reindex`.
- Videos with no audio track, no speech, HDR transfer functions, rotation matrices, or
  originals that 404 are all recorded and skipped rather than failing the run.
