# PROGRESS

Status: v1.8.0. See [CHANGELOG.md](CHANGELOG.md) for current release history (v1.4.0 through v1.8.0 added VAAPI scene decode, concurrent indexing and sharding, Video Theater, subtitles export, vector compaction, retry caps, Immich v4 API compatibility, offline `status`, silent legacy search fallback, `face_model` tracking, aligned retryable/exhausted health counts, and the Booyaka v3 web UI refresh). Historical notes below from the v1.0 through v1.3.1 passes are kept for reference.

## What exists

A Python 3.12 package, `immich-moments`, with eight commands (`doctor`, `index`, `status`, `search`,
`relabel`, `compact`, `export`, `serve`) and a single-page web UI. It talks to Immich over the public REST API and to Immich's
own machine-learning container. It does not fork Immich, touch its database, re-encode video,
or call any cloud service.

Layout: `cli.py`, `immich.py`, `ml.py`, `scenes.py`, `faces.py`, `transcribe.py`, `store.py`,
`search.py`, `writeback.py`, `subtitles.py`, `benchmark.py`, `web/`, `tests/`, plus `config.py`,
`errors.py`, `indexer.py`, `labels.py` and `media.py`.

## Verified against a live stack

An Immich v3.2.2 docker-compose at `D:\tmp\immich-stack` with 16 real videos, 31 minutes of
footage, 8 named people.

| Check | Result |
| --- | --- |
| `doctor` | 11 checks pass, including a real `/predict` round trip |
| full `index` from an empty data dir | 16 videos, 210 scenes, 118 transcript segments |
| per-phase timings | discover 0.0s, people 1.8s, visual 500.5s, speech 20.8s |
| determinism | a second full index reproduced 210 scenes and 118 segments exactly |
| three hand-written queries | correct video and moment for all three, at the default weight |
| timestamp accuracy | 1.2s, 1.0s and 0s off the true moment, checked against the frame and a separate transcription of the raw audio, not against the index |
| `--write-back --dry-run` | 16 assets planned, zero write requests sent |
| real `--write-back` | 7 tags, 7 links, 16 descriptions |
| second `--write-back` | nothing to change |
| Immich description search | finds the written block, `/api/search/metadata` returns the video |
| Immich smart search | does not find it, which is the gap this closes |
| clean wheel install | `doctor`, `search` and the date range all work from a fresh venv |
| `--since` / `--until` | drops the videos outside the range and rescales the scores against what is left |
| `--like` and "more like this" | 0.984 top cosine against scene 103, and the UI round-trips `?like=103&person=Martin` |
| `relabel` | the default vocabulary moves nothing, a six-phrase one moves 209 of 210 scenes and back |
| Docker image | builds, runs, `doctor` passes on Immich's own compose network |
| renaming a person | renamed Martin to "Martin Selby" in Immich, one `index` run moved 8 faces onto the new name with the visual phase doing no work, and renaming back moved them back |
| `--prune` | trashed a video in Immich, `index --prune` dropped it by name, its scene left the search and its thumbnail left the disk (209 of 210). Restoring it and re-indexing put all 210 back |
| `--prune --limit` | refused, exit 2, before any request is sent |
| `doctor` on a failed video | lists it by name with the ffmpeg error, and still exits 0 |
| `--album` and the album menu | made two albums in Immich over 6 and 2 of the 16 videos, one `index` run picked both up in 0.1s, `search --album "Night shoots"` returned only that album's scenes, and the UI round-trips `?q=...&album=Night+shoots` |

Test suite: 287 passed, including the two slow tests that really run Whisper. The fast subset
also passes from an unpacked sdist in a clean 3.12 venv, which is what CI checks.

## Measured at scale

The live verification above is 16 videos. `tools/scale_bench.py` builds a synthetic index
through the real `Store` write path and times real searches against it, so the schema, the FTS
index and the vector file are what a real run would produce. Only the query embedding is
stubbed, because that is Immich's work and a network call would hide ours behind it. Run on
this box, 512-dim vectors, 14 scenes per video.

| scenes | videos | blended | 9% date filter | text only | more like this | vectors | peak RSS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5,000 | 357 | 7.2 ms | 3.3 ms | 1.2 ms | 5.2 ms | 9.8 MB | 59 MB |
| 25,000 | 1,785 | 50 ms | 22 ms | 4.4 ms | 41 ms | 48.8 MB | 105 MB |
| 100,000 | 7,142 | 204 ms | 80 ms | 19 ms | 177 ms | 195 MB | 273 MB |
| 250,000 | 17,857 | 493 ms | 205 ms | 46 ms | 457 ms | 488 MB | 608 MB |

Latency is linear in scene count, about 2 ms per thousand scenes, and search stays usable well
past any plausible home library. The text channel is cheap throughout, 46 ms at 250,000 scenes,
so FTS5 is not the constraint. The visual channel is all of it.

Those are the numbers after the vector file became a memory map. Before that, a search read the
whole matrix onto the heap with `np.fromfile` and then fancy-indexed it into a second array,
even when the selection was every row in id order: two full copies per query. Old code against
new, same box and same session:

| scenes | blended | 9% date filter | more like this | peak RSS |
| --- | --- | --- | --- | --- |
| 25,000 | 72 to 50 ms | 40 to 22 ms | 86 to 41 ms | 202 to 105 MB |
| 100,000 | 291 to 204 ms | 151 to 80 ms | 351 to 177 ms | 663 to 273 MB |
| 250,000 | 755 to 493 ms | 400 to 205 ms | 957 to 457 ms | 1,581 to 608 MB |

Peak working set is now a little over one copy of the vector file rather than three, and that
copy is a file mapping the kernel can drop under pressure rather than heap it cannot. Narrowing
finally pays: a date range keeping 9% of the library costs 205 ms instead of 400 at 250,000
scenes, because only the pages holding those rows get touched.

What is left is the matmul itself, which is linear and unavoidable without an approximate
index. That would mean a new dependency, a rebuild path and a recall number to measure, and it
buys nothing below a quarter of a million scenes.

## Known limits, written down rather than hidden

- The blend has no relevance judgements behind it. The visual channel is a cosine margin over
  the per-query library average and the text channel is BM25 scaled against its own best
  match, combined with a fixed weight. That is defensible, not optimal. There is no labelled
  query set, so there is no number that says whether 0.65 beats 0.55.
- `VISUAL_DECISIVE_MARGIN` is 0.10 of cosine, which is ten logits at CLIP's logit scale of
  100. It holds across the OpenCLIP variants Immich ships but has only been measured on
  `ViT-B-32__openai`.
- Scene labels come from a fixed vocabulary of about 120 English phrases. They caption, they
  do not classify.
- Faces only match people already named in Immich. Nothing is created or renamed. Naming
  someone later does reach the scenes already indexed, because the face embeddings are kept.
- A video whose pass failed (corrupt file, ML hiccup) is retried on every run, download
  included. The reason is kept and `doctor` shows it, but nothing counts the attempts, so a
  permanently broken file costs a download on every run.
- Pruned scenes leave dead rows in the vector file. Nothing reads them, but only `--reindex`
  compacts the file.
- Whisper transcribes but does not diarise, so the transcript never says who spoke.
- Write-back never removes a tag it once added.
- There is no auth on the web UI.

## Review round after 1.0.0 was cut

A full read of every module found nine real defects, all fixed with a test each before any of
them was believed.

- `discover --limit` checkpointed a truncated enumeration, so every video the limit never
  reached would have been invisible to the next `--since auto` run, permanently.
- The store's SQLite connection was bound to its creating thread, so a search from the web app
  would have raised as soon as it left the event loop.
- `serve` and `search` never checked the stored CLIP model against the configured one. Only
  `index` did, so an index built with another model scored happily against nonsense.
- Vectors are appended before the transaction that points at them. A run killed in between
  left rows nothing references, and the next append would have written past them. The tail is
  now reclaimed at open, including a half-written vector.
- Searches ran the ML HTTP call and SQLite on the event loop, which froze the page and every
  thumbnail behind one query. They run in a thread pool now, one at a time.
- `person_thumbnail` raised on the 404 Immich answers until its own thumbnail job has run, so
  `doctor` failed on a library that was merely still working.
- Both retry loops slept after the final attempt, which is dead wait before an exception
  nobody can act on. The fast test suite got a third faster as a side effect.
- A full disk surfaced as an unhandled `OSError` traceback. It is exit code 7 now, with the
  note that progress is checkpointed.
- `--labels` kept lines whose comment marker was indented, so `  # like this` became a label.

## Enhancements after the review round

- `search --person NAME` and the who menu in the UI, both AND across names. Scores are
  relative to whatever was searched, so a filtered search rescales against what the filter
  left rather than against the whole library.
- `search --json`, sharing one serialiser with the web API so the two shapes cannot drift.
- `search --like SCENE_ID` and "more like this" in the UI, ranking against one scene's vector
  rather than a query. It shares the candidate selection with the visual channel, so the
  filters and the missing-vector handling are the same code.
- `search --since` / `--until` and the date boxes in the UI, bounding a search by the day the
  video was filmed. It is one more clause in the same `Filters` object, so it narrows the
  vectors, the transcript and "more like this" without any of them knowing about dates.
- `index --prune`, dropping the videos Immich no longer lists. A full walk of the library is
  cheap (one request per 250 assets), so the flag simply forces one and diffs the ids.
- Face embeddings stored per scene, with a re-match after every people refresh. A rename,
  a merge, a hide or a name given later reaches the scenes already indexed without a
  download. Faces are now detected on every scene, named people or not, which is one more
  `/predict` call per scene and is what makes naming later work.
- `--write-back` skips trashed videos instead of dying on the first 404.
- `doctor` lists what the last run could not index and why, reading the status the index
  already kept. The speech pass now records a failure the way the visual pass always did.
- `search --album NAME` and the album menu in the UI. Membership lives in its own table and is
  replaced wholesale on every run, since Immich never says that a video left an album. The
  album detail call stopped embedding its assets in Immich 3.2, so membership comes back
  through the same paged video search the walk already uses: one request per album.
- `relabel`, which re-scores the stored vectors against a new vocabulary. On the 16-video
  index the default vocabulary changes nothing, which is the check that the labels on disk
  still match the vectors they came from. A real run against a copy moved 209 of 210 scenes
  to a six-phrase vocabulary and back again, with every label identical afterwards and the
  scores within float32 epsilon.

## Final review pass

A line by line re-read of the brief against the build, after the enhancements above.

### Where the build differs from the brief, stated rather than hidden

- The stack line offers "PyAV or ffmpeg-python". Frames and audio go through `ffmpeg` and
  `ffprobe` as subprocesses instead. ffmpeg-python is a thin argv builder over the same call
  and has had no release since 2022, and PyAV would ship a second FFmpeg build beside the one
  OpenCV already carries for scene detection. The README lists both binaries as requirements
  and a missing one is exit code 5 with the binary named in the message.
- `doctor` round-trips a person thumbnail through `/predict` rather than "one known photo". It
  is a real image from the library, and it is the one image Immich hands back without
  downloading an entire original first.
- There is a fifth command, `relabel`, which the brief does not ask for. It only re-reads
  vectors that are already in the index, so it cannot invent anything the index does not have.
- The worked example is one 14-minute video with 31 scenes. The live run was 16 videos, 31
  minutes and 210 scenes, which answers the acceptance bar of at least ten videos rather than
  the example itself.

Everything else the brief names is present: the five REST endpoints, the three `/predict`
entry shapes, the schema tables (`assets`, `scenes`, `scene_faces`, `people_refs`,
`transcript_segments` as FTS5, `run_state`), the 0.65/0.35 default blend, the fenced
description block replaced rather than appended, every edge case in the EDGE CASES paragraph
with a test each, and every assertion the TESTS paragraph asks for.

### What is missing, and what was built because it was cheap

Built in this round, because each was a small diff against something that already existed:
the person filter, `--json`, `--like`, `relabel`, the `--since` / `--until` range, `--prune`,
the face re-match, the `doctor` list of what failed, and the album filter. The range and the
album are each one more clause on the same `Filters` object, so they narrow the vectors, the
transcript and "more like this" without any of them knowing that dates or albums exist.

Left out, with the reason, in the order I would build them next.

1. A relevance test set. Twenty hand-judged queries would turn the blend weight from a
   defensible number into a measured one. Nothing else here is guesswork, and this is.
2. OCR over the scene frame, for title cards and signs. Same `/predict` plumbing, but it is a
   second model the user has to have pulled.
3. Speaker diarisation, so a description could say who said a line. pyannote needs a Hugging
   Face token and a licence click, which conflicts with shipping no weights.
4. A deep link into Immich at a timestamp. Immich has no such URL today, so the link opens the
   asset and the timestamp is printed beside it.
5. A score floor. A query nothing matches still prints the library's best guess. The score
   column says so, and a badly chosen floor would hide the speech-led hits that land near
   0.35.
6. A retry budget. A file that fails every time is downloaded again on every run. Counting the
   attempts and backing off needs a column and a flag to force a retry anyway, and getting the
   backoff wrong would hide a video that a fixed ML container would now index.

## Presentation pass

Every surface a user actually sees, gone over once with the current platform rather than a
2018 one.

- The page is rebuilt on `light-dark()` over oklch tokens with `color-mix` for the soft
  variants, so one token block covers both themes and the `@supports` fallback covers the
  browsers that lack it. The toggle writes `data-theme` and an inline script applies it before
  first paint, so a reload never flashes the other theme.
- Searching happens as you type after a 350 ms pause, with an `AbortController` cancelling the
  superseded request. A skeleton grid only appears if the answer takes longer than 200 ms,
  below which a spinner reads as a glitch rather than as progress.
- Result swaps go through `document.startViewTransition` where it exists, and straight through
  where it does not or where the user asked for reduced motion.
- Each card says which side of the blend found it, with the raw cosine or BM25 in the tooltip.
  A blended contribution bar was considered and dropped: cosine and BM25 are not on comparable
  scales, so any split shown would have been invented.
- The empty result offers the narrowings in play as one-click removals, since dropping a
  filter is the usual way out of no results.
- `/`, `Esc`, `?` are bound, `?` works from the autofocused box as long as it is empty, and
  the panel is a native `popover` rather than a hand-rolled modal.
- The phone layout unsticks the header and drops to one column. A sticky header with wrapped
  controls ate most of a 390px viewport.
- `index` on a terminal is a `rich` progress bar per phase with a remaining-time estimate.
  Piped, it still prints one plain line per video, which is what the README captures and what
  a log file wants.

## Run against a second CLIP model

Immich's CLIP model is a server setting, not one of ours, so whatever it is configured with is
what scenes get embedded with. Everything up to 1.0.5 had only ever been run against the Immich
default, `ViT-B-32__openai`. Pointing the same 16-video library at `ViT-L-16-SigLIP-384__webli`
found one bug and put a number on the trade.

The bug: every scene came out with no label at all, silently. Labels keep the closest phrase
from the vocabulary if it clears `label_min_similarity`, default 0.22, and that number was an
OpenAI-CLIP cosine. Over the same 211 scenes and 234 labels the winner scores a median 0.256
under ViT-B-32 and 0.066 under SigLIP, whose rows average below zero. Standardising the row
first makes the two agree: median z 3.26 either way, p5 2.54 against 2.69. A floor of 2.3
labels 210 of 211 scenes under ViT-B-32, against the 209 that 0.22 labelled, and 211 of 211
under SigLIP against none. So the floor is now `label_min_zscore`, and the old name is refused
rather than ignored.

The trade: one frame through the ML container takes 0.045s on ViT-B-32 and 1.35s on
ViT-L-16-SigLIP-384, both on CPU, so the visual phase over this library went from about a
minute to 507 seconds. What that buys is the ranking. "food on a table" moved from a rendered
glass on a table, three of the top six, to the actual diner scene at ranks one, four and five.
"a person crying" moved from four scenes labelled "a dark indoor scene" to the close-up of a
face that is the answer. Worth it for a library indexed once, and the reason the README no
longer implies the default is the only option.

## Distribution

Published on the owner's instruction: `github.com/Booyaka101/immich-moments`,
`pypi.org/project/immich-moments`, and `ghcr.io/booyaka101/immich-moments` on the v1.2.2 tag.

1.0.0 and 1.0.1 were uploaded to PyPI with the account token, because trusted publishing needs
a pending publisher registered on pypi.org and that is a logged-in browser step. Registering it
against this repository, workflow `release.yml`, environment `pypi`, makes every later tag
publish itself from CI.

Announcing is still to do, and the single best first step is the Immich discussion that asks
for exactly this: `immich-app/immich` discussion 5936, 62 upvotes and still open. A reply there
with the compose snippet and one screenshot lands in front of the people who already know they
want it, which beats a cold post to r/selfhosted. r/selfhosted after that.

## Repository state

- Version 1.2.2 everywhere: `pyproject.toml`, `CHANGELOG.md`, the compose example, the README's
  compose snippet and the status line at the top of this file.
- `ruff check` and `ruff format --check` clean.
- CI workflow covers 3.12 and 3.13 on Ubuntu and Windows, lint, packaging, and a Docker build.
- Release workflow is tag-triggered, re-verifies, and refuses a tag that disagrees with
  `pyproject.toml`.

## Review and hardening pass, 2026-10-26

Reviewed all substantive Python modules, web JavaScript and HTML, Docker/compose settings,
CI workflows and relevant documentation. Search cancellation is isolated in PR #20; this
hardening branch starts from main and does not include that PR.

Confirmed and fixed redirect forwarding, ignored ML ping failures, end-of-walk discovery
checkpoints, unlocked vector appends/recovery/reset, stale visual calibration after replacement,
unavailable-asset retry eligibility, zero-distance face selection and numeric input validation.
Added opt-in `index --fail-on-error` for scheduled runs, retaining best-effort defaults.

Verification: 424 fast Python tests passed, 2 slow/live tests deselected. Regression tests use
replayed HTTP transports, SQLite write-lock assertions and real local media processing. Ruff
lint and formatting passed. No live Immich or interactive-browser verification was performed.

Remaining limits and follow-up candidates:

- Concurrent indexers and rebuilding while serving remain unsupported. The vector file and
  SQLite database are not a single crash-atomic storage system.
- Malformed ML vector/face payloads can still surface as generic errors.
- Startup failures can leave clients unclosed until process exit.
- Write-back planning can race intervening description edits; avoid simultaneous manual edits.
- The web UI still has no authentication. Keep it local or behind authentication.

The bounded review/implementation/verification pass is complete. The owner subsequently
authorized merging, tagging and publishing. PRs #20 and #21 are merged; their combined code
passed all eight CI checks. Version 1.3.1 is prepared for a release PR, followed by CI on the
exact main commit before tagging. Existing publication gates remain unchanged.
