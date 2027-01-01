"""The command line itself: version, help, and what a user sees when something is wrong.

Every failure here must reach the terminal as a sentence, not a traceback, so these drive
`main()` rather than the Typer app where the error handling lives.
"""

from __future__ import annotations

import errno
import json
import sys

import numpy as np
import pytest
from rich.console import Console
from typer.testing import CliRunner

from immich_moments import __version__
from immich_moments import cli as cli_module
from immich_moments.cli import _ffmpeg_rows, app, main
from immich_moments.config import Config
from immich_moments.errors import ConfigError, ImmichError, MediaError, StorageError
from immich_moments.indexer import IndexReport
from immich_moments.labels import LabelIndex
from immich_moments.search import Hit
from immich_moments.store import FaceRecord, SceneRecord, Store

from conftest import unit

runner = CliRunner()

CREDENTIALS = ("IMMICH_URL", "IMMICH_API_KEY", "IMMICH_ML_URL", "DATA_DIR", "IMMICH_MOMENTS_CONFIG")


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """A developer's own server must not decide whether these tests pass."""
    for name in CREDENTIALS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.chdir(tmp_path)


def run(*args: str, monkeypatch: pytest.MonkeyPatch) -> tuple[int, str]:
    """Drive the installed entry point the way the shell does."""
    monkeypatch.setattr(sys, "argv", ["immich-moments", *args])
    with pytest.raises(SystemExit) as exit_info:
        main()
    return exit_info.value.code, ""


def test_version_is_the_packaged_one() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_bare_invocation_shows_the_commands() -> None:
    result = runner.invoke(app, [])
    assert result.exit_code == 2  # click's code for "pick a command"
    for command in ("doctor", "index", "search", "serve"):
        assert command in result.stdout


def test_doctor_says_when_ffmpeg_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every other check passes without it, and the first index run is what tells you."""
    monkeypatch.setattr(
        "immich_moments.cli.ffprobe_path",
        lambda: (_ for _ in ()).throw(MediaError("ffprobe is not on PATH. It ships with ffmpeg")),
    )

    rows = _ffmpeg_rows()

    assert [row[0] for row in rows] == ["[red]!![/]"]
    assert "ffprobe is not on PATH" in rows[0][2]


def test_doctor_says_when_ffmpeg_cannot_tone_map(monkeypatch: pytest.MonkeyPatch) -> None:
    """A build without libzimg indexes HDR video at the wrong colours rather than failing."""
    monkeypatch.setattr("immich_moments.cli.ffprobe_path", lambda: "/usr/bin/ffprobe")
    monkeypatch.setattr("immich_moments.cli.ffmpeg_path", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr("immich_moments.cli.has_zscale", lambda: False)

    rows = _ffmpeg_rows()

    assert [row[0] for row in rows] == ["[green]OK[/]", "[yellow]--[/]"]
    assert "zscale" in rows[1][2]


def test_a_working_ffmpeg_is_one_quiet_line(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("immich_moments.cli.ffprobe_path", lambda: "/usr/bin/ffprobe")
    monkeypatch.setattr("immich_moments.cli.ffmpeg_path", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr("immich_moments.cli.has_zscale", lambda: True)

    assert _ffmpeg_rows() == [("[green]OK[/]", "ffmpeg", "/usr/bin/ffmpeg")]


def test_doctor_reports_scene_decode_row_when_hwaccel_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("immich_moments.cli.ffprobe_path", lambda: "/usr/bin/ffprobe")
    monkeypatch.setattr("immich_moments.cli.ffmpeg_path", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr("immich_moments.cli.has_zscale", lambda: True)

    monkeypatch.setattr("immich_moments.cli.has_vaapi", lambda dev: dev == "/dev/dri/renderD128")
    ready = _ffmpeg_rows(Config(scene_hwaccel="auto"))
    assert ready[-1] == ("[green]OK[/]", "Scene decode", "VAAPI ready on /dev/dri/renderD128")

    monkeypatch.setattr("immich_moments.cli.has_vaapi", lambda _dev: False)
    fallback = _ffmpeg_rows(Config(scene_hwaccel="vaapi"))
    assert fallback[-1] == (
        "[yellow]--[/]",
        "Scene decode",
        "VAAPI unavailable on /dev/dri/renderD128; using CPU OpenCV fallback",
    )


def test_missing_credentials_name_the_variable(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    code, _ = run("doctor", monkeypatch=monkeypatch)
    assert code == ConfigError.exit_code
    captured = capsys.readouterr()
    assert "IMMICH_URL is not set" in captured.err
    assert "Traceback" not in captured.err


def test_a_bad_phase_is_a_sentence_not_a_stack_trace(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setenv("IMMICH_URL", "http://localhost:2283")
    monkeypatch.setenv("IMMICH_API_KEY", "key")

    code, _ = run("index", "--phase", "speech", monkeypatch=monkeypatch)

    assert code == 1
    captured = capsys.readouterr()
    assert "--phase must be all, visual or audio" in captured.err
    assert "Traceback" not in captured.err


def test_a_server_that_is_not_there_is_reported_as_such(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """Port 1 is reserved and nothing listens on it, so this is a real connection failure."""
    monkeypatch.setenv("IMMICH_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("IMMICH_API_KEY", "key")
    monkeypatch.setenv("IMMICH_MOMENTS_MAX_RETRIES", "1")

    code, _ = run("doctor", monkeypatch=monkeypatch)

    captured = capsys.readouterr()
    assert code == ImmichError.exit_code
    assert "cannot reach" in captured.err
    assert "Traceback" not in captured.err


def test_an_unknown_option_in_the_config_file_names_the_file(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path
) -> None:
    config = tmp_path / "immich-moments.toml"
    config.write_text("[immich_moments]\nvisual_wieght = 0.5\n", encoding="utf-8")

    code, _ = run("search", "anything", "-c", str(config), monkeypatch=monkeypatch)

    captured = capsys.readouterr()
    assert code == ConfigError.exit_code
    assert "visual_wieght" in captured.err
    assert "Traceback" not in captured.err


def test_a_full_disk_is_the_environment_talking_not_a_bug(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """ENOSPC used to print "unexpected OSError" and ask the user to report it."""
    monkeypatch.setenv("IMMICH_URL", "http://localhost:2283")
    monkeypatch.setenv("IMMICH_API_KEY", "key")

    def full(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("immich_moments.cli._clients", full)

    code, _ = run("index", monkeypatch=monkeypatch)

    captured = capsys.readouterr()
    assert code == StorageError.exit_code
    assert "No space left on device" in captured.err
    assert "report it" not in captured.err
    assert "Traceback" not in captured.err


class StubClient:
    """Stands in for the Immich and ML clients, neither of which a filter test needs."""

    def __enter__(self) -> StubClient:
        return self

    def __exit__(self, *_exc) -> None:
        return None


def stub_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMMICH_URL", "http://immich.test")
    monkeypatch.setenv("IMMICH_API_KEY", "key")
    monkeypatch.setattr(
        "immich_moments.cli._clients",
        lambda _config: (StubClient(), StubClient(), "ViT-B-32__openai", "buffalo_l"),
    )


@pytest.mark.parametrize(
    "args",
    [
        ["index", "--limit", "0", "--reindex"],
        ["search", "cake", "--limit", "-1"],
    ],
)
def test_invalid_cli_ranges_are_rejected_before_connecting(args, monkeypatch) -> None:
    def unexpected(*_args, **_kwargs):
        pytest.fail("invalid flags must not reach the server or reset the index")

    monkeypatch.setattr(cli_module, "_clients", unexpected)
    result = runner.invoke(app, args)
    assert result.exit_code == 2
    assert "Invalid value" in result.output


@pytest.mark.parametrize("command,flag", [("search", "--weight"), ("relabel", "--min-zscore")])
def test_nonfinite_cli_overrides_are_rejected_before_connecting(command, flag, monkeypatch, capsys) -> None:
    code, _ = run(command, flag, "nan", monkeypatch=monkeypatch)
    assert code == ConfigError.exit_code
    assert "must be finite" in capsys.readouterr().err


def test_out_of_range_search_weight_uses_config_validation(monkeypatch, capsys) -> None:
    code, _ = run("search", "cake", "--weight", "2", monkeypatch=monkeypatch)
    assert code == ConfigError.exit_code
    assert "visual_weight must be between 0 and 1" in capsys.readouterr().err


@pytest.mark.parametrize(
    "strict,problem,expected",
    [(False, "failed", 0), (True, "failed", 1), (True, "unavailable", 1), (True, None, 0)],
)
def test_fail_on_error_reports_everything_before_exiting(strict, problem, expected, monkeypatch) -> None:
    stub_clients(monkeypatch)
    monkeypatch.setattr(StubClient, "embed_text", lambda _self, _text: unit(1), raising=False)
    report = IndexReport(discovered=2, visual_indexed=1)
    if problem == "failed":
        report.failed = [("broken.mp4", "corrupt file")]
    elif problem == "unavailable":
        report.unavailable = ["broken.mp4"]
    monkeypatch.setattr(cli_module, "run_index", lambda *_args, **_kwargs: report)
    args = ["index", "--fail-on-error"] if strict else ["index"]
    result = runner.invoke(app, args)
    assert result.exit_code == expected, result.output
    assert "discovered" in result.output
    assert "timings" in result.output
    if problem:
        assert "broken.mp4" in result.output


def test_searching_for_nothing_at_all_says_what_to_type(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    stub_clients(monkeypatch)

    code, _ = run("search", monkeypatch=monkeypatch)

    captured = capsys.readouterr()
    assert code == ConfigError.exit_code
    assert "--person" in captured.err


def test_a_person_nobody_is_indexed_under_is_not_silently_empty(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """A typo would otherwise be indistinguishable from a person who is in no video."""
    stub_clients(monkeypatch)

    code, _ = run("search", "--person", "Ana", monkeypatch=monkeypatch)

    captured = capsys.readouterr()
    assert code == ConfigError.exit_code
    assert "Ana" in captured.err
    assert "none yet" in captured.err


def capture_filters(monkeypatch: pytest.MonkeyPatch) -> dict:
    """The kwargs `search` hands the ranker, so a filter test needs no ranking at all."""
    seen: dict = {}

    def capture(_store, _ml, _query, **kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr("immich_moments.cli.run_search", capture)
    return seen


def test_a_person_is_filtered_by_the_spelling_the_index_uses(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path
) -> None:
    """SQLite's lower() is ASCII only, so the typed name is resolved before it reaches SQL."""
    stub_clients(monkeypatch)
    seed_index(tmp_path / "data", ["a garden"], person="Zoë")
    seen = {}

    def capture(_store, _ml, _query, **kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr("immich_moments.cli.run_search", capture)

    code, _ = run("search", "--person", "ZOË", monkeypatch=monkeypatch)

    assert code == 1  # no hits, because the stub returns none
    assert seen["filters"].people == ("Zoë",)


def test_a_date_range_reaches_the_filters(monkeypatch: pytest.MonkeyPatch, capsys, tmp_path) -> None:
    stub_clients(monkeypatch)
    seed_index(tmp_path / "data", ["a garden"])
    seen = capture_filters(monkeypatch)

    code, _ = run("search", "--since", "2019-07-01", "--until", "2019-07-31", monkeypatch=monkeypatch)

    assert code == 1  # no hits, because the stub returns none
    assert (seen["filters"].since, seen["filters"].until) == ("2019-07-01", "2019-07-31")


def test_an_empty_result_repeats_what_was_asked_for(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path
) -> None:
    """A filter that leaves nothing looks like a broken index unless the message says otherwise."""
    stub_clients(monkeypatch)
    seed_index(tmp_path / "data", ["a garden"], person="Zoë")
    capture_filters(monkeypatch)

    code, _ = run("search", "--person", "Zoë", "--since", "2019-07-01", monkeypatch=monkeypatch)

    captured = capsys.readouterr()
    assert code == 1
    assert "with Zoë since 2019-07-01" in captured.out


def test_a_day_that_is_not_a_date_is_a_sentence_not_a_stack_trace(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    stub_clients(monkeypatch)

    code, _ = run("search", "candles", "--since", "last summer", monkeypatch=monkeypatch)

    captured = capsys.readouterr()
    assert code == ConfigError.exit_code
    assert "2019-07-04" in captured.err
    assert "Traceback" not in captured.err


def test_a_query_and_a_scene_to_rank_against_do_not_mix(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    stub_clients(monkeypatch)

    code, _ = run("search", "candles", "--like", "3", monkeypatch=monkeypatch)

    captured = capsys.readouterr()
    assert code == ConfigError.exit_code
    assert "takes no query" in captured.err


def test_json_output_is_machine_readable(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    stub_clients(monkeypatch)
    hit = Hit(
        scene_id=1,
        asset_id="a1",
        original_file_name="birthday.mp4",
        scene_index=2,
        file_created_at="2026-06-01T00:00:00Z",
        start_seconds=10.0,
        end_seconds=20.0,
        label="blowing out candles",
        label_score=0.3,
        thumb_path="a1-2.jpg",
        visual_score=0.4,
        text_score=0.0,
        score=0.9,
        people=["Anna"],
    )
    monkeypatch.setattr("immich_moments.cli.run_search", lambda *_a, **_k: [hit])

    code, _ = run("search", "candles", "--json", monkeypatch=monkeypatch)

    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload == [hit.as_dict("http://immich.test")]
    assert payload[0]["timestamp"] == "00:10"
    assert payload[0]["immich_url"] == "http://immich.test/photos/a1"


def seed_index(data_dir, labels, person: str | None = None, album: str | None = None) -> None:
    """A two-scene index on disk, so `relabel` has real vectors to read back."""
    config = Config(
        immich_url="http://immich.test",
        immich_api_key="key",
        ml_url="http://ml.test",
        data_dir=data_dir,
    )
    config.ensure_dirs()
    with Store(config) as store:
        store.check_model("ViT-B-32__openai", 8, reindex=False)
        store.upsert_asset(
            "a1",
            original_file_name="a1.mp4",
            file_created_at="2026-06-01T00:00:00Z",
            updated_at="2026-06-01T00:00:00Z",
            duration_seconds=30.0,
        )
        store.replace_scenes(
            "a1",
            [
                SceneRecord(
                    index,
                    0.0,
                    5.0,
                    vector=unit(index),
                    label=label,
                    label_score=0.3,
                    faces=[FaceRecord("p1", person, 0.2, 0.9, (1, 2, 3, 4))] if person else None,
                )
                for index, label in enumerate(labels)
            ],
            store.vectors(8),
            indexed_at="2026-06-01T00:00:00Z",
        )
        if album:
            store.replace_albums([("a1", "al1", album)])


def stub_labels(monkeypatch: pytest.MonkeyPatch, *, wins: str) -> None:
    """Every scene lands on one label, whatever its vector, so the diff is the thing under test."""
    monkeypatch.setattr(
        "immich_moments.cli.build_label_index",
        lambda *_a, **_k: LabelIndex([wins], np.ones((1, 8), np.float32), min_zscore=-1.0),
    )


def test_relabelling_an_empty_index_says_to_index_first(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    stub_clients(monkeypatch)

    code, _ = run("relabel", monkeypatch=monkeypatch)

    assert code == 1
    assert "index` first" in capsys.readouterr().out


def test_a_dry_run_relabel_writes_nothing(monkeypatch: pytest.MonkeyPatch, capsys, tmp_path) -> None:
    stub_clients(monkeypatch)
    seed_index(tmp_path / "data", ["a garden", "a garden"])
    stub_labels(monkeypatch, wins="a birthday cake")

    code, _ = run("relabel", "--dry-run", monkeypatch=monkeypatch)

    out = capsys.readouterr().out
    assert code == 0
    assert "2 change(s)" in out
    assert "nothing written" in out
    assert labels_on_disk(tmp_path / "data") == ["a garden", "a garden"]


def test_relabelling_rewrites_the_labels_that_moved(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path
) -> None:
    stub_clients(monkeypatch)
    seed_index(tmp_path / "data", ["a garden", "a birthday cake"])
    stub_labels(monkeypatch, wins="a birthday cake")

    code, _ = run("relabel", monkeypatch=monkeypatch)

    out = capsys.readouterr().out
    assert code == 0
    assert "1 change(s): 0 newly labelled, 0 cleared, 1 moved to another label" in out
    assert labels_on_disk(tmp_path / "data") == ["a birthday cake", "a birthday cake"]


def labels_on_disk(data_dir) -> list[str | None]:
    config = Config(
        immich_url="http://immich.test", immich_api_key="key", ml_url="http://ml.test", data_dir=data_dir
    )
    with Store(config) as store:
        return [row["label"] for row in store.labelled_scenes()]


@pytest.mark.parametrize("extra", [("--limit", "3"), ("--since", "2026-01-01")])
def test_prune_with_a_partial_walk_is_refused_before_anything_connects(
    extra: tuple[str, ...], monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """Honouring one and ignoring the other would silently drop every video outside the window."""
    code, _ = run("index", "--prune", *extra, monkeypatch=monkeypatch)

    captured = capsys.readouterr()
    assert code == ConfigError.exit_code
    assert "whole library" in captured.err


@pytest.mark.parametrize("flag", ["--reindex", "--write-back"])
def test_prune_preview_rejects_mutating_flags(flag, monkeypatch, capsys) -> None:
    code, _ = run("index", "--prune", "--dry-run", flag, monkeypatch=monkeypatch)
    assert code == ConfigError.exit_code
    assert "cannot be combined" in capsys.readouterr().err


def test_prune_preview_without_an_index_does_not_create_one(tmp_path) -> None:
    result = runner.invoke(app, ["index", "--prune", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "No local index to prune." in result.output
    assert not (tmp_path / "data").exists()


def test_prune_preview_lists_missing_videos_without_changing_the_index(config, monkeypatch) -> None:
    config.ensure_dirs()
    monkeypatch.setenv("DATA_DIR", str(config.data_dir))
    with Store(config) as store:
        store.upsert_asset("gone", original_file_name="[old].mp4", file_created_at=None, updated_at=None)
        store.upsert_asset("keep", original_file_name="keep.mp4", file_created_at=None, updated_at=None)
        store.set_state("last_discovery", "before")
    audio = config.audio_dir / "gone.flac"
    audio.write_bytes(b"sidecar")

    class Catalogue:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def iter_videos(self, *, updated_after):
            assert updated_after is None
            yield {"id": "keep", "originalFileName": "new-name.mp4"}
            yield {"id": "new"}

    monkeypatch.setattr(cli_module, "ImmichClient", lambda _config: Catalogue())
    result = runner.invoke(app, ["index", "--prune", "--dry-run"])
    assert result.exit_code == 0, result.exception
    assert "2 video(s) listed by Immich; 1 would be removed" in result.output
    assert "[old].mp4" in result.output
    with Store(config, read_only=True) as store:
        assert store.asset("gone") is not None
        assert store.asset("keep")["original_file_name"] == "keep.mp4"
        assert store.asset("new") is None
        assert store.get_state("last_discovery") == "before"
    assert audio.read_bytes() == b"sidecar"


def test_an_album_is_filtered_by_the_spelling_the_index_uses(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path
) -> None:
    stub_clients(monkeypatch)
    seed_index(tmp_path / "data", ["a garden"], album="Föhr 2026")
    seen = capture_filters(monkeypatch)

    code, _ = run("search", "--album", "föhr 2026", monkeypatch=monkeypatch)

    assert code == 1  # no hits, because the stub returns none
    assert seen["filters"].albums == ("Föhr 2026",)
    assert "in Föhr 2026" in capsys.readouterr().out


def test_an_album_the_index_has_never_seen_is_not_silently_empty(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path
) -> None:
    """Immich albums holding only photos never reach the index, and neither does a typo."""
    stub_clients(monkeypatch)
    seed_index(tmp_path / "data", ["a garden"], album="Föhr 2026")

    code, _ = run("search", "--album", "Holiday", monkeypatch=monkeypatch)

    captured = capsys.readouterr()
    assert code == ConfigError.exit_code
    assert "Holiday" in captured.err
    assert "Indexed albums: Föhr 2026" in captured.err


def test_a_piped_index_keeps_one_plain_line_per_video(capsys) -> None:
    """The README captures these lines, and a log file wants them unadorned."""
    with cli_module._index_progress() as report:
        report("visual", 2, 7, "beach [4k].mp4")
    assert capsys.readouterr().out.strip() == "visual 2/7  beach [4k].mp4"


def test_a_terminal_index_gets_a_bar_per_phase(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setattr(cli_module, "console", Console(force_terminal=True, width=100))
    with cli_module._index_progress() as report:
        report("visual", 1, 2, "beach.mp4")
        report("speech", 1, 1, "beach.mp4")
    out = capsys.readouterr().out
    assert "visual" in out and "speech" in out
    assert "/2" in out


class _DeadPipe:
    def flush(self) -> None:
        raise OSError(errno.EINVAL, "Invalid argument")


def test_a_reader_that_hung_up_is_not_a_disk_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """`immich-moments --help | head` must not claim the disk is full."""
    assert cli_module._reader_hung_up(BrokenPipeError())
    assert not cli_module._reader_hung_up(OSError(errno.ENOSPC, "No space left on device"))
    # EINVAL is what Windows raises for a write to a closed pipe, and for plenty else besides.
    assert not cli_module._reader_hung_up(OSError(errno.EINVAL, "Invalid argument"))
    monkeypatch.setattr(sys, "stdout", _DeadPipe())
    assert cli_module._reader_hung_up(OSError(errno.EINVAL, "Invalid argument"))


def canned_search(monkeypatch: pytest.MonkeyPatch, visual_score: float, floor: float | None) -> None:
    """One hit at a known cosine against a known reference, which is all the note turns on."""
    hit = Hit(
        scene_id=1,
        asset_id="a1",
        original_file_name="clip.mp4",
        scene_index=0,
        file_created_at="2026-06-01T00:00:00Z",
        start_seconds=0.0,
        end_seconds=10.0,
        label="a dark indoor scene",
        label_score=0.9,
        thumb_path=None,
        visual_score=visual_score,
        text_score=0.0,
        score=0.5,
    )
    monkeypatch.setattr("immich_moments.cli.run_search", lambda *_args, **_kw: [hit])
    monkeypatch.setattr("immich_moments.search.visual_reference", lambda *_args: floor)


def test_a_query_with_no_answer_says_so_above_the_results(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path
) -> None:
    """Ranking always has a top, so a full page is not on its own evidence of a match."""
    stub_clients(monkeypatch)
    seed_index(tmp_path / "data", ["a garden"])
    canned_search(monkeypatch, visual_score=0.02, floor=0.0377)

    code, _ = run("search", "a dog", monkeypatch=monkeypatch)

    assert code == 0
    assert "Nothing in your library looks much like that" in capsys.readouterr().out


def test_a_query_with_an_answer_says_nothing_extra(monkeypatch: pytest.MonkeyPatch, capsys, tmp_path) -> None:
    stub_clients(monkeypatch)
    seed_index(tmp_path / "data", ["a garden"])
    canned_search(monkeypatch, visual_score=0.15, floor=0.0377)

    code, _ = run("search", "a train", monkeypatch=monkeypatch)

    assert code == 0
    assert "looks much like that" not in capsys.readouterr().out


def test_a_library_too_empty_to_measure_makes_no_claim(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path
) -> None:
    stub_clients(monkeypatch)
    seed_index(tmp_path / "data", ["a garden"])
    canned_search(monkeypatch, visual_score=0.0, floor=None)

    code, _ = run("search", "a dog", monkeypatch=monkeypatch)

    assert code == 0
    assert "looks much like that" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "args",
    [
        ["index", "--shard", "0/2", "--prune"],
        ["index", "--shard", "0/2", "--reindex"],
        ["index", "--skip-discover", "--prune"],
        ["index", "--skip-discover", "--reindex"],
    ],
)
def test_shard_and_skip_discover_reject_prune_and_reindex_before_connecting(
    args: list[str], monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    def unexpected(*_args, **_kwargs):
        pytest.fail("incompatible index flags must fail before connecting")

    monkeypatch.setattr(cli_module, "_clients", unexpected)
    code, _ = run(*args, monkeypatch=monkeypatch)
    assert code == ConfigError.exit_code
    assert "cannot be combined" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--prune", "--reindex"])
def test_env_shard_also_rejects_prune_and_reindex_before_connecting(
    flag: str, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    def unexpected(*_args, **_kwargs):
        pytest.fail("env shard with incompatible flags must fail before connecting")

    monkeypatch.setenv("IMMICH_MOMENTS_SHARD", "0/2")
    monkeypatch.setattr(cli_module, "_clients", unexpected)
    code, _ = run("index", flag, monkeypatch=monkeypatch)
    assert code == ConfigError.exit_code
    assert "cannot be combined" in capsys.readouterr().err


def test_invalid_workers_and_shard_cli_flags_fail_before_connecting(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    def unexpected(*_args, **_kwargs):
        pytest.fail("invalid workers/shard must fail before connecting")

    monkeypatch.setattr(cli_module, "_clients", unexpected)
    result = runner.invoke(app, ["index", "--workers", "0"])
    assert result.exit_code == 2
    assert "Invalid value" in result.output

    code, _ = run("index", "--shard", "4/4", monkeypatch=monkeypatch)
    assert code == ConfigError.exit_code
    assert "shard" in capsys.readouterr().err


def test_index_cli_forwards_workers_shard_and_skip_discover(monkeypatch: pytest.MonkeyPatch) -> None:
    stub_clients(monkeypatch)
    monkeypatch.setattr(StubClient, "embed_text", lambda _self, _text: unit(1), raising=False)
    seen: dict = {}

    def capture(*_args, **kwargs):
        seen.update(kwargs)
        return IndexReport()

    monkeypatch.setattr(cli_module, "run_index", capture)
    result = runner.invoke(app, ["index", "--workers", "3", "--shard", "1/4", "--skip-discover"])
    assert result.exit_code == 0, result.output
    assert seen["workers"] == 3
    assert seen["shard"] == (1, 4)
    assert seen["skip_discover"] is True


def test_index_cli_forwards_retry_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    stub_clients(monkeypatch)
    monkeypatch.setattr(StubClient, "embed_text", lambda _self, _text: unit(1), raising=False)
    seen: dict = {}

    def capture(*_args, **kwargs):
        seen.update(kwargs)
        return IndexReport()

    monkeypatch.setattr(cli_module, "run_index", capture)
    result = runner.invoke(app, ["index", "--retry-failed"])
    assert result.exit_code == 0, result.output
    assert seen["retry_failed"] is True


def test_search_cli_forwards_per_video_offset_and_sort(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    stub_clients(monkeypatch)
    seed_index(tmp_path / "data", ["a garden"])
    seen = capture_filters(monkeypatch)

    code, _ = run(
        "search",
        "candles",
        "--per-video",
        "--offset",
        "4",
        "--sort",
        "oldest",
        monkeypatch=monkeypatch,
    )
    assert code == 1
    assert seen["group_by"] == "video"
    assert seen["offset"] == 4
    assert seen["sort"] == "oldest"


def test_search_cli_rejects_invalid_sort_before_connecting(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    def unexpected(*_args, **_kwargs):
        pytest.fail("invalid --sort must fail before connecting")

    monkeypatch.setattr(cli_module, "_clients", unexpected)
    code, _ = run("search", "candles", "--sort", "random", monkeypatch=monkeypatch)
    assert code == ConfigError.exit_code
    assert "sort" in capsys.readouterr().err


def test_compact_cli_handles_missing_index_dry_run_and_compaction(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    def unexpected(*_args, **_kwargs):
        pytest.fail("compact must not contact Immich or ML")

    monkeypatch.setattr(cli_module, "_clients", unexpected)

    missing = runner.invoke(app, ["compact"])
    assert missing.exit_code == 0
    assert "No local index to compact." in missing.output

    config = Config(data_dir=tmp_path / "data")
    config.ensure_dirs()
    with Store(config) as store:
        store.check_model("clip", 8, reindex=False)
        vectors = store.vectors()
        for aid, seed in (("gone", 1), ("keep", 2)):
            store.upsert_asset(
                aid,
                original_file_name=f"{aid}.mp4",
                file_created_at="2026-06-01T00:00:00Z",
                updated_at="2026-06-01T00:00:00Z",
            )
            store.replace_scenes(aid, [SceneRecord(0, 0.0, 5.0, vector=unit(seed))], vectors, indexed_at="t")
        store.prune_assets(["keep"])

    preview = runner.invoke(app, ["compact", "--dry-run"])
    assert preview.exit_code == 0, preview.output
    preview_text = " ".join(preview.output.split())
    assert "1 dead row(s)" in preview_text
    assert "No changes made." in preview_text

    compacted = runner.invoke(app, ["compact"])
    assert compacted.exit_code == 0, compacted.output
    assert "reclaimed 1 dead row(s)" in compacted.output

    already = runner.invoke(app, ["compact"])
    assert already.exit_code == 0, already.output
    assert "already compact" in already.output


def test_export_cli_writes_vtt_and_srt_without_mangling_brackets(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path
) -> None:
    from immich_moments.store import TranscriptRecord

    config = Config(data_dir=tmp_path / "data")
    config.ensure_dirs()
    with Store(config) as store:
        store.upsert_asset(
            "a1",
            original_file_name="a1.mp4",
            file_created_at="2026-06-01T00:00:00Z",
            updated_at="2026-06-01T00:00:00Z",
        )
        store.replace_transcript(
            "a1",
            [TranscriptRecord(1.0, 3.5, "[music] happy & bright --> cue")],
            indexed_at="t",
            has_audio=True,
        )

    code, _ = run("export", "a1", monkeypatch=monkeypatch)
    assert code == 0
    out = capsys.readouterr().out
    assert out == ("WEBVTT\n\n00:00:01.000 --> 00:00:03.500\n[music] happy &amp; bright --&gt; cue\n\n")

    srt_file = tmp_path / "out.srt"
    result = runner.invoke(app, ["export", "a1", "--format", "srt", "--output", str(srt_file)])
    assert result.exit_code == 0, result.output
    assert srt_file.read_text(encoding="utf-8") == (
        "1\n00:00:01,000 --> 00:00:03,500\n[music] happy & bright --> cue\n\n"
    )

    bad_fmt, _ = run("export", "a1", "--format", "ass", monkeypatch=monkeypatch)
    assert bad_fmt == ConfigError.exit_code
    capsys.readouterr()

    missing_asset, _ = run("export", "nope", monkeypatch=monkeypatch)
    assert missing_asset == ConfigError.exit_code
    assert "not in the index" in capsys.readouterr().err


def test_doctor_warns_on_deprecated_api_fallbacks_and_disabled_features(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("IMMICH_URL", "http://localhost:2283")
    monkeypatch.setenv("IMMICH_API_KEY", "key")
    monkeypatch.setattr("immich_moments.cli.ffprobe_path", lambda: "/usr/bin/ffprobe")
    monkeypatch.setattr("immich_moments.cli.ffmpeg_path", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr("immich_moments.cli.has_zscale", lambda: True)
    monkeypatch.setattr(
        "immich_moments.cli._probe_image", lambda _immich, _people, _video: (b"jpeg", "thumb", False)
    )

    def make_fake_immich(*, endpoint: str, shape: str, features: dict):
        class FakeImmich:
            def __init__(self, _config: Config) -> None:
                self.config_endpoint = endpoint
                self.search_shape = shape

            def __enter__(self):
                return self

            def __exit__(self, *_exc) -> None:
                pass

            def server_version(self) -> str:
                return "v4.0.1"

            def system_config(self) -> dict:
                return {
                    "machineLearning": {
                        "clip": {"modelName": "ViT-B-16-SigLIP2__webli"},
                        "facialRecognition": {"modelName": "buffalo_l", "minScore": 0.7, "maxDistance": 0.5},
                    }
                }

            def model_names(self, data=None) -> tuple[str, str]:
                return "ViT-B-16-SigLIP2__webli", "buffalo_l"

            def face_thresholds(self, data=None) -> tuple[float, float]:
                return 0.7, 0.5

            def server_features(self) -> dict:
                return features

            def iter_videos(self):
                return iter([{"id": "v1", "originalFileName": "clip.mp4"}])

            def people(self):
                return []

        return FakeImmich

    class FakeML:
        def __init__(self, _config: Config, _clip: str, _face: str) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc) -> None:
            pass

        def ping(self) -> bool:
            return True

        def embed_text(self, _text: str) -> np.ndarray:
            return unit(1)

        def embed_image(self, _jpeg: bytes) -> np.ndarray:
            return unit(1)

        def detect_faces(self, _jpeg: bytes) -> list:
            return []

    monkeypatch.setattr("immich_moments.cli.MLClient", FakeML)

    monkeypatch.setattr(
        "immich_moments.cli.ImmichClient",
        make_fake_immich(
            endpoint="/system-config",
            shape="flat",
            features={"smartSearch": True, "facialRecognition": False},
        ),
    )
    warned = runner.invoke(app, ["doctor"])
    assert warned.exit_code == 0, warned.output
    text = " ".join(warned.output.split())
    assert "/api/system-config" in text
    assert "adminConfig.read" in text
    assert "facialRecognition disabled" in text
    assert "deprecated flat /api/search/metadata" in text

    monkeypatch.setattr(
        "immich_moments.cli.ImmichClient",
        make_fake_immich(
            endpoint="/admin/config",
            shape="structured",
            features={"smartSearch": True, "facialRecognition": True},
        ),
    )
    clean = runner.invoke(app, ["doctor"])
    assert clean.exit_code == 0, clean.output
    clean_text = " ".join(clean.output.split())
    assert "Config API" not in clean_text
    assert "Server features" not in clean_text
    assert "Search API" not in clean_text
    assert "Face index" not in clean_text
    assert "ViT-B-16-SigLIP2__webli" in clean_text


def test_status_cli_offline_missing_and_populated_json_and_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    def unexpected(*_args, **_kwargs):
        pytest.fail("status must not contact Immich or ML")

    monkeypatch.setattr(cli_module, "_clients", unexpected)

    missing_text = runner.invoke(app, ["status"])
    assert missing_text.exit_code == 0
    assert "No local index at" in missing_text.output
    assert not (tmp_path / "data").exists()

    missing_json = runner.invoke(app, ["status", "--json"])
    assert missing_json.exit_code == 0
    assert json.loads(missing_json.output)["exists"] is False
    assert not (tmp_path / "data").exists()

    config = Config(data_dir=tmp_path / "data", max_failures=2)
    monkeypatch.setenv("IMMICH_MOMENTS_MAX_FAILURES", "2")
    config.ensure_dirs()
    with Store(config) as store:
        store.check_model("ViT-B-16-SigLIP2__webli", 8, reindex=False, face_model="buffalo_l")
        vectors = store.vectors()
        for aid, seed in (("gone", 1), ("keep", 2)):
            store.upsert_asset(
                aid,
                original_file_name=f"{aid}.mp4",
                file_created_at="2026-06-01T00:00:00Z",
                updated_at="2026-06-01T00:00:00Z",
            )
            store.replace_scenes(
                aid,
                [SceneRecord(0, 0.0, 5.0, vector=unit(seed))],
                vectors,
                indexed_at="2026-06-01T00:00:00Z",
            )
        store.prune_assets(["keep"])
        store.upsert_asset("retry", original_file_name="retry.mp4", file_created_at=None, updated_at=None)
        store.set_asset_status("retry", "failed", "transient")
        store.upsert_asset("exhausted", original_file_name="[bad].mp4", file_created_at=None, updated_at=None)
        store.set_asset_status("exhausted", "failed", "bad 1")
        store.set_asset_status("exhausted", "failed", "bad 2")
        for idx in range(10):
            aid = f"unavail_{idx:02d}"
            store.upsert_asset(aid, original_file_name=f"{aid}.mp4", file_created_at=None, updated_at=None)
            store.set_asset_status(aid, "unavailable", "404")

    as_json = runner.invoke(app, ["status", "--json"])
    assert as_json.exit_code == 0, as_json.output
    data = json.loads(as_json.output)
    assert data["exists"] is True
    assert data["clip_model"] == "ViT-B-16-SigLIP2__webli"
    assert data["vector_dim"] == 8
    assert data["face_model"] == "buffalo_l"
    assert data["assets"] == 13
    assert data["scenes"] == 1
    assert data["retryable_failed"] == 1
    assert data["exhausted_failed"] == 1
    assert data["failed"] == 2
    assert data["unavailable"] == 10
    assert data["pending_visual"] == 1
    assert data["reclaimable_rows"] == 1
    assert data["reclaimable_bytes"] == 32
    assert len(data["problems"]) == 10

    as_text = runner.invoke(app, ["status"])
    assert as_text.exit_code == 0, as_text.output
    text = " ".join(as_text.output.split())
    assert "ViT-B-16-SigLIP2__webli (8-dim)" in text
    assert "buffalo_l" in text
    assert "2 total (1 retryable, 1 exhausted)" in text
    assert "1 dead row(s)" in text
    assert "[bad].mp4" in text


def test_index_and_doctor_warn_when_face_model_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path, caplog
) -> None:
    config = Config(data_dir=tmp_path / "data")
    config.ensure_dirs()
    with Store(config) as store:
        store.check_model("ViT-B-32__openai", 8, reindex=False, face_model="antelopev2")

    stub_clients(monkeypatch)
    monkeypatch.setattr(StubClient, "embed_text", lambda _self, _text: unit(1), raising=False)
    monkeypatch.setattr(cli_module, "run_index", lambda *_args, **_kwargs: IndexReport())

    with caplog.at_level("WARNING", logger="immich_moments.cli"):
        indexed = runner.invoke(app, ["index"])
    assert indexed.exit_code == 0, indexed.output
    assert "antelopev2" in caplog.text and "buffalo_l" in caplog.text
    with Store(config, read_only=True) as store:
        assert store.get_state("face_model") == "antelopev2"

    monkeypatch.setattr("immich_moments.cli.ffprobe_path", lambda: "/usr/bin/ffprobe")
    monkeypatch.setattr("immich_moments.cli.ffmpeg_path", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr("immich_moments.cli.has_zscale", lambda: True)
    monkeypatch.setattr(
        "immich_moments.cli._probe_image", lambda _immich, _people, _video: (b"jpeg", "thumb", False)
    )

    class FakeImmich:
        def __init__(self, _config: Config) -> None:
            self.config_endpoint = "/admin/config"
            self.search_shape = "structured"

        def __enter__(self):
            return self

        def __exit__(self, *_exc) -> None:
            pass

        def server_version(self) -> str:
            return "v4.0.1"

        def system_config(self) -> dict:
            return {}

        def model_names(self, data=None) -> tuple[str, str]:
            return "ViT-B-32__openai", "buffalo_l"

        def face_thresholds(self, data=None) -> tuple[float, float]:
            return 0.7, 0.5

        def server_features(self) -> dict:
            return {}

        def iter_videos(self):
            return iter([])

        def people(self):
            return []

    class FakeML:
        def __init__(self, _config: Config, _clip: str, _face: str) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc) -> None:
            pass

        def ping(self) -> bool:
            return True

        def embed_text(self, _text: str) -> np.ndarray:
            return unit(1)

        def embed_image(self, _jpeg: bytes) -> np.ndarray:
            return unit(1)

        def detect_faces(self, _jpeg: bytes) -> list:
            return []

    monkeypatch.setattr("immich_moments.cli.ImmichClient", FakeImmich)
    monkeypatch.setattr("immich_moments.cli.MLClient", FakeML)

    diagnosed = runner.invoke(app, ["doctor"])
    assert diagnosed.exit_code == 0, diagnosed.output
    text = " ".join(diagnosed.output.split())
    assert "Face index" in text
    assert "antelopev2" in text
    assert "buffalo_l" in text
