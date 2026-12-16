"""WebVTT and SRT subtitle formatting."""

from __future__ import annotations

import pytest

from immich_moments.errors import ConfigError
from immich_moments.store import TranscriptRecord
from immich_moments.subtitles import format_srt, format_subtitles, format_vtt


def test_empty_transcript_still_produces_valid_vtt_header_and_empty_srt() -> None:
    assert format_vtt([]) == "WEBVTT\n\n"
    assert format_srt([]) == ""


def test_vtt_formats_timestamps_clamps_negatives_and_enforces_positive_duration() -> None:
    segments = [
        TranscriptRecord(-2.5, -1.0, "before zero"),
        TranscriptRecord(5.0, 5.0, "zero duration"),
        TranscriptRecord(3723.456, 3725.0, "over an hour"),
    ]
    vtt = format_vtt(segments)
    assert vtt == (
        "WEBVTT\n\n"
        "00:00:00.000 --> 00:00:00.001\n"
        "before zero\n\n"
        "00:00:05.000 --> 00:00:05.001\n"
        "zero duration\n\n"
        "01:02:03.456 --> 01:02:05.000\n"
        "over an hour\n\n"
    )


def test_vtt_escapes_html_neutralizes_arrows_and_normalizes_newlines() -> None:
    segments = [
        {"start_seconds": 1.0, "end_seconds": 3.5, "text": "Tom & Jerry\r\n\r\n<script> --> alert\r"},
        {"start_seconds": 4.0, "end_seconds": 5.0, "text": "   \n\n  "},
    ]
    vtt = format_vtt(segments)
    assert vtt == (
        "WEBVTT\n\n00:00:01.000 --> 00:00:03.500\nTom &amp; Jerry\n&lt;script&gt; --&gt; alert\n\n"
    )


def test_srt_formats_numbered_cues_with_comma_milliseconds_and_plain_text() -> None:
    segments = [
        TranscriptRecord(1.25, 3.5, "Tom & Jerry\r\n\r\nsecond line"),
        TranscriptRecord(10.0, 12.0, "happy birthday"),
    ]
    srt = format_srt(segments)
    assert srt == (
        "1\n"
        "00:00:01,250 --> 00:00:03,500\n"
        "Tom & Jerry\n"
        "second line\n\n"
        "2\n"
        "00:00:10,000 --> 00:00:12,000\n"
        "happy birthday\n\n"
    )


def test_format_subtitles_dispatches_case_insensitively_and_rejects_unknown() -> None:
    segs = [TranscriptRecord(0.0, 1.0, "hello")]
    assert format_subtitles(segs, "VTT").startswith("WEBVTT\n\n")
    assert format_subtitles(segs, "srt").startswith("1\n00:00:00,000")
    with pytest.raises(ConfigError, match=r"vtt.*srt"):
        format_subtitles(segs, "ass")
