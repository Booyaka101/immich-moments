"""WebVTT and SRT subtitle formatting from indexed transcript segments."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from .errors import ConfigError

_MULTI_NEWLINE = re.compile(r"\n{2,}")


def format_vtt(segments: Sequence[object]) -> str:
    """Render transcript segments as a valid WebVTT document."""
    cues = _render_cues(segments, sep=".", escape_html=True, numbered=False)
    if not cues:
        return "WEBVTT\n\n"
    return "WEBVTT\n\n" + "".join(cues)


def format_srt(segments: Sequence[object]) -> str:
    """Render transcript segments as a SubRip (SRT) document."""
    return "".join(_render_cues(segments, sep=",", escape_html=False, numbered=True))


def format_subtitles(segments: Sequence[object], fmt: str = "vtt") -> str:
    """Format transcript segments in the requested subtitle format (`vtt` or `srt`)."""
    choice = fmt.strip().lower()
    if choice == "vtt":
        return format_vtt(segments)
    if choice == "srt":
        return format_srt(segments)
    raise ConfigError(f"subtitle format must be 'vtt' or 'srt', not {fmt!r}")


def _render_cues(
    segments: Sequence[object],
    *,
    sep: str,
    escape_html: bool,
    numbered: bool,
) -> list[str]:
    cues: list[str] = []
    index = 0
    for segment in segments:
        raw_start, raw_end, raw_text = _segment_fields(segment)
        text = _clean_cue_text(raw_text, escape_html=escape_html)
        if not text:
            continue
        start = max(float(raw_start), 0.0)
        end = max(float(raw_end), start + 0.001)
        start_ms = round(start * 1000)
        end_ms = max(round(end * 1000), start_ms + 1)
        timing = f"{_format_ms(start_ms, sep)} --> {_format_ms(end_ms, sep)}"
        index += 1
        prefix = f"{index}\n" if numbered else ""
        cues.append(f"{prefix}{timing}\n{text}\n\n")
    return cues


def _segment_fields(segment: object) -> tuple[float, float, str]:
    if isinstance(segment, Mapping):
        return float(segment["start_seconds"]), float(segment["end_seconds"]), str(segment["text"])
    try:
        return float(segment["start_seconds"]), float(segment["end_seconds"]), str(segment["text"])  # type: ignore[index]
    except TypeError:
        return (
            float(segment.start_seconds),  # type: ignore[attr-defined]
            float(segment.end_seconds),  # type: ignore[attr-defined]
            str(segment.text),  # type: ignore[attr-defined]
        )


def _clean_cue_text(text: str, *, escape_html: bool) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    collapsed = _MULTI_NEWLINE.sub("\n", normalized).strip()
    if not collapsed:
        return ""
    if escape_html:
        return collapsed.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return collapsed


def _format_ms(total_ms: int, sep: str) -> str:
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}{sep}{millis:03d}"
