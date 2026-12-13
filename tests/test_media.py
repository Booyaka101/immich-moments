from __future__ import annotations

import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from immich_moments.errors import MediaError
from immich_moments.media import (
    MediaInfo,
    extract_audio,
    extract_frame,
    ffprobe_path,
    has_vaapi,
    probe,
)


def test_probe_reads_duration_size_and_audio(colour_video: Path) -> None:
    info = probe(colour_video)
    assert 17.0 < info.duration_seconds < 19.0
    assert (info.width, info.height) == (320, 240)
    assert (info.stored_width, info.stored_height) == (320, 240)
    assert info.fps == Fraction(10, 1)
    assert info.nb_frames is not None and 170 <= info.nb_frames <= 190
    assert info.has_audio is True
    assert info.rotation == 0


def test_probe_reports_a_missing_audio_track(silent_video: Path) -> None:
    assert probe(silent_video).has_audio is False


def test_rotation_is_read_from_the_display_matrix(rotated_video: Path) -> None:
    info = probe(rotated_video)
    assert info.rotation in (90, 270)
    assert (info.width, info.height) == (240, 320), "portrait after honouring the display matrix"
    assert (info.stored_width, info.stored_height) == (320, 240)


def test_probe_falls_back_to_duration_times_fps_when_nb_frames_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sample = tmp_path / "clip.mp4"
    sample.write_bytes(b"stub")
    payload = {
        "format": {"duration": "10.0"},
        "streams": [
            {
                "codec_type": "video",
                "width": 1920,
                "height": 1080,
                "r_frame_rate": "30000/1001",
            }
        ],
    }
    monkeypatch.setattr("immich_moments.media.ffprobe_path", lambda: "ffprobe")
    monkeypatch.setattr(
        "immich_moments.media._run",
        lambda *args, **kwargs: subprocess.CompletedProcess([], 0, stdout=json.dumps(payload).encode()),
    )

    info = probe(sample)
    assert info.fps == Fraction(30000, 1001)
    assert info.nb_frames == round(10.0 * 30000 / 1001)
    assert (info.stored_width, info.stored_height) == (1920, 1080)


def test_mediainfo_keeps_backwards_compatible_defaults() -> None:
    info = MediaInfo(duration_seconds=5.0, width=640, height=480, has_audio=True, is_hdr=False, rotation=0)
    assert info.fps is None
    assert info.nb_frames is None
    assert (info.stored_width, info.stored_height) == (0, 0)


def test_has_vaapi_requires_linux_device_and_ffmpeg_support(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    device = tmp_path / "renderD128"
    device.write_text("", encoding="utf-8")

    monkeypatch.setattr("immich_moments.media.ffmpeg_path", lambda: "ffmpeg")
    monkeypatch.setattr(sys, "platform", "win32")
    has_vaapi.cache_clear()
    assert has_vaapi(str(device)) is False

    monkeypatch.setattr(sys, "platform", "linux")
    has_vaapi.cache_clear()
    assert has_vaapi(str(tmp_path / "missing")) is False

    def fake_run(cmd, **_kwargs):
        if "-hwaccels" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="Hardware acceleration methods:\nvaapi\n")
        return subprocess.CompletedProcess(cmd, 0, stdout=" ... scale_vaapi V->V Scale\n")

    monkeypatch.setattr("immich_moments.media.subprocess.run", fake_run)
    has_vaapi.cache_clear()
    assert has_vaapi(str(device)) is True

    monkeypatch.setattr(
        "immich_moments.media.subprocess.run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, 0, stdout=""),
    )
    assert has_vaapi(str(device)) is True, "result should remain cached until cleared"

    has_vaapi.cache_clear()
    assert has_vaapi(str(device)) is False


def test_extract_frame_honours_rotation(rotated_video: Path) -> None:
    import io

    from PIL import Image

    info = probe(rotated_video)
    jpeg = extract_frame(rotated_video, 1.0, info)
    assert jpeg.startswith(b"\xff\xd8")
    assert Image.open(io.BytesIO(jpeg)).size == (240, 320)


def test_extract_audio_writes_16k_mono(colour_video: Path, tmp_path: Path) -> None:
    out = extract_audio(colour_video, tmp_path / "audio.flac")
    assert out.exists() and out.stat().st_size > 0
    stream = json.loads(
        subprocess.run(
            [
                ffprobe_path(),
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_streams",
                "-print_format",
                "json",
                str(out),
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )["streams"][0]
    assert stream["codec_name"] == "flac"
    assert stream["sample_rate"] == "16000"
    assert stream["channels"] == 1


def test_probe_rejects_a_file_that_is_not_media(tmp_path: Path) -> None:
    broken = tmp_path / "not-a-video.mp4"
    broken.write_bytes(b"this is not a video")
    with pytest.raises(MediaError) as caught:
        probe(broken)
    assert "not-a-video.mp4" in str(caught.value)
