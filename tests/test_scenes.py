from __future__ import annotations

import io
import logging
import subprocess
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from scenedetect.video_stream import SeekError

from immich_moments.media import MediaInfo, ffmpeg_path, probe
from immich_moments.scenes import _DownscaledPipeStream, detect_scenes

from conftest import COLOURS, SEGMENT_SECONDS


def cut(path: Path, **kwargs):
    info = probe(path)
    options = {"threshold": 27.0, "min_seconds": 1.5, "max_seconds": 0.0} | kwargs
    return detect_scenes(path, info, **options)


def test_three_colour_cards_become_three_scenes(colour_video: Path) -> None:
    scenes = cut(colour_video)
    assert len(scenes) == len(COLOURS)

    for index, scene in enumerate(scenes):
        assert scene.idx == index
        assert abs(scene.start_seconds - index * SEGMENT_SECONDS) < 0.5
    assert abs(scenes[-1].end_seconds - SEGMENT_SECONDS * len(COLOURS)) < 0.5


def test_scenes_are_contiguous_and_cover_the_file(colour_video: Path) -> None:
    scenes = cut(colour_video)
    assert scenes[0].start_seconds == 0.0
    for previous, following in pairwise(scenes):
        assert following.start_seconds == previous.end_seconds
    assert scenes[-1].end_seconds == probe(colour_video).duration_seconds


def test_a_clip_shorter_than_one_scene_is_a_single_scene(rotated_video: Path) -> None:
    scenes = cut(rotated_video, min_seconds=5.0)
    assert len(scenes) == 1
    assert scenes[0].start_seconds == 0.0
    assert scenes[0].end_seconds == probe(rotated_video).duration_seconds


def test_long_takes_are_split_into_chunks(colour_video: Path) -> None:
    """Home video is one long take; without this a single frame stands in for minutes."""
    scenes = cut(colour_video, max_seconds=2.0)
    assert len(scenes) == 9
    assert all(scene.end_seconds - scene.start_seconds <= 2.01 for scene in scenes)
    assert [scene.idx for scene in scenes] == list(range(9))
    assert abs(scenes[-1].end_seconds - probe(colour_video).duration_seconds) < 0.01


def test_mid_seconds_is_the_centre_of_the_scene(colour_video: Path) -> None:
    scene = cut(colour_video)[1]
    assert scene.mid_seconds == (scene.start_seconds + scene.end_seconds) / 2


def _bgr_to_nv12(bgr: np.ndarray) -> bytes:
    h, w = bgr.shape[:2]
    i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
    y = i420[:h, :]
    u = i420[h : h + h // 4, :].reshape(h // 2, w // 2)
    v = i420[h + h // 4 :, :].reshape(h // 2, w // 2)
    uv = np.empty((h // 2, w), dtype=np.uint8)
    uv[:, 0::2] = u
    uv[:, 1::2] = v
    return np.vstack([y, uv]).tobytes()


def _fake_popen(stdout_bytes: bytes, *, returncode: int = 0, stderr_bytes: bytes = b"") -> MagicMock:
    proc = MagicMock()
    proc.stdout = io.BytesIO(stdout_bytes)
    proc.stderr = io.BytesIO(stderr_bytes)
    proc.returncode = returncode
    proc.poll.return_value = returncode
    proc.wait.return_value = returncode
    return proc


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_pipe_stream_decodes_nv12_and_rotates(
    rotation: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    w, h = 16, 12
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:6, :8] = (0, 0, 255)  # top-left: red
    frame[:6, 8:] = (0, 255, 0)  # top-right: green
    frame[6:, :8] = (255, 0, 0)  # bottom-left: blue
    frame[6:, 8:] = (255, 255, 255)  # bottom-right: white
    nv12 = _bgr_to_nv12(frame)

    popen_calls: list[list[str]] = []

    def fake_popen(cmd, **_kwargs):
        popen_calls.append(cmd)
        return _fake_popen(nv12 * 2)

    monkeypatch.setattr("immich_moments.scenes.ffmpeg_path", lambda: "ffmpeg")
    monkeypatch.setattr("immich_moments.scenes.subprocess.Popen", fake_popen)

    disp_w, disp_h = (h, w) if rotation in (90, 270) else (w, h)
    info = MediaInfo(
        duration_seconds=0.2,
        width=disp_w,
        height=disp_h,
        has_audio=False,
        is_hdr=False,
        rotation=rotation,
        fps=Fraction(10, 1),
        nb_frames=2,
        stored_width=w,
        stored_height=h,
    )
    stream = _DownscaledPipeStream(tmp_path / "clip.mp4", info, vaapi_device="/dev/dri/renderD128")
    try:
        assert stream.name == "clip"
        assert stream.is_seekable is False
        assert stream.frame_size == (disp_w, disp_h)
        assert stream.frame_rate == Fraction(10, 1)
        assert stream.aspect_ratio == 1.0
        assert stream.duration is not None and stream.duration.frame_num == 2
        assert stream.frame_number == 0
        assert stream.position.frame_num == 0
        assert stream.position_ms == 0.0

        decoded = stream.read()
        assert isinstance(decoded, np.ndarray)
        assert (decoded.shape[1], decoded.shape[0]) == (disp_w, disp_h)
        assert stream.frame_number == 1
        assert stream.position.frame_num == 0
        assert stream.position_ms == 0.0

        rot_map = {
            90: cv2.ROTATE_90_CLOCKWISE,
            180: cv2.ROTATE_180,
            270: cv2.ROTATE_90_COUNTERCLOCKWISE,
        }
        expected = cv2.rotate(frame, rot_map[rotation]) if rotation else frame
        # Verify NV12->BGR color fidelity and quadrant orientation (blue/red would swap under I420).
        for y in (2, disp_h - 3):
            for x in (2, disp_w - 3):
                assert np.allclose(decoded[y, x], expected[y, x], atol=25)

        assert stream.read(decode=False) is True
        assert stream.frame_number == 2
        assert stream.position.frame_num == 1
        assert stream.position_ms == pytest.approx(100.0)
        assert stream.read() is False

        with pytest.raises(SeekError):
            stream.seek(0)
        stream.reset()
        assert stream.frame_number == 0
        assert len(popen_calls) == 2
    finally:
        stream.close()


def test_pipe_stream_never_upscales_and_keeps_even_dimensions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commands: list[list[str]] = []

    def fake_popen(cmd, **_kwargs):
        commands.append(cmd)
        return _fake_popen(b"")

    monkeypatch.setattr("immich_moments.scenes.ffmpeg_path", lambda: "ffmpeg")
    monkeypatch.setattr("immich_moments.scenes.subprocess.Popen", fake_popen)

    small = MediaInfo(
        duration_seconds=1.0,
        width=640,
        height=360,
        has_audio=False,
        is_hdr=False,
        rotation=0,
        stored_width=640,
        stored_height=360,
    )
    _DownscaledPipeStream(tmp_path / "small.mp4", small, detect_width=1280).close()
    assert "scale_vaapi=w=640:h=360,hwdownload" in commands[-1]

    large = MediaInfo(
        duration_seconds=1.0,
        width=1080,
        height=1920,
        has_audio=False,
        is_hdr=False,
        rotation=90,
        stored_width=1920,
        stored_height=1080,
    )
    _DownscaledPipeStream(tmp_path / "large.mp4", large, detect_width=1281).close()
    assert "scale_vaapi=w=1280:h=720,hwdownload" in commands[-1]
    assert "-noautorotate" in commands[-1]
    assert "-hwaccel_output_format" in commands[-1]

    _DownscaledPipeStream(tmp_path / "uncapped.mp4", large, detect_width=0).close()
    assert "scale_vaapi=w=1920:h=1080,hwdownload" in commands[-1]


def test_pipe_stream_close_terminates_and_waits(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    proc = MagicMock()
    proc.stdout = MagicMock()
    proc.stderr = MagicMock()
    proc.stderr.read.return_value = b""
    proc.poll.return_value = None
    proc.wait.side_effect = [subprocess.TimeoutExpired("ffmpeg", 5), 0]

    monkeypatch.setattr("immich_moments.scenes.ffmpeg_path", lambda: "ffmpeg")
    monkeypatch.setattr("immich_moments.scenes.subprocess.Popen", lambda *_a, **_kw: proc)

    info = MediaInfo(
        duration_seconds=1.0,
        width=320,
        height=240,
        has_audio=False,
        is_hdr=False,
        rotation=0,
        stored_width=320,
        stored_height=240,
    )
    stream = _DownscaledPipeStream(tmp_path / "clip.mp4", info)
    stream.close()

    proc.terminate.assert_called_once()
    proc.kill.assert_called_once()
    proc.stdout.close.assert_called_once()
    proc.stderr.close.assert_called_once()
    assert proc.wait.call_count >= 2


def test_detect_scenes_vaapi_pipe_finds_real_cuts(
    colour_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    info = probe(colour_video)
    raw_nv12 = subprocess.run(
        [
            ffmpeg_path(),
            "-v",
            "error",
            "-i",
            str(colour_video),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "nv12",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout

    monkeypatch.setattr("immich_moments.scenes.subprocess.Popen", lambda *_a, **_kw: _fake_popen(raw_nv12))
    scenes = detect_scenes(colour_video, info, threshold=27.0, min_seconds=1.5, hwaccel="vaapi")
    assert len(scenes) == len(COLOURS)


def test_detect_scenes_truncated_vaapi_stream_falls_back_to_opencv(
    colour_video: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    info = probe(colour_video)
    assert info.nb_frames is not None
    # Feed only 50% of frames (< 98% threshold).
    half_frames = info.nb_frames // 2
    frame_bytes = info.stored_width * info.stored_height * 3 // 2
    truncated = b"\x80" * (frame_bytes * half_frames)

    monkeypatch.setattr(
        "immich_moments.scenes.subprocess.Popen",
        lambda *_a, **_kw: _fake_popen(truncated, returncode=0, stderr_bytes=b"truncated hw stream\n"),
    )
    with caplog.at_level(logging.WARNING, logger="immich_moments.scenes"):
        scenes = detect_scenes(colour_video, info, threshold=27.0, min_seconds=1.5, hwaccel="vaapi")

    assert len(scenes) == len(COLOURS)
    assert "truncated hw stream" in caplog.text


def test_detect_scenes_subprocess_error_falls_back_to_opencv(
    colour_video: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    info = probe(colour_video)

    def fail_popen(*_a, **_kw):
        raise subprocess.SubprocessError("vaapi device busy")

    monkeypatch.setattr("immich_moments.scenes.subprocess.Popen", fail_popen)
    with caplog.at_level(logging.WARNING, logger="immich_moments.scenes"):
        scenes = detect_scenes(colour_video, info, threshold=27.0, min_seconds=1.5, hwaccel="vaapi")

    assert len(scenes) == len(COLOURS)
    assert "vaapi device busy" in caplog.text


def test_detect_scenes_auto_skips_vaapi_when_unavailable(
    colour_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    info = probe(colour_video)
    monkeypatch.setattr("immich_moments.scenes.has_vaapi", lambda _dev: False)
    monkeypatch.setattr(
        "immich_moments.scenes._vaapi_cuts",
        lambda *_a, **_kw: pytest.fail("VAAPI should not run when has_vaapi is False"),
    )
    scenes = detect_scenes(colour_video, info, threshold=27.0, min_seconds=1.5, hwaccel="auto")
    assert len(scenes) == len(COLOURS)
