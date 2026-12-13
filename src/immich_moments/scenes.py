"""Scene segmentation with PySceneDetect's ContentDetector."""

from __future__ import annotations

import contextlib
import logging
import math
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
from scenedetect import ContentDetector, FrameTimecode, SceneManager, open_video
from scenedetect.video_stream import SeekError, VideoOpenFailure, VideoStream

from .errors import MediaError
from .media import MediaInfo, ffmpeg_path, has_vaapi

log = logging.getLogger(__name__)

_ROTATIONS = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


@dataclass(slots=True)
class Scene:
    idx: int
    start_seconds: float
    end_seconds: float

    @property
    def mid_seconds(self) -> float:
        return (self.start_seconds + self.end_seconds) / 2.0


def _read_exact(stream, size: int) -> bytes | None:
    chunk = stream.read(size)
    if not chunk:
        return None
    if len(chunk) == size:
        return chunk
    buf = bytearray(chunk)
    while len(buf) < size:
        more = stream.read(size - len(buf))
        if not more:
            raise ValueError(f"truncated NV12 frame ({len(buf)}/{size} bytes)")
        buf.extend(more)
    return bytes(buf)


class _DownscaledPipeStream(VideoStream):
    """Stream downscaled NV12 frames from an ffmpeg VAAPI decode pipeline."""

    BACKEND_NAME = "ffmpeg_vaapi"

    def __init__(
        self,
        path: Path,
        info: MediaInfo,
        *,
        vaapi_device: str = "/dev/dri/renderD128",
        detect_width: int = 1280,
    ) -> None:
        stored_w = info.stored_width or info.width
        stored_h = info.stored_height or info.height
        if stored_w <= 0 or stored_h <= 0:
            raise ValueError(f"invalid video dimensions {stored_w}x{stored_h} for {path.name}")

        raw_w = min(detect_width, stored_w) if detect_width > 0 else stored_w
        pipe_w = max(raw_w & ~1, 2)
        pipe_h = max(round(stored_h * pipe_w / stored_w / 2) * 2, 2)

        self._path = path
        self._info = info
        self._vaapi_device = vaapi_device
        self._pipe_w = pipe_w
        self._pipe_h = pipe_h
        self._frame_bytes = pipe_w * pipe_h * 3 // 2
        self._rotation = info.rotation
        self._display_size = (pipe_h, pipe_w) if info.rotation in (90, 270) else (pipe_w, pipe_h)
        self._frame_rate = info.fps if info.fps is not None and info.fps > 0 else Fraction(30, 1)
        self._frame_number = 0
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_text = ""
        self.returncode: int | None = None
        self._open()

    def _open(self) -> None:
        cmd = [
            ffmpeg_path(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-hwaccel",
            "vaapi",
            "-hwaccel_device",
            self._vaapi_device,
            "-hwaccel_output_format",
            "vaapi",
            "-noautorotate",
            "-i",
            str(self._path),
            "-vf",
            f"scale_vaapi=w={self._pipe_w}:h={self._pipe_h},hwdownload",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "nv12",
            "-",
        ]
        self._proc = subprocess.Popen(  # noqa: S603
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )

    @property
    def path(self) -> str:
        return str(self._path)

    @property
    def name(self) -> str:
        return self._path.stem

    @property
    def is_seekable(self) -> bool:
        return False

    @property
    def frame_rate(self) -> Fraction:
        return self._frame_rate

    @property
    def duration(self) -> FrameTimecode | None:
        if self._info.nb_frames is not None and self._info.nb_frames > 0:
            return self.base_timecode + self._info.nb_frames
        if self._info.duration_seconds > 0:
            return FrameTimecode(timecode=self._info.duration_seconds, fps=self._frame_rate)
        return None

    @property
    def frame_size(self) -> tuple[int, int]:
        return self._display_size

    @property
    def aspect_ratio(self) -> float:
        return 1.0

    @property
    def frame_number(self) -> int:
        return self._frame_number

    @property
    def position(self) -> FrameTimecode:
        if self._frame_number <= 1:
            return self.base_timecode
        return self.base_timecode + (self._frame_number - 1)

    @property
    def position_ms(self) -> float:
        return max(self._frame_number - 1, 0) * 1000.0 / float(self._frame_rate)

    @property
    def base_timecode(self) -> FrameTimecode:
        return FrameTimecode(timecode=0, fps=self._frame_rate)

    @property
    def stderr_tail(self) -> str:
        lines = self._stderr_text.strip().splitlines()
        return lines[-1] if lines else ""

    def read(self, decode: bool = True) -> np.ndarray | bool:
        if self._proc is None or self._proc.stdout is None:
            return False
        raw = _read_exact(self._proc.stdout, self._frame_bytes)
        if raw is None:
            self._finish_eof()
            return False
        self._frame_number += 1
        if not decode:
            return True
        yuv = np.frombuffer(raw, dtype=np.uint8).reshape((self._pipe_h * 3 // 2, self._pipe_w))
        bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV12)
        rot = _ROTATIONS.get(self._rotation)
        if rot is not None:
            bgr = cv2.rotate(bgr, rot)
        return bgr

    def reset(self) -> None:
        self.close()
        self._frame_number = 0
        self._stderr_text = ""
        self.returncode = None
        self._open()

    def seek(self, target) -> None:
        raise SeekError("VAAPI pipe stream is not seekable")

    def _finish_eof(self) -> None:
        proc = self._proc
        if proc is None:
            return
        self._proc = None
        try:
            if proc.stdout is not None:
                with contextlib.suppress(OSError, ValueError):
                    proc.stdout.close()
            if proc.stderr is not None:
                try:
                    self._stderr_text = proc.stderr.read().decode("utf-8", "replace")
                except (OSError, ValueError):
                    pass
                finally:
                    with contextlib.suppress(OSError, ValueError):
                        proc.stderr.close()
        finally:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            self.returncode = proc.returncode

    def close(self) -> None:
        proc = self._proc
        if proc is None:
            return
        self._proc = None
        try:
            if proc.stdout is not None:
                with contextlib.suppress(OSError, ValueError):
                    proc.stdout.close()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
            if proc.stderr is not None:
                try:
                    if not self._stderr_text:
                        self._stderr_text = proc.stderr.read().decode("utf-8", "replace")
                except (OSError, ValueError):
                    pass
                finally:
                    with contextlib.suppress(OSError, ValueError):
                        proc.stderr.close()
        finally:
            proc.wait()
            self.returncode = proc.returncode


def detect_scenes(
    path: Path,
    info: MediaInfo,
    *,
    threshold: float,
    min_seconds: float,
    max_seconds: float = 0.0,
    hwaccel: str = "none",
    vaapi_device: str = "/dev/dri/renderD128",
    detect_width: int = 1280,
) -> list[Scene]:
    """Cut points for one video.

    A clip too short to contain a cut, or one the detector finds nothing in, comes back as a
    single scene spanning the whole file rather than as an empty list. Home video is full of
    long unbroken takes, so with `max_seconds` any shot longer than that is split into equal
    chunks; one frame cannot stand in for five minutes of footage.
    """
    duration = info.duration_seconds
    if duration <= min_seconds * 2:
        return [Scene(0, 0.0, duration)]

    use_vaapi = hwaccel == "vaapi" or (hwaccel == "auto" and has_vaapi(vaapi_device))
    if use_vaapi:
        try:
            boundaries = _vaapi_cuts(
                path,
                info,
                threshold=threshold,
                min_seconds=min_seconds,
                vaapi_device=vaapi_device,
                detect_width=detect_width,
            )
        except (OSError, subprocess.SubprocessError, ValueError, MediaError) as exc:
            log.warning("VAAPI scene decode failed for %s (%s); falling back to CPU", path.name, exc)
            boundaries = _content_cuts(path, threshold=threshold, min_seconds=min_seconds)
    else:
        boundaries = _content_cuts(path, threshold=threshold, min_seconds=min_seconds)

    spans = [(start, min(end, duration)) for start, end in boundaries if start < duration]
    if not spans:
        spans = [(0.0, duration)]
    spans[-1] = (spans[-1][0], duration)
    return _numbered(_subdivide(spans, max_seconds))


def _subdivide(spans: list[tuple[float, float]], max_seconds: float) -> list[tuple[float, float]]:
    if max_seconds <= 0:
        return spans
    out: list[tuple[float, float]] = []
    for start, end in spans:
        length = end - start
        parts = max(math.ceil(length / max_seconds), 1)
        step = length / parts
        out.extend((start + i * step, start + (i + 1) * step) for i in range(parts - 1))
        out.append((start + (parts - 1) * step, end))
    return out


def _numbered(spans: list[tuple[float, float]]) -> list[Scene]:
    return [Scene(idx, start, end) for idx, (start, end) in enumerate(spans)]


def _run_scene_manager(
    video: VideoStream, *, threshold: float, min_seconds: float
) -> tuple[list[tuple[float, float]], int]:
    # Importing scenedetect pins its own logger to INFO, so without this every cut it finds
    # is printed through our root handler whether or not the user asked for logging.
    logging.getLogger("pyscenedetect").setLevel(logging.getLogger().getEffectiveLevel())

    fps = float(video.frame_rate) or 30.0
    manager = SceneManager()
    manager.add_detector(ContentDetector(threshold=threshold, min_scene_len=max(int(min_seconds * fps), 1)))
    processed = manager.detect_scenes(video, show_progress=False)
    cuts = [(start.seconds, end.seconds) for start, end in manager.get_scene_list()]
    return cuts, processed


def _vaapi_cuts(
    path: Path,
    info: MediaInfo,
    *,
    threshold: float,
    min_seconds: float,
    vaapi_device: str,
    detect_width: int,
) -> list[tuple[float, float]]:
    stream = _DownscaledPipeStream(
        path,
        info,
        vaapi_device=vaapi_device,
        detect_width=detect_width,
    )
    try:
        cuts, processed = _run_scene_manager(stream, threshold=threshold, min_seconds=min_seconds)
    except (OSError, subprocess.SubprocessError, ValueError, MediaError):
        stream.close()
        if stream.stderr_tail:
            log.warning("ffmpeg VAAPI stderr for %s: %s", path.name, stream.stderr_tail)
        raise
    finally:
        stream.close()

    if stream.returncode not in (None, 0):
        tail = stream.stderr_tail
        detail = f": {tail}" if tail else f" (exit {stream.returncode})"
        raise MediaError(f"ffmpeg VAAPI decode failed{detail}")
    if processed == 0:
        tail = stream.stderr_tail
        detail = f": {tail}" if tail else ""
        raise MediaError(f"ffmpeg VAAPI decode produced 0 frames{detail}")
    expected_frames = info.nb_frames
    if expected_frames and processed < expected_frames * 0.98:
        tail = stream.stderr_tail
        detail = f" ({tail})" if tail else ""
        raise MediaError(f"ffmpeg VAAPI decode truncated: {processed}/{expected_frames} frames{detail}")
    return cuts


def _content_cuts(path: Path, *, threshold: float, min_seconds: float) -> list[tuple[float, float]]:
    try:
        video = open_video(str(path))
    except VideoOpenFailure as exc:
        raise MediaError(f"PySceneDetect could not open {path.name}: {exc}") from exc

    cuts, _ = _run_scene_manager(video, threshold=threshold, min_seconds=min_seconds)
    return cuts
