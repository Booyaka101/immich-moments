"""Configuration, read from a TOML file and overridden by the environment."""

from __future__ import annotations

import ipaddress
import math
import os
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from urllib.parse import urlparse

from .errors import ConfigError

DEFAULT_ML_URL = "http://localhost:3003"
DEFAULT_DATA_DIR = Path.home() / ".local" / "share" / "immich-moments"
CONFIG_FILENAME = "immich-moments.toml"

_BOOL_TRUE = {"1", "true", "yes", "on"}
_BOOL_FALSE = {"0", "false", "no", "off"}

# Options that used to exist under another name. Dropping them quietly would leave the old
# setting in place doing nothing, which is exactly how the label floor went wrong.
RENAMED = {
    "label_min_similarity": (
        "label_min_zscore",
        "the label floor is now how many standard deviations the winning label sits above the "
        "rest of the vocabulary, because a raw cosine means different things to different CLIP "
        "models. The default 2.3 reproduces what 0.22 did under ViT-B-32__openai",
    ),
}


@dataclass(slots=True)
class Config:
    immich_url: str = ""
    immich_public_url: str = ""
    immich_api_key: str = ""
    ml_url: str = DEFAULT_ML_URL
    data_dir: Path = DEFAULT_DATA_DIR

    # scene segmentation
    scene_threshold: float = 27.0
    min_scene_seconds: float = 1.5
    max_scene_seconds: float = 20.0
    scene_hwaccel: str = "none"
    vaapi_device: str = "/dev/dri/renderD128"
    scene_detect_width: int = 1280

    # faces
    face_min_score: float = 0.7
    face_max_distance: float = 0.5

    # speech
    whisper_model: str = "small"
    whisper_device: str = "auto"
    whisper_compute_type: str = "default"
    whisper_language: str = ""
    whisper_beam_size: int = 5

    # search
    visual_weight: float = 0.65
    label_min_zscore: float = 2.3

    # transport
    request_timeout: float = 60.0
    download_timeout: float = 900.0
    max_retries: int = 5
    min_request_interval: float = 0.0

    # indexing
    index_workers: int = 1
    shard: str = ""
    max_failures: int = 3

    # server
    host: str = "127.0.0.1"
    port: int = 8099

    @property
    def db_path(self) -> Path:
        return self.data_dir / "moments.sqlite3"

    @property
    def vectors_path(self) -> Path:
        return self.data_dir / "vectors.f32"

    @property
    def thumbs_dir(self) -> Path:
        return self.data_dir / "thumbs"

    @property
    def audio_dir(self) -> Path:
        return self.data_dir / "audio"

    @property
    def api_base(self) -> str:
        return self.immich_url.rstrip("/") + "/api"

    @property
    def browser_url(self) -> str:
        """Where to send a browser, which beside Immich in compose is not where the API is."""
        return (self.immich_public_url or self.immich_url).rstrip("/")

    @property
    def browser_url_is_internal(self) -> bool:
        """True when the link would only resolve inside the container network."""
        host = urlparse(self.browser_url).hostname or ""
        if not host or host == "localhost" or "." in host or ":" in host:
            return False
        try:
            ipaddress.ip_address(host)
        except ValueError:
            return True
        return False

    def require_credentials(self) -> None:
        if not self.immich_url:
            raise ConfigError(
                "IMMICH_URL is not set. Point it at your Immich server, e.g. IMMICH_URL=http://localhost:2283"
            )
        if not self.immich_api_key:
            raise ConfigError(
                "IMMICH_API_KEY is not set. Create one in Immich under Account Settings -> API Keys."
            )

    def ensure_dirs(self) -> None:
        for directory in (self.data_dir, self.thumbs_dir, self.audio_dir):
            try:
                directory.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise ConfigError(f"cannot create {directory}: {exc}") from exc


def _coerce(name: str, raw: object, target: type):
    if target is Path:
        return Path(str(raw)).expanduser()
    if target is bool:
        if isinstance(raw, bool):
            return raw
        text = str(raw).strip().lower()
        if text in _BOOL_TRUE:
            return True
        if text in _BOOL_FALSE:
            return False
        raise ConfigError(f"{name}: expected a boolean, got {raw!r}")
    try:
        return target(raw)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name}: expected {target.__name__}, got {raw!r}") from exc


def _config_file(explicit: Path | None, data_dir: Path) -> Path | None:
    if explicit is not None:
        if not explicit.is_file():
            raise ConfigError(f"config file not found: {explicit}")
        return explicit
    from_env = os.environ.get("IMMICH_MOMENTS_CONFIG")
    if from_env:
        path = Path(from_env).expanduser()
        if not path.is_file():
            raise ConfigError(f"IMMICH_MOMENTS_CONFIG points at a missing file: {path}")
        return path
    for candidate in (Path.cwd() / CONFIG_FILENAME, data_dir / CONFIG_FILENAME):
        if candidate.is_file():
            return candidate
    return None


def load_config(config_path: Path | None = None, overrides: dict[str, object] | None = None) -> Config:
    """Build a Config from, in increasing precedence: defaults, TOML file, env, CLI overrides."""
    types = {f.name: f.type for f in fields(Config)}
    resolved: dict[str, object] = {}

    env_data_dir = os.environ.get("DATA_DIR")
    probe_dir = Path(env_data_dir).expanduser() if env_data_dir else DEFAULT_DATA_DIR
    path = _config_file(config_path, probe_dir)
    if path is not None:
        try:
            table = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise ConfigError(f"cannot read {path}: {exc}") from exc
        section = table.get("immich_moments", table)
        if not isinstance(section, dict):
            raise ConfigError(f"{path}: [immich_moments] must be a table")
        unknown = set(section) - set(types)
        for name in sorted(unknown & set(RENAMED)):
            new, why = RENAMED[name]
            raise ConfigError(f"{path}: {name} is now {new}, and {why}.")
        if unknown:
            raise ConfigError(f"{path}: unknown option(s) {', '.join(sorted(unknown))}")
        resolved.update(section)

    env_map = {
        "immich_url": "IMMICH_URL",
        "immich_public_url": "IMMICH_PUBLIC_URL",
        "immich_api_key": "IMMICH_API_KEY",
        "ml_url": "IMMICH_ML_URL",
        "data_dir": "DATA_DIR",
    }
    for name in types:
        var = env_map.get(name, "IMMICH_MOMENTS_" + name.upper())
        if var in os.environ and os.environ[var] != "":
            resolved[name] = os.environ[var]

    for name, (new, why) in RENAMED.items():
        var = "IMMICH_MOMENTS_" + name.upper()
        if os.environ.get(var):
            raise ConfigError(f"{var} is now IMMICH_MOMENTS_{new.upper()}, and {why}.")

    for name, value in (overrides or {}).items():
        if value is not None:
            resolved[name] = value

    kwargs = {name: _coerce(name, value, _unwrap(types[name])) for name, value in resolved.items()}
    config = Config(**kwargs)
    _validate(config)
    return config


def _validate(config: Config) -> None:
    for option in fields(Config):
        value = getattr(config, option.name)
        if _unwrap(option.type) is float and not math.isfinite(value):
            raise ConfigError(f"{option.name} must be finite, got {value}")
    for name in ("visual_weight", "face_min_score", "face_max_distance"):
        upper = 2 if name == "face_max_distance" else 1
        value = getattr(config, name)
        if not 0 <= value <= upper:
            raise ConfigError(f"{name} must be between 0 and {upper}, got {value}")
    for name in ("request_timeout", "download_timeout", "max_retries", "whisper_beam_size"):
        if getattr(config, name) <= 0:
            raise ConfigError(f"{name} must be greater than 0")
    for name in (
        "scene_threshold",
        "min_scene_seconds",
        "max_scene_seconds",
        "scene_detect_width",
        "label_min_zscore",
        "min_request_interval",
        "max_failures",
    ):
        if getattr(config, name) < 0:
            raise ConfigError(f"{name} must be non-negative")
    if config.scene_hwaccel not in {"none", "vaapi", "auto"}:
        raise ConfigError(
            f"scene_hwaccel must be one of 'none', 'vaapi', 'auto', got {config.scene_hwaccel!r}"
        )
    if config.scene_hwaccel == "vaapi" and not config.vaapi_device.strip():
        raise ConfigError("vaapi_device must be non-empty when scene_hwaccel is 'vaapi'")
    if not 1 <= config.port <= 65535:
        raise ConfigError(f"port must be between 1 and 65535, got {config.port}")
    if config.index_workers < 1:
        raise ConfigError(f"index_workers must be at least 1, got {config.index_workers}")
    parse_shard(config.shard)


def parse_shard(raw: str) -> tuple[int, int] | None:
    """Parse an ``INDEX/TOTAL`` shard spec (0-indexed), or None when empty."""
    text = raw.strip()
    if not text:
        return None
    parts = text.split("/")
    if len(parts) != 2:
        raise ConfigError(f"shard must be INDEX/TOTAL (0 <= INDEX < TOTAL), got {raw!r}")
    try:
        index = int(parts[0])
        total = int(parts[1])
    except ValueError as exc:
        raise ConfigError(f"shard must be INDEX/TOTAL (0 <= INDEX < TOTAL), got {raw!r}") from exc
    if total < 1 or not 0 <= index < total:
        raise ConfigError(f"shard must have 0 <= INDEX < TOTAL and TOTAL >= 1, got {raw!r}")
    return index, total


def _unwrap(annotation) -> type:
    """Dataclass field types arrive as strings under `from __future__ import annotations`."""
    if isinstance(annotation, str):
        return {"Path": Path, "float": float, "int": int, "bool": bool, "str": str}[annotation]
    return annotation
