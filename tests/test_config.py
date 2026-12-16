"""Configuration precedence: defaults, then TOML, then environment, then CLI flags."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from immich_moments.config import DEFAULT_ML_URL, Config, load_config, parse_shard
from immich_moments.errors import ConfigError


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Nothing in the developer's own shell may leak into these assertions."""
    for name in list(os.environ):
        if name.startswith("IMMICH") or name == "DATA_DIR":
            monkeypatch.delenv(name, raising=False)
    # The data dir is searched for immich-moments.toml, so without this the developer's own
    # config decides whether the defaults below hold.
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.chdir(tmp_path)


def test_defaults_without_anything_set() -> None:
    config = load_config()
    assert config.immich_url == ""
    assert config.ml_url == DEFAULT_ML_URL
    assert config.visual_weight == 0.65
    assert config.port == 8099
    assert config.scene_hwaccel == "none"
    assert config.vaapi_device == "/dev/dri/renderD128"
    assert config.scene_detect_width == 1280


def test_environment_beats_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "immich-moments.toml"
    path.write_text(
        '[immich_moments]\nimmich_url = "http://from-file:2283"\nvisual_weight = 0.9\nport = 9000\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("IMMICH_URL", "http://from-env:2283")
    monkeypatch.setenv("IMMICH_MOMENTS_PORT", "9100")

    config = load_config(path)

    assert config.immich_url == "http://from-env:2283"
    assert config.port == 9100
    assert config.visual_weight == 0.9  # untouched by the environment, so the file still wins


def test_cli_overrides_beat_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMMICH_URL", "http://from-env:2283")
    config = load_config(overrides={"immich_url": "http://from-flag:2283", "port": None})
    assert config.immich_url == "http://from-flag:2283"
    assert config.port == 8099  # a None override means "not given", not "reset to default"


def test_a_config_file_is_found_in_the_working_directory(tmp_path: Path) -> None:
    (tmp_path / "immich-moments.toml").write_text(
        '[immich_moments]\nimmich_url = "http://cwd:2283"\n', encoding="utf-8"
    )
    assert load_config().immich_url == "http://cwd:2283"


def test_a_bare_table_without_the_section_header_also_works(tmp_path: Path) -> None:
    path = tmp_path / "bare.toml"
    path.write_text('immich_url = "http://bare:2283"\n', encoding="utf-8")
    assert load_config(path).immich_url == "http://bare:2283"


def test_an_unknown_option_is_named_not_ignored(tmp_path: Path) -> None:
    path = tmp_path / "typo.toml"
    path.write_text('[immich_moments]\nvisual_wieght = 0.5\nimmich_urll = "x"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown option\\(s\\) immich_urll, visual_wieght"):
        load_config(path)


def test_a_renamed_option_says_what_it_became(tmp_path: Path) -> None:
    """Left as an unknown option it would read as a typo, and left out it would go on doing nothing."""
    path = tmp_path / "old.toml"
    path.write_text("[immich_moments]\nlabel_min_similarity = 0.22\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="label_min_similarity is now label_min_zscore"):
        load_config(path)


def test_the_renamed_environment_variable_is_refused_not_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("IMMICH_MOMENTS_LABEL_MIN_SIMILARITY", "0.22")
    with pytest.raises(ConfigError, match="IMMICH_MOMENTS_LABEL_MIN_ZSCORE"):
        load_config()


def test_broken_toml_names_the_file(tmp_path: Path) -> None:
    path = tmp_path / "broken.toml"
    path.write_text("[immich_moments\nimmich_url = ", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"broken.toml"):
        load_config(path)


def test_a_missing_explicit_config_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="config file not found"):
        load_config(tmp_path / "nope.toml")


def test_a_missing_env_pointed_config_file_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IMMICH_MOMENTS_CONFIG", str(tmp_path / "nope.toml"))
    with pytest.raises(ConfigError, match="IMMICH_MOMENTS_CONFIG"):
        load_config()


def test_a_non_numeric_value_is_rejected_with_the_option_name(tmp_path: Path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text('[immich_moments]\nport = "eight thousand"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="port: expected int"):
        load_config(path)


def test_visual_weight_must_be_a_fraction(tmp_path: Path) -> None:
    path = tmp_path / "weight.toml"
    path.write_text("[immich_moments]\nvisual_weight = 1.5\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="visual_weight must be between 0 and 1"):
        load_config(path)


@pytest.mark.parametrize(
    "name",
    ["request_timeout", "download_timeout", "max_scene_seconds", "face_max_distance", "label_min_zscore"],
)
@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_nonfinite_config_numbers_are_rejected(name: str, value: str, monkeypatch) -> None:
    monkeypatch.setenv("IMMICH_MOMENTS_" + name.upper(), value)
    with pytest.raises(ConfigError, match=name):
        load_config()


@pytest.mark.parametrize(
    "name,value",
    [
        ("max_retries", 0),
        ("whisper_beam_size", 0),
        ("port", 0),
        ("port", 65536),
        ("request_timeout", 0),
        ("download_timeout", -1),
        ("max_scene_seconds", -1),
        ("face_min_score", 1.1),
        ("face_max_distance", 2.1),
    ],
)
def test_out_of_range_config_numbers_are_rejected(name: str, value: float) -> None:
    with pytest.raises(ConfigError, match=name):
        load_config(overrides={name: value})


def test_zero_scene_subdivision_and_no_throttle_are_valid() -> None:
    config = load_config(overrides={"max_scene_seconds": 0, "min_request_interval": 0})
    assert config.max_scene_seconds == 0
    assert config.min_request_interval == 0


def test_data_dir_expands_and_drives_every_derived_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_DIR", "~/moments-data")
    config = load_config()
    assert config.data_dir == Path.home() / "moments-data"
    assert config.db_path == config.data_dir / "moments.sqlite3"
    assert config.vectors_path == config.data_dir / "vectors.f32"
    assert config.thumbs_dir == config.data_dir / "thumbs"
    assert config.audio_dir == config.data_dir / "audio"


def test_an_empty_environment_variable_is_treated_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMMICH_URL", "")
    assert load_config().immich_url == ""


def test_api_base_tolerates_a_trailing_slash() -> None:
    assert Config(immich_url="http://host:2283/").api_base == "http://host:2283/api"


def test_the_browser_link_falls_back_to_the_api_url() -> None:
    assert Config(immich_url="http://host:2283/").browser_url == "http://host:2283"


def test_a_public_url_overrides_the_api_url_for_links() -> None:
    """Beside Immich in compose the API is a service name and the link has to be the real one."""
    config = Config(immich_url="http://immich-server:2283", immich_public_url="http://nas:2283/")
    assert config.browser_url == "http://nas:2283"
    assert config.api_base == "http://immich-server:2283/api"


@pytest.mark.parametrize(
    ("url", "internal"),
    [
        ("http://immich-server:2283", True),
        ("http://immich_server:2283", True),
        ("http://localhost:2283", False),
        ("http://192.168.1.4:2283", False),
        ("http://photos.example.com", False),
        ("", False),
    ],
)
def test_a_link_only_the_container_network_can_follow_is_recognised(url: str, internal: bool) -> None:
    """A dead "Open in Immich" is the whole compose setup the README recommends."""
    assert Config(immich_url=url).browser_url_is_internal is internal


def test_missing_credentials_say_what_to_set() -> None:
    with pytest.raises(ConfigError, match="IMMICH_URL is not set"):
        Config().require_credentials()
    with pytest.raises(ConfigError, match="IMMICH_API_KEY is not set"):
        Config(immich_url="http://host:2283").require_credentials()


def test_ensure_dirs_reports_the_directory_it_could_not_create(tmp_path: Path) -> None:
    blocker = tmp_path / "data"
    blocker.write_text("not a directory", encoding="utf-8")
    with pytest.raises(ConfigError, match="cannot create"):
        Config(data_dir=blocker).ensure_dirs()


@pytest.mark.parametrize("mode", ["none", "vaapi", "auto"])
def test_scene_hwaccel_accepts_valid_modes(mode: str) -> None:
    config = load_config(overrides={"scene_hwaccel": mode, "scene_detect_width": 0})
    assert config.scene_hwaccel == mode
    assert config.scene_detect_width == 0


def test_scene_hwaccel_rejects_unknown_mode_and_empty_vaapi_device() -> None:
    with pytest.raises(ConfigError, match="scene_hwaccel"):
        load_config(overrides={"scene_hwaccel": "cuda"})
    with pytest.raises(ConfigError, match="vaapi_device"):
        load_config(overrides={"scene_hwaccel": "vaapi", "vaapi_device": "   "})
    with pytest.raises(ConfigError, match="scene_detect_width"):
        load_config(overrides={"scene_detect_width": -1})
    assert load_config(overrides={"scene_hwaccel": "auto", "vaapi_device": ""}).vaapi_device == ""


def test_index_workers_and_shard_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMMICH_MOMENTS_INDEX_WORKERS", "4")
    monkeypatch.setenv("IMMICH_MOMENTS_SHARD", "1/4")
    config = load_config()
    assert config.index_workers == 4
    assert config.shard == "1/4"


def test_parse_shard_accepts_empty_and_valid_specs() -> None:
    assert parse_shard("") is None
    assert parse_shard("   ") is None
    assert parse_shard("0/1") == (0, 1)
    assert parse_shard("2/4") == (2, 4)


@pytest.mark.parametrize("bad", ["0", "1/2/3", "a/2", "1/b", "-1/4", "4/4", "5/4", "0/0", "0/-1"])
def test_parse_shard_rejects_invalid_specs(bad: str) -> None:
    with pytest.raises(ConfigError, match="shard"):
        parse_shard(bad)


@pytest.mark.parametrize(
    ("name", "value"), [("index_workers", 0), ("index_workers", -2), ("shard", "2/2"), ("max_failures", -1)]
)
def test_invalid_indexing_config_values_are_rejected(name: str, value: object) -> None:
    with pytest.raises(ConfigError, match=name):
        load_config(overrides={name: value})


def test_max_failures_zero_disables_retry_cap() -> None:
    config = load_config(overrides={"max_failures": 0})
    assert config.max_failures == 0
