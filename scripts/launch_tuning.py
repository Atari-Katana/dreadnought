"""Active tuning profile loader for Infernix Python launcher scripts."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
import pathlib
import tomllib


@dataclass(frozen=True)
class ScriptsTuning:
    probe_timeout_secs: int = 8
    webui_npm_timeout_secs: int = 180
    verify_help_timeout_secs: int = 10
    cargo_metadata_timeout_secs: int = 20
    build_redraw_interval_ms: int = 80
    stop_child_timeout_secs: float = 15.0
    http_ready_probe_timeout_secs: float = 0.4
    serve_ready_timeout_secs: float = 600.0
    launcher_ready_timeout_secs: float = 30.0
    tui_max_box_width: int = 96


def _resolve_profile_path() -> pathlib.Path | None:
    env_p = os.environ.get("INFERNIX_TUNING_PROFILE", "").strip()
    if env_p.lower() == "none":
        return None
    if env_p:
        return pathlib.Path(env_p).expanduser()
    home = os.environ.get("HOME", "").strip()
    if home:
        return pathlib.Path(home) / ".infernix-launcher" / "tuning.json"
    return None


def _clamp_int(data: dict[str, object], key: str, default: int, lo: int, hi: int) -> int:
    raw = data.get(key)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = int(raw)
        if lo <= val <= hi:
            return val
    return default


def _clamp_float(
    data: dict[str, object], key: str, default: float, lo: float, hi: float
) -> float:
    raw = data.get(key)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if math.isfinite(val) and lo <= val <= hi:
            return val
    return default


def load_scripts_tuning() -> ScriptsTuning:
    """Loads `scripts.*` settings from INFERNIX_TUNING_PROFILE or ~/.infernix-launcher/tuning.json."""
    path = _resolve_profile_path()
    if path is None or not path.is_file():
        return ScriptsTuning()
    suffix = path.suffix.lower()
    try:
        if suffix == ".toml":
            parsed = tomllib.loads(path.read_text(encoding="utf-8"))
        elif suffix == ".json":
            parsed = json.loads(path.read_text(encoding="utf-8"))
        else:
            return ScriptsTuning()
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        return ScriptsTuning()
    if not isinstance(parsed, dict):
        return ScriptsTuning()
    cfg = parsed.get("config") if isinstance(parsed.get("config"), dict) else parsed
    sec = cfg.get("scripts") if isinstance(cfg.get("scripts"), dict) else {}
    if not isinstance(sec, dict):
        return ScriptsTuning()
    return ScriptsTuning(
        probe_timeout_secs=_clamp_int(sec, "probe_timeout_secs", 8, 1, 120),
        webui_npm_timeout_secs=_clamp_int(sec, "webui_npm_timeout_secs", 180, 10, 1800),
        verify_help_timeout_secs=_clamp_int(sec, "verify_help_timeout_secs", 10, 1, 120),
        cargo_metadata_timeout_secs=_clamp_int(sec, "cargo_metadata_timeout_secs", 20, 2, 300),
        build_redraw_interval_ms=_clamp_int(sec, "build_redraw_interval_ms", 80, 16, 2000),
        stop_child_timeout_secs=_clamp_float(sec, "stop_child_timeout_secs", 15.0, 1.0, 300.0),
        http_ready_probe_timeout_secs=_clamp_float(
            sec, "http_ready_probe_timeout_secs", 0.4, 0.05, 10.0
        ),
        serve_ready_timeout_secs=_clamp_float(sec, "serve_ready_timeout_secs", 600.0, 10.0, 3600.0),
        launcher_ready_timeout_secs=_clamp_float(
            sec, "launcher_ready_timeout_secs", 30.0, 5.0, 600.0
        ),
        tui_max_box_width=_clamp_int(sec, "tui_max_box_width", 96, 56, 240),
    )


SCRIPTS_TUNING = load_scripts_tuning()
