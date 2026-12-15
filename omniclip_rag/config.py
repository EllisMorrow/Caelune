from __future__ import annotations

import ctypes
import ctypes.wintypes
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .ui_i18n import detect_system_language, normalize_language


LOGGER = logging.getLogger(__name__)


APP_NAME = "Caelune"
LEGACY_APP_NAME = "OmniClip RAG"
DEFAULT_ENV_ROOT_NAME = f"{APP_NAME}-default"
ENVIRONMENT_MARKER_FILENAME = ".omniclip-root.json"
ENVIRONMENT_MARKER_SCHEMA_VERSION = 1
DEFAULT_WORKSPACE_ID = "default"
DEFAULT_UI_THEME = "classic"
DEFAULT_UI_THEME_MODE = "light"
DEFAULT_UI_FOLLOW_SYSTEM_THEME = True
SUPPORTED_UI_THEMES = (
    "classic",
    "sepia",
    "nord",
    "solarized",
    "graphite",
    "sage",
    "twilight",
    "rose",
    "ocean",
    "amber",
)
SUPPORTED_UI_THEME_MODES = ("light", "dark")
UI_SCALE_PERCENT_MIN = 80
UI_SCALE_PERCENT_MAX = 200
WATCH_RESOURCE_PEAK_OPTIONS = (5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90)
QUERY_MODEL_IDLE_MINUTES_OPTIONS = (0, 60, 30, 15, 5)
DEFAULT_QUERY_MODEL_IDLE_MINUTES = 0
INTERNAL_VAULT_IGNORE_PREFIXES = (
    '.stversions',
    'logseq/bak',
    'logseq/.recycle',
    'logseq/.tine-trash',
)
DEFAULT_LOG_FILE_SIZE_MB = 16
LOG_FILE_SIZE_MB_MIN = 4
LOG_FILE_SIZE_MB_MAX = 256
_INVALID_FILE_ATTRIBUTES = 0xFFFFFFFF
_FILE_ATTRIBUTE_DIRECTORY = 0x10


def is_ignored_vault_relative_path(
    relative_path: str | Path,
    ignore_dirs: list[str] | set[str] | tuple[str, ...],
) -> bool:
    normalized = str(relative_path or '').replace('\\', '/').strip('/').lower()
    if not normalized:
        return False
    parts = tuple(part for part in normalized.split('/') if part)
    ignored_names = {
        str(item).strip().replace('\\', '/').strip('/').lower()
        for item in ignore_dirs or ()
        if str(item).strip()
    }
    if any(part in ignored_names for part in parts):
        return True
    return any(
        normalized == prefix or normalized.startswith(prefix + '/')
        for prefix in INTERNAL_VAULT_IGNORE_PREFIXES
    )


@dataclass(slots=True)
class DataPaths:
    global_root: Path
    shared_root: Path
    workspaces_dir: Path
    workspace_id: str
    root: Path
    state_dir: Path
    logs_dir: Path
    cache_dir: Path
    exports_dir: Path
    config_file: Path
    sqlite_file: Path


@dataclass(slots=True)
class DataRootProbe:
    root: Path
    state: str
    reason: str = ""
    detail: str = ""
    has_marker: bool = False
    legacy_environment: bool = False
    marker_schema_version: int | None = None


@dataclass(slots=True)
class AppConfig:
    vault_path: str
    data_root: str
    vault_paths: list[str] = field(default_factory=list)
    md_selected_vault_paths: list[str] = field(default_factory=list)
    ignore_dirs: list[str] = field(
        default_factory=lambda: [
            ".git",
            ".obsidian",
            ".trash",
            "node_modules",
            ".venv",
            "__pycache__",
        ]
    )
    query_limit: int = 15
    query_score_threshold: float = 35.0
    poll_interval_seconds: float = 2.0
    watch_debounce_seconds: float = 10.0
    vector_backend: str = "disabled"
    vector_model: str = "BAAI/bge-m3"
    vector_candidate_limit: int = 24
    vector_device: str = "auto"
    vector_runtime: str = "torch"
    vector_batch_size: int = 16
    build_resource_profile: str = "balanced"
    watch_resource_peak_percent: int = 15
    log_file_size_mb: int = DEFAULT_LOG_FILE_SIZE_MB
    query_trace_logging_enabled: bool = False
    vector_local_files_only: bool = False
    reranker_enabled: bool = False
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_batch_size_cpu: int = 4
    reranker_batch_size_cuda: int = 8
    reranker_max_chars: int = 1200
    onnx_reranker_precision: str = "auto"
    query_model_idle_minutes: int = DEFAULT_QUERY_MODEL_IDLE_MINUTES
    context_export_mode: str = "standard"
    rag_filter_core_enabled: bool = True
    rag_filter_extended_enabled: bool = False
    rag_filter_custom_rules: str = ""
    page_blocklist_rules: str = ""
    ui_language: str = field(default_factory=detect_system_language)
    ui_theme: str = DEFAULT_UI_THEME
    ui_theme_mode: str = DEFAULT_UI_THEME_MODE
    ui_follow_system_theme: bool = DEFAULT_UI_FOLLOW_SYSTEM_THEME
    ui_scale_percent: int = 100
    ui_font_family: str = ""
    ui_tooltips_enabled: bool = True
    ui_quick_start_expanded: bool = True
    ui_window_geometry: str = ''
    ui_main_sash: int = 900
    ui_right_sash: int = 280
    ui_results_sash: int = 300
    qt_window_geometry: str = ''
    qt_query_splitter_state: str = ''
    qt_results_splitter_state: str = ''
    qt_header_collapsed: bool = False
    qt_query_controls_collapsed: bool = False

    # Legacy CUDA preferences retain their recovery behaviour.
    require_gpu: bool = False

    @property
    def fixed_gpu(self) -> bool:
        return self.vector_device == 'directml' or (self.vector_device == 'cuda' and self.require_gpu)

    @property
    def vault_dir(self) -> Path:
        return Path(self.vault_path).expanduser().resolve()


def default_data_root() -> Path:
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / DEFAULT_ENV_ROOT_NAME
    return Path.home() / "AppData" / "Roaming" / DEFAULT_ENV_ROOT_NAME


def default_bootstrap_root() -> Path:
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / APP_NAME
    return Path.home() / "AppData" / "Roaming" / APP_NAME


def legacy_default_data_root() -> Path:
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / LEGACY_APP_NAME
    return Path.home() / "AppData" / "Roaming" / LEGACY_APP_NAME


def default_local_data_root() -> Path:
    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        return Path(local_appdata) / APP_NAME
    return Path.home() / "AppData" / "Local" / APP_NAME


def temp_data_root() -> Path:
    temp_root = os.environ.get("TEMP") or os.environ.get("TMP")
    if temp_root:
        return Path(temp_root) / APP_NAME
    return Path.home() / "AppData" / "Local" / "Temp" / APP_NAME


def normalize_vault_path(vault_path: str | Path | None) -> str:
    if vault_path is None:
        return ""
    raw_value = str(vault_path).strip()
    if not raw_value:
        return ""
    candidate = Path(raw_value).expanduser()
    try:
        return str(candidate.resolve(strict=False))
    except TypeError:
        return str(candidate.resolve())
    except OSError:
        return str(candidate.absolute())


def normalize_ui_theme_mode(value: str | None) -> str:
    normalized = str(value or DEFAULT_UI_THEME_MODE).strip().lower()
    if normalized in {"dark", "night"}:
        return "dark"
    return "light"


def normalize_ui_theme(value: str | None) -> str:
    normalized = str(value or DEFAULT_UI_THEME).strip().lower()
    aliases = {
        "classic": "classic",
        "default": "classic",
        "system": "classic",
        "auto": "classic",
        "follow-system": "classic",
        "follow_system": "classic",
        "light": "classic",
        "day": "classic",
        "dark": "classic",
        "night": "classic",
        "sepia": "sepia",
        "warm": "sepia",
        "nord": "nord",
        "solarized": "solarized",
        "solarized-light": "solarized",
        "solarized_light": "solarized",
        "solarized light": "solarized",
        "solarized-dark": "solarized",
        "solarized_dark": "solarized",
        "solarized dark": "solarized",
        "graphite": "graphite",
        "sage": "sage",
        "twilight": "twilight",
        "lavender": "twilight",
        "rose": "rose",
        "ocean": "ocean",
        "amber": "amber",
    }
    theme = aliases.get(normalized, DEFAULT_UI_THEME)
    return theme if theme in SUPPORTED_UI_THEMES else DEFAULT_UI_THEME


def resolve_ui_theme_preferences(
    raw_theme: object,
    raw_mode: object = None,
    raw_follow_system: object = None,
) -> tuple[str, str, bool]:
    """Resolve current and legacy theme settings into (theme, mode, follow_system)."""
    normalized_raw = str(raw_theme or "").strip().lower()
    theme = normalize_ui_theme(normalized_raw or DEFAULT_UI_THEME)
    has_explicit_mode = raw_mode is not None and str(raw_mode).strip() != ""
    has_explicit_follow = raw_follow_system is not None

    if has_explicit_mode or has_explicit_follow:
        mode = normalize_ui_theme_mode(str(raw_mode) if has_explicit_mode else DEFAULT_UI_THEME_MODE)
        follow = bool(raw_follow_system) if has_explicit_follow else DEFAULT_UI_FOLLOW_SYSTEM_THEME
        return theme, mode, follow

    if normalized_raw in {"", "system", "auto", "follow-system", "follow_system"}:
        return "classic", "light", True
    if normalized_raw in {"dark", "night", "solarized-dark", "solarized_dark", "solarized dark", "graphite"}:
        return theme, "dark", False
    return theme, "light", False


def normalize_ui_scale_percent(value: object, default: int = 100) -> int:
    try:
        parsed = int(float(value))
    except (TypeError, ValueError):
        parsed = int(default)
    return max(UI_SCALE_PERCENT_MIN, min(UI_SCALE_PERCENT_MAX, parsed))


def normalize_query_model_idle_minutes(value: object, default: int = DEFAULT_QUERY_MODEL_IDLE_MINUTES) -> int:
    try:
        parsed = int(float(value))
    except (TypeError, ValueError):
        parsed = int(default)
    if parsed in QUERY_MODEL_IDLE_MINUTES_OPTIONS:
        return parsed
    if parsed <= 0:
        return 0
    return min((item for item in QUERY_MODEL_IDLE_MINUTES_OPTIONS if item > 0), key=lambda item: abs(item - parsed))


def normalize_watch_resource_peak_percent(value: object, default: int = 15) -> int:
    try:
        parsed = int(float(value))
    except (TypeError, ValueError):
        parsed = int(default)
    if parsed in WATCH_RESOURCE_PEAK_OPTIONS:
        return parsed
    ordered = sorted(WATCH_RESOURCE_PEAK_OPTIONS)
    for candidate in ordered:
        if parsed <= candidate:
            return candidate
    return ordered[-1]


def normalize_log_file_size_mb(value: object, default: int = DEFAULT_LOG_FILE_SIZE_MB) -> int:
    try:
        parsed = int(float(value))
    except (TypeError, ValueError):
        parsed = int(default)
    return max(LOG_FILE_SIZE_MB_MIN, min(LOG_FILE_SIZE_MB_MAX, parsed))


def workspace_id_for_vault(vault_path: str | Path | None) -> str:
    normalized = normalize_vault_path(vault_path)
    if not normalized:
        return DEFAULT_WORKSPACE_ID
    name = Path(normalized).name or "vault"
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-._") or "vault"
    digest = hashlib.sha1(normalized.lower().encode("utf-8")).hexdigest()[:10]
    return f"{slug}-{digest}"


def environment_marker_path(global_root: str | Path) -> Path:
    return Path(global_root).expanduser().resolve() / ENVIRONMENT_MARKER_FILENAME


def probe_data_root(
    root: str | Path,
    *,
    allow_create: bool = False,
) -> DataRootProbe:
    candidate = Path(root).expanduser().resolve()
    _enforce_test_isolation(candidate)
    if candidate.exists():
        if not candidate.is_dir():
            return DataRootProbe(
                candidate,
                "invalid_not_directory",
                reason="active_data_root_unavailable",
                detail="not-a-directory",
            )
        try:
            next(candidate.iterdir(), None)
        except OSError as exc:
            return DataRootProbe(candidate, "unavailable", reason="active_data_root_unavailable", detail=str(exc))
        write_ok, write_detail = _probe_writeable(candidate)
        if not write_ok:
            return DataRootProbe(candidate, "unavailable", reason="active_data_root_not_writable", detail=write_detail)
        shape = _probe_environment_shape(candidate)
        marker_info = _read_environment_marker(candidate)
        if marker_info["state"] == "invalid":
            return DataRootProbe(
                candidate,
                "invalid_broken_environment",
                reason="environment_schema_unsupported",
                detail=str(marker_info.get("detail") or ""),
                has_marker=True,
            )
        if marker_info["state"] == "present":
            if shape["has_shared"] and shape["has_workspaces"]:
                return DataRootProbe(
                    candidate,
                    "existing",
                    has_marker=True,
                    marker_schema_version=marker_info.get("schema_version"),
                )
            return DataRootProbe(
                candidate,
                "invalid_broken_environment",
                reason="active_data_root_invalid",
                detail="broken-environment",
                has_marker=True,
                marker_schema_version=marker_info.get("schema_version"),
            )
        if shape["legacy_complete"]:
            return DataRootProbe(candidate, "existing", legacy_environment=True)
        if shape["has_shared"] and not shape["has_config"] and not shape["has_workspaces"] and not shape["has_marker"]:
            if _is_tolerable_partial_environment(candidate):
                return DataRootProbe(candidate, "new")
        if shape["has_any_trace"]:
            return DataRootProbe(
                candidate,
                "invalid_broken_environment",
                reason="active_data_root_invalid",
                detail="broken-environment",
            )
        if _is_empty_directory(candidate):
            return DataRootProbe(candidate, "new")
        return DataRootProbe(
            candidate,
            "invalid_not_environment",
            reason="active_data_root_invalid",
            detail="not-an-omniclip-environment",
        )

    if not allow_create:
        return DataRootProbe(candidate, "unavailable", reason="active_data_root_missing", detail="path-missing")
    parent = candidate.parent
    if not parent.exists():
        try:
            parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return DataRootProbe(candidate, "unavailable", reason="active_data_root_unavailable", detail=str(exc))
    if not parent.is_dir():
        return DataRootProbe(candidate, "unavailable", reason="active_data_root_unavailable", detail="parent-not-a-directory")
    write_ok, write_detail = _probe_writeable(parent)
    if not write_ok:
        return DataRootProbe(candidate, "unavailable", reason="active_data_root_not_writable", detail=write_detail)
    return DataRootProbe(candidate, "new")


def ensure_data_paths(custom_root: str | None = None, vault_path: str | Path | None = None) -> DataPaths:
    root = Path(custom_root).expanduser().resolve() if str(custom_root or "").strip() else default_data_root().resolve()
    probe = probe_data_root(root, allow_create=True)
    if probe.state not in {"new", "existing"}:
        raise PermissionError(f"无法使用数据目录：{probe.root}（{probe.reason or probe.state}）")
    paths = build_data_paths(root, vault_path=vault_path)
    return materialize_data_directories(paths)


def build_data_paths(global_root: Path, vault_path: str | Path | None = None) -> DataPaths:
    global_root = global_root.resolve()
    _enforce_test_isolation(global_root)
    shared_root = global_root / "shared"
    workspaces_dir = global_root / "workspaces"
    workspace_id = workspace_id_for_vault(vault_path)
    workspace_root = workspaces_dir / workspace_id
    state_dir = workspace_root / "state"
    exports_dir = workspace_root / "exports"
    logs_dir = shared_root / "logs"
    cache_dir = shared_root / "cache"
    return DataPaths(
        global_root=global_root,
        shared_root=shared_root,
        workspaces_dir=workspaces_dir,
        workspace_id=workspace_id,
        root=workspace_root,
        state_dir=state_dir,
        logs_dir=logs_dir,
        cache_dir=cache_dir,
        exports_dir=exports_dir,
        config_file=global_root / "config.json",
        sqlite_file=state_dir / "omniclip.sqlite3",
    )


def materialize_data_directories(paths: DataPaths) -> DataPaths:
    for directory in (
        paths.global_root,
        paths.shared_root,
        paths.workspaces_dir,
        paths.root,
        paths.state_dir,
        paths.exports_dir,
        paths.logs_dir,
        paths.cache_dir,
    ):
        _ensure_directory(directory)

    _write_environment_marker(paths.global_root)
    _migrate_legacy_workspace_data(paths.root, paths.shared_root)
    return paths


def ensure_data_directories(paths: DataPaths) -> DataPaths:
    return materialize_data_directories(paths)


def save_config(config: AppConfig, paths: DataPaths) -> None:
    config.vault_path = normalize_vault_path(config.vault_path)
    config.vault_paths = _clean_vault_paths(config.vault_paths, active_vault=config.vault_path)
    config.md_selected_vault_paths = _clean_selected_vault_paths(
        config.md_selected_vault_paths,
        saved_vaults=config.vault_paths,
        active_vault=config.vault_path,
    )
    config.vault_path = _resolve_active_vault_path(
        config.vault_path,
        selected_vaults=config.md_selected_vault_paths,
        saved_vaults=config.vault_paths,
    )
    config.vault_paths = _clean_vault_paths(config.vault_paths, active_vault=config.vault_path)
    config.md_selected_vault_paths = _clean_selected_vault_paths(
        config.md_selected_vault_paths,
        saved_vaults=config.vault_paths,
        active_vault=config.vault_path,
    )
    config.data_root = str(paths.global_root)
    payload = asdict(config)
    payload["ui_language"] = normalize_language(payload.get("ui_language"))
    payload["ui_theme"] = normalize_ui_theme(payload.get("ui_theme"))
    payload["ui_theme_mode"] = normalize_ui_theme_mode(payload.get("ui_theme_mode"))
    payload["ui_follow_system_theme"] = bool(payload.get("ui_follow_system_theme", DEFAULT_UI_FOLLOW_SYSTEM_THEME))
    payload["ui_scale_percent"] = normalize_ui_scale_percent(payload.get("ui_scale_percent"), config.ui_scale_percent)
    payload["watch_resource_peak_percent"] = normalize_watch_resource_peak_percent(
        payload.get("watch_resource_peak_percent"),
        getattr(config, "watch_resource_peak_percent", 15),
    )
    payload["log_file_size_mb"] = normalize_log_file_size_mb(
        payload.get("log_file_size_mb"),
        getattr(config, "log_file_size_mb", DEFAULT_LOG_FILE_SIZE_MB),
    )
    payload["query_model_idle_minutes"] = normalize_query_model_idle_minutes(
        payload.get("query_model_idle_minutes"),
        getattr(config, "query_model_idle_minutes", DEFAULT_QUERY_MODEL_IDLE_MINUTES),
    )
    _write_text_atomic(
        paths.config_file,
        json.dumps(payload, ensure_ascii=False, indent=2),
        keep_backup=True,
    )


def _read_json_dict(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def _write_text_atomic(path: Path, content: str, *, keep_backup: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if keep_backup and path.exists():
        try:
            existing_text = path.read_text(encoding="utf-8")
            parsed = json.loads(existing_text)
            if isinstance(parsed, dict):
                backup_path = path.with_name(f"{path.name}.bak")
                _write_text_atomic(backup_path, existing_text, keep_backup=False)
        except Exception as exc:
            LOGGER.debug("Skipping config backup refresh for %s: %s", path, exc)

    temp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with temp_path.open("w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        os.replace(temp_path, path)
    except Exception:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def load_config(paths: DataPaths) -> AppConfig | None:
    if not paths.config_file.exists():
        return None
    payload: dict[str, object] | None = None
    try:
        payload = _read_json_dict(paths.config_file)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
        LOGGER.warning("Primary config file is unreadable or corrupted (%s): %s", paths.config_file, exc)
        corrupt_copy = paths.config_file.with_name(f"{paths.config_file.name}.corrupt.{int(time.time())}")
        try:
            shutil.copy2(paths.config_file, corrupt_copy)
        except OSError:
            pass
        backup_path = paths.config_file.with_name(f"{paths.config_file.name}.bak")
        if backup_path.exists():
            try:
                payload = _read_json_dict(backup_path)
                _write_text_atomic(
                    paths.config_file,
                    json.dumps(payload, ensure_ascii=False, indent=2),
                    keep_backup=False,
                )
                LOGGER.warning("Recovered config from backup file: %s", backup_path)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError) as backup_exc:
                LOGGER.warning("Backup config recovery also failed (%s): %s", backup_path, backup_exc)
                return None
        else:
            return None
    allowed = {item.name for item in fields(AppConfig)}
    cleaned = {key: value for key, value in payload.items() if key in allowed}
    cleaned["vault_path"] = normalize_vault_path(cleaned.get("vault_path"))
    cleaned["vault_paths"] = _clean_vault_paths(cleaned.get("vault_paths") or [], active_vault=cleaned["vault_path"])
    cleaned["md_selected_vault_paths"] = _clean_selected_vault_paths(
        cleaned.get("md_selected_vault_paths") or [],
        saved_vaults=cleaned["vault_paths"],
        active_vault=cleaned["vault_path"],
    )
    cleaned["vault_path"] = _resolve_active_vault_path(
        cleaned["vault_path"],
        selected_vaults=cleaned["md_selected_vault_paths"],
        saved_vaults=cleaned["vault_paths"],
    )
    cleaned["vault_paths"] = _clean_vault_paths(cleaned["vault_paths"], active_vault=cleaned["vault_path"])
    cleaned["md_selected_vault_paths"] = _clean_selected_vault_paths(
        cleaned["md_selected_vault_paths"],
        saved_vaults=cleaned["vault_paths"],
        active_vault=cleaned["vault_path"],
    )
    cleaned["data_root"] = str(paths.global_root)
    cleaned["ui_language"] = normalize_language(cleaned.get("ui_language"))
    resolved_theme, resolved_mode, resolved_follow = resolve_ui_theme_preferences(
        cleaned.get("ui_theme"),
        cleaned.get("ui_theme_mode"),
        cleaned.get("ui_follow_system_theme"),
    )
    cleaned["ui_theme"] = resolved_theme
    cleaned["ui_theme_mode"] = resolved_mode
    cleaned["ui_follow_system_theme"] = resolved_follow
    cleaned["ui_scale_percent"] = normalize_ui_scale_percent(cleaned.get("ui_scale_percent"), 100)
    cleaned["ui_font_family"] = str(cleaned.get("ui_font_family") or "").strip()
    cleaned["watch_resource_peak_percent"] = normalize_watch_resource_peak_percent(
        cleaned.get("watch_resource_peak_percent"),
        15,
    )
    cleaned["log_file_size_mb"] = normalize_log_file_size_mb(
        cleaned.get("log_file_size_mb"),
        DEFAULT_LOG_FILE_SIZE_MB,
    )
    cleaned["query_model_idle_minutes"] = normalize_query_model_idle_minutes(
        cleaned.get("query_model_idle_minutes"),
        DEFAULT_QUERY_MODEL_IDLE_MINUTES,
    )
    return AppConfig(**cleaned)


def _clean_vault_paths(vault_paths: list[str], active_vault: str | None = None) -> list[str]:
    ordered = []
    seen: set[str] = set()
    values: list[str] = []
    if active_vault:
        values.append(active_vault)
    values.extend(vault_paths or [])
    for value in values:
        normalized = normalize_vault_path(value)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        ordered.append(normalized)
    return ordered


def _resolve_active_vault_path(
    active_vault: str | None,
    *,
    selected_vaults: list[str],
    saved_vaults: list[str],
) -> str:
    """Keep the single active workspace aligned with the multi-vault selection.

    Query scope is stored in ``md_selected_vault_paths`` while the Start page and
    workspace-specific paths use ``vault_path``.  Older configurations could
    therefore retain a valid selection with an empty active path, making the UI
    claim that no vault was selected even though queries still used that vault.
    """

    normalized_active = normalize_vault_path(active_vault)
    if normalized_active:
        return normalized_active
    for candidate in [*(selected_vaults or []), *(saved_vaults or [])]:
        normalized = normalize_vault_path(candidate)
        if normalized:
            return normalized
    return ""


def _clean_selected_vault_paths(
    selected_vaults: list[str],
    *,
    saved_vaults: list[str],
    active_vault: str | None = None,
) -> list[str]:
    allowed = _clean_vault_paths(saved_vaults, active_vault=active_vault)
    allowed_set = {item.lower() for item in allowed}
    ordered: list[str] = []
    seen: set[str] = set()
    values = list(selected_vaults or [])
    if not values and active_vault:
        values = [active_vault]
    for value in values:
        normalized = normalize_vault_path(value)
        lowered = normalized.lower()
        if not normalized or lowered in seen or lowered not in allowed_set:
            continue
        seen.add(lowered)
        ordered.append(normalized)
    return ordered


def _migrate_legacy_workspace_data(workspace_root: Path, shared_root: Path) -> None:
    for legacy_name, shared_name in (("cache", "cache"), ("logs", "logs")):
        legacy_dir = workspace_root / legacy_name
        shared_dir = shared_root / shared_name
        if not legacy_dir.exists() or not legacy_dir.is_dir():
            continue
        shared_dir.mkdir(parents=True, exist_ok=True)
        for item in legacy_dir.iterdir():
            target = shared_dir / item.name
            if target.exists():
                continue
            shutil.move(str(item), str(target))
        try:
            legacy_dir.rmdir()
        except OSError:
            pass


def _read_environment_marker(global_root: Path) -> dict[str, object]:
    marker_path = environment_marker_path(global_root)
    if not marker_path.exists():
        return {"state": "missing"}
    try:
        payload = json.loads(marker_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"state": "invalid", "detail": str(exc)}
    if not isinstance(payload, dict):
        return {"state": "invalid", "detail": "marker-not-object"}
    try:
        schema_version = int(payload.get("schema_version", 0))
    except (TypeError, ValueError):
        return {"state": "invalid", "detail": "schema-version-invalid"}
    if schema_version > ENVIRONMENT_MARKER_SCHEMA_VERSION:
        return {"state": "invalid", "detail": f"schema-version-{schema_version}"}
    return {"state": "present", "schema_version": schema_version}


def _write_environment_marker(global_root: Path) -> None:
    marker_path = environment_marker_path(global_root)
    marker_path.write_text(
        json.dumps(
            {
                "schema_version": ENVIRONMENT_MARKER_SCHEMA_VERSION,
                "app_name": APP_NAME,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _looks_like_legacy_environment(global_root: Path) -> bool:
    shape = _probe_environment_shape(global_root)
    return bool(shape["legacy_complete"])


def _is_empty_directory(global_root: Path) -> bool:
    try:
        entries = list(global_root.iterdir())
    except OSError:
        return False
    return not entries


def _probe_environment_shape(global_root: Path) -> dict[str, bool]:
    has_config = (global_root / "config.json").is_file()
    has_shared = (global_root / "shared").is_dir()
    has_workspaces = (global_root / "workspaces").is_dir()
    has_marker = environment_marker_path(global_root).is_file()
    has_any_trace = has_marker or has_config or has_shared or has_workspaces
    legacy_complete = has_config and has_shared and has_workspaces and not has_marker
    return {
        "has_config": has_config,
        "has_shared": has_shared,
        "has_workspaces": has_workspaces,
        "has_marker": has_marker,
        "has_any_trace": has_any_trace,
        "legacy_complete": legacy_complete,
    }


def _is_tolerable_partial_environment(global_root: Path) -> bool:
    try:
        root_entries = {entry.name.lower() for entry in global_root.iterdir()}
    except OSError:
        return False
    if root_entries - {"shared"}:
        return False
    shared_root = global_root / "shared"
    if not shared_root.exists():
        return False
    try:
        shared_entries = {entry.name.lower() for entry in shared_root.iterdir()}
    except OSError:
        return False
    # Why: file logging may materialize `shared/logs` before the environment
    # marker/config/workspaces are written. That transient state should still be
    # treated as a brand-new environment instead of a broken one.
    return not (shared_entries - {"logs"})


def _probe_writeable(target: Path) -> tuple[bool, str]:
    probe_path = target / f".omniclip-write-probe-{os.getpid()}.tmp"
    try:
        probe_path.write_text("", encoding="utf-8")
    except OSError as exc:
        return False, str(exc)
    finally:
        try:
            probe_path.unlink(missing_ok=True)
        except OSError:
            pass
    return True, ""


def _enforce_test_isolation(path: Path) -> None:
    strict_root = str(os.environ.get("OMNICLIP_STRICT_TEST_ROOT") or "").strip()
    if not strict_root:
        return
    root = Path(strict_root).expanduser().resolve()
    candidate = path.expanduser().resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise AssertionError(f"Path escaped strict test root: {candidate} not under {root}") from exc


def _ensure_directory(path: Path) -> None:
    try:
        path.mkdir(parents=True, exist_ok=True)
        return
    except OSError as exc:
        if _win_directory_exists(path):
            return
        raise PermissionError(f"无法访问或创建数据目录：{path}") from exc


_WIN_GET_FILE_ATTRIBUTES = None


def _get_file_attributes_w():
    global _WIN_GET_FILE_ATTRIBUTES
    if _WIN_GET_FILE_ATTRIBUTES is None:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        func = kernel32.GetFileAttributesW
        func.argtypes = [ctypes.wintypes.LPCWSTR]
        func.restype = ctypes.wintypes.DWORD
        _WIN_GET_FILE_ATTRIBUTES = func
    return _WIN_GET_FILE_ATTRIBUTES


def _win_directory_exists(path: Path) -> bool:
    candidate = str(path)
    if not candidate:
        return False
    try:
        attrs = int(_get_file_attributes_w()(candidate))
    except Exception:
        try:
            return path.exists() and path.is_dir()
        except OSError:
            return False
    if attrs == _INVALID_FILE_ATTRIBUTES:
        try:
            return path.exists() and path.is_dir()
        except OSError:
            return False
    return bool(attrs & _FILE_ATTRIBUTE_DIRECTORY)
