from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


LOGGER = logging.getLogger(__name__)
_LOCAL_LOCK_STATE = threading.local()
RUNTIME_PENDING_DIRNAME = '.pending'
RUNTIME_COMPONENTS_DIRNAME = 'components'
RUNTIME_COMPONENT_REGISTRY_FILENAME = '_runtime_components.json'
RUNTIME_UPDATE_LOCK_FILENAME = '.runtime_update.lock'
_RUNTIME_COMPONENT_ALIASES = {
    'compute-core': 'semantic-core',
    'model-stack': 'semantic-core',
    # GPU acceleration is a capability that rides on the semantic runtime stack.
    'gpu-acceleration': 'semantic-core',
}
_RUNTIME_RESERVED_NAMES = {
    RUNTIME_PENDING_DIRNAME,
    RUNTIME_COMPONENTS_DIRNAME,
    RUNTIME_COMPONENT_REGISTRY_FILENAME,
    RUNTIME_UPDATE_LOCK_FILENAME,
}
_COMPONENTIZED_RUNTIME_CLEANUP_PATTERNS = {
    'semantic-core': (
        'torch', 'torch-*dist-info',
        'functorch', 'functorch-*dist-info',
        'torchgen', 'torchgen-*dist-info',
        'numpy', 'numpy-*dist-info', 'numpy.libs',
        'scipy', 'scipy-*dist-info', 'scipy.libs',
        'sentence_transformers', 'sentence_transformers-*dist-info',
        'transformers', 'transformers-*dist-info',
        'huggingface_hub', 'huggingface_hub-*dist-info',
        'safetensors', 'safetensors-*dist-info',
    ),
    'vector-store': (
        'lancedb', 'lancedb-*dist-info',
        'onnxruntime', 'onnxruntime-*dist-info',
        'pyarrow', 'pyarrow-*dist-info', 'pyarrow.libs',
        'pandas', 'pandas-*dist-info',
    ),
}


def _is_strictly_under(candidate: Path, root: Path) -> bool:
    try:
        root_resolved = root.resolve()
        candidate_resolved = candidate.resolve()
        return candidate_resolved != root_resolved and candidate_resolved.is_relative_to(root_resolved)
    except (OSError, ValueError):
        return False


def _is_same_or_under(candidate: Path, root: Path) -> bool:
    try:
        root_resolved = root.resolve()
        candidate_resolved = candidate.resolve()
        return candidate_resolved == root_resolved or candidate_resolved.is_relative_to(root_resolved)
    except (OSError, ValueError):
        return False


def _remove_runtime_entry(target: Path) -> None:
    if not target.exists():
        return
    if target.is_dir():
        shutil.rmtree(target, ignore_errors=False)
    else:
        target.unlink(missing_ok=True)


def normalize_runtime_component_id(component_id: str) -> str:
    normalized = str(component_id or '').strip().lower() or 'all'
    return _RUNTIME_COMPONENT_ALIASES.get(normalized, normalized)


def runtime_pending_root(runtime_dir: Path) -> Path:
    return Path(runtime_dir) / RUNTIME_PENDING_DIRNAME


def runtime_pending_component_root(runtime_dir: Path, component_id: str) -> Path:
    return runtime_pending_root(runtime_dir) / str(component_id)


def runtime_pending_component_payload_dir(runtime_dir: Path, component_id: str) -> Path:
    return runtime_pending_component_root(runtime_dir, component_id) / 'payload'


def runtime_pending_component_manifest_path(runtime_dir: Path, component_id: str) -> Path:
    return runtime_pending_component_root(runtime_dir, component_id) / 'manifest.json'


def runtime_components_root(runtime_dir: Path) -> Path:
    return Path(runtime_dir) / RUNTIME_COMPONENTS_DIRNAME


def runtime_component_registry_path(runtime_dir: Path) -> Path:
    return Path(runtime_dir) / RUNTIME_COMPONENT_REGISTRY_FILENAME


def load_runtime_component_registry(runtime_dir: Path) -> dict[str, dict[str, object]]:
    registry_path = runtime_component_registry_path(runtime_dir)
    if not registry_path.exists():
        return {}
    try:
        payload = json.loads(registry_path.read_text(encoding='utf-8'))
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}
    normalized: dict[str, dict[str, object]] = {}
    for raw_key, raw_value in payload.items():
        component_name = normalize_runtime_component_id(str(raw_key or ''))
        if not component_name or not isinstance(raw_value, dict):
            continue
        normalized[component_name] = dict(raw_value)
    return normalized


def runtime_component_registered_root(runtime_dir: Path, component_id: str) -> Path | None:
    runtime_dir = Path(runtime_dir)
    component_name = normalize_runtime_component_id(component_id)
    registry = load_runtime_component_registry(runtime_dir)
    payload = registry.get(component_name)
    if not payload:
        return None
    raw_path = str(payload.get('path') or '').strip()
    if not raw_path:
        return None
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = runtime_dir / raw_path
    try:
        candidate = candidate.resolve()
    except OSError:
        return None
    if _is_strictly_under(candidate, runtime_dir) and candidate.exists() and candidate.is_dir():
        return candidate
    # Portability salvage: older registries stored absolute paths. If the user
    # moves the onedir folder, the payload may still exist under the new runtime
    # root with the same directory name.
    if Path(raw_path).is_absolute():
        components_root = runtime_components_root(runtime_dir)
        relocated = components_root / Path(raw_path).name
        try:
            relocated = relocated.resolve()
        except OSError:
            relocated = components_root / Path(raw_path).name
        if _is_strictly_under(relocated, components_root) and relocated.exists() and relocated.is_dir():
            return relocated
    return None


def _discover_runtime_component_root(runtime_dir: Path, component_name: str) -> Path | None:
    """Best-effort component discovery for legacy componentized layouts.

    Historically InstallRuntime.ps1 produced versioned component roots like
    `components/semantic-core-YYYYMMDD...` and registered absolute paths. When
    the registry becomes stale (e.g. after moving the dist folder), we still
    want to locate the best available payload.
    """

    runtime_dir = Path(runtime_dir)
    components_root = runtime_components_root(runtime_dir)
    if not components_root.exists() or not components_root.is_dir():
        return None

    normalized = normalize_runtime_component_id(component_name)
    canonical = components_root / normalized
    if canonical.exists() and canonical.is_dir():
        return canonical.resolve()

    prefix = f'{normalized}-'
    candidates: list[tuple[int, int, str, Path]] = []
    try:
        entries = list(components_root.iterdir())
    except OSError:
        return None

    for entry in entries:
        if not entry.is_dir() or entry.name.startswith('.'):
            continue
        name = entry.name.lower()
        if not name.startswith(prefix):
            continue
        tail = name[len(prefix) :]
        version_int = int(tail) if tail.isdigit() else -1
        try:
            stat = entry.stat()
            mtime_ns = int(getattr(stat, 'st_mtime_ns', int(stat.st_mtime * 1_000_000_000)))
        except OSError:
            mtime_ns = 0
        candidates.append((version_int, mtime_ns, entry.name, entry))

    if not candidates:
        return None

    candidates.sort(reverse=True)
    best = candidates[0][3]
    try:
        return best.resolve()
    except OSError:
        return best


def _has_componentized_runtime_layout(runtime_dir: Path) -> bool:
    runtime_dir = Path(runtime_dir)
    registry = load_runtime_component_registry(runtime_dir)
    if registry:
        return True
    components_root = runtime_components_root(runtime_dir)
    if not components_root.exists() or not components_root.is_dir():
        return False
    try:
        return any(entry.is_dir() and not entry.name.startswith('.') for entry in components_root.iterdir())
    except OSError:
        return False


def _clear_legacy_runtime_entries(runtime_dir: Path, cleanup_patterns: list[str] | tuple[str, ...]) -> None:
    runtime_dir = Path(runtime_dir)
    for raw_name in cleanup_patterns:
        name = str(raw_name or '').strip()
        if not name or name in _RUNTIME_RESERVED_NAMES:
            continue
        if '..' in name or '/' in name or '\\' in name:
            LOGGER.warning('Ignored unsafe runtime cleanup pattern: %s', name)
            continue
        if any(token in name for token in ('*', '?', '[')):
            for candidate in list(runtime_dir.glob(name)):
                if candidate.name in _RUNTIME_RESERVED_NAMES or not _is_strictly_under(candidate, runtime_dir):
                    continue
                _remove_runtime_entry(candidate)
            continue
        candidate = runtime_dir / name
        if _is_strictly_under(candidate, runtime_dir):
            _remove_runtime_entry(candidate)


def runtime_component_live_root(runtime_dir: Path, component_id: str) -> Path:
    runtime_dir = Path(runtime_dir)
    normalized_component = normalize_runtime_component_id(component_id)
    registered = runtime_component_registered_root(runtime_dir, normalized_component)
    if registered is not None:
        return registered
    discovered = _discover_runtime_component_root(runtime_dir, normalized_component)
    if discovered is not None:
        return discovered
    return runtime_components_root(runtime_dir) / normalized_component


def runtime_component_live_roots(runtime_dir: Path, component_id: str) -> tuple[Path, ...]:
    runtime_dir = Path(runtime_dir)
    live_root = runtime_component_live_root(runtime_dir, component_id)
    if live_root.exists() and live_root.is_dir():
        return (live_root,)
    if _has_componentized_runtime_layout(runtime_dir):
        return ()
    if runtime_dir.exists() and runtime_dir.is_dir():
        return (runtime_dir,)
    return ()


def list_pending_runtime_updates(runtime_dir: Path) -> list[dict[str, object]]:
    pending_root = runtime_pending_root(runtime_dir)
    if not pending_root.exists() or not pending_root.is_dir():
        return []
    payloads: list[dict[str, object]] = []
    for manifest_path in sorted(pending_root.glob('*/manifest.json')):
        try:
            payload = json.loads(manifest_path.read_text(encoding='utf-8'))
        except Exception:
            continue
        payload['component'] = normalize_runtime_component_id(str(payload.get('component') or manifest_path.parent.name))
        payload['manifest_path'] = str(manifest_path)
        payloads.append(payload)
    return payloads


def _merge_runtime_tree(source_root: Path, target_root: Path) -> None:
    target_root.mkdir(parents=True, exist_ok=True)
    for entry in list(source_root.iterdir()):
        if entry.name in _RUNTIME_RESERVED_NAMES:
            continue
        target = target_root / entry.name
        _remove_runtime_entry(target)
        shutil.move(str(entry), str(target))


def _recover_interrupted_rollbacks(runtime_dir: Path) -> list[str]:
    runtime_dir = Path(runtime_dir)
    if not runtime_dir.exists() or not runtime_dir.is_dir():
        return []
    try:
        runtime_resolved = runtime_dir.resolve()
        pending_resolved = runtime_pending_root(runtime_dir).resolve()
    except OSError:
        return []

    components_root = runtime_components_root(runtime_dir)
    candidate_scan_dirs: list[Path] = [components_root, runtime_dir]
    registered_target_to_component: dict[Path, str] = {}
    for component_name, payload in load_runtime_component_registry(runtime_dir).items():
        raw_path = str(payload.get('path') or '').strip()
        if not raw_path:
            continue
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = runtime_dir / raw_path
        try:
            resolved_candidate = candidate.resolve()
        except OSError:
            resolved_candidate = None
        if (
            resolved_candidate is not None
            and _is_strictly_under(resolved_candidate, runtime_resolved)
            and not _is_same_or_under(resolved_candidate, pending_resolved)
        ):
            registered_target_to_component[resolved_candidate] = component_name
            candidate_scan_dirs.append(resolved_candidate.parent)
            continue
        if Path(raw_path).is_absolute():
            try:
                relocated = (components_root / Path(raw_path).name).resolve()
            except OSError:
                continue
            if _is_strictly_under(relocated, components_root) and not _is_same_or_under(relocated, pending_resolved):
                registered_target_to_component[relocated] = component_name

    scan_dirs: list[Path] = []
    seen_scan_dirs: set[Path] = set()
    for scan_dir in candidate_scan_dirs:
        if not scan_dir.exists() or not scan_dir.is_dir():
            continue
        try:
            scan_resolved = scan_dir.resolve()
        except OSError:
            continue
        if scan_resolved in seen_scan_dirs:
            continue
        if not _is_same_or_under(scan_resolved, runtime_resolved) or _is_same_or_under(scan_resolved, pending_resolved):
            continue
        seen_scan_dirs.add(scan_resolved)
        scan_dirs.append(scan_dir)

    recovered: list[str] = []
    for scan_dir in scan_dirs:
        try:
            dir_entries = list(scan_dir.iterdir())
        except OSError:
            continue
        rollback_candidates: list[tuple[int, str, Path]] = []
        for entry in dir_entries:
            if entry.is_symlink() or not entry.is_dir():
                continue
            if not entry.name.startswith('.') or '.rollback.' not in entry.name:
                continue
            try:
                stat = entry.stat()
                mtime_ns = int(getattr(stat, 'st_mtime_ns', int(stat.st_mtime * 1_000_000_000)))
            except OSError:
                mtime_ns = 0
            rollback_candidates.append((mtime_ns, entry.name, entry))
        rollback_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)

        for _, _, entry in rollback_candidates:
            raw_name, suffix = entry.name[1:].split('.rollback.', 1)
            if (
                not raw_name
                or not suffix
                or raw_name in {'.', '..'}
                or raw_name.startswith('.')
                or raw_name in _RUNTIME_RESERVED_NAMES
                or '/' in raw_name
                or '\\' in raw_name
            ):
                continue
            target_root = scan_dir / raw_name
            if (
                not _is_strictly_under(entry, runtime_resolved)
                or not _is_strictly_under(target_root, runtime_resolved)
                or _is_same_or_under(target_root, pending_resolved)
            ):
                continue
            try:
                target_resolved = target_root.resolve()
            except OSError:
                continue
            component_name = registered_target_to_component.get(
                target_resolved,
                normalize_runtime_component_id(raw_name),
            )
            if not target_root.exists() and not target_root.is_symlink():
                shutil.move(str(entry), str(target_root))
                LOGGER.warning('Recovered interrupted runtime component from rollback backup: %s', target_root)
                recovered.append(component_name)
            else:
                shutil.rmtree(entry, ignore_errors=True)
    return list(dict.fromkeys(recovered))


def _normalize_legacy_component_roots(runtime_dir: Path) -> list[str]:
    runtime_dir = Path(runtime_dir)
    components_root = runtime_components_root(runtime_dir)
    if not components_root.exists() or not components_root.is_dir():
        return []
    component_dirs = [entry for entry in components_root.iterdir() if entry.is_dir() and not entry.name.startswith('.')]
    if not component_dirs:
        return []

    normalized: list[str] = []
    for component_dir in sorted(component_dirs, key=lambda path: path.name):
        component_name = normalize_runtime_component_id(component_dir.name)
        target_root = components_root / component_name
        if component_dir.resolve() == target_root.resolve():
            normalized.append(component_name)
            continue
        if target_root.exists():
            _merge_runtime_tree(component_dir, target_root)
            shutil.rmtree(component_dir, ignore_errors=True)
        else:
            shutil.move(str(component_dir), str(target_root))
        normalized.append(component_name)
    return list(dict.fromkeys(normalized))


def _sanitize_componentized_runtime_root(runtime_dir: Path) -> list[str]:
    runtime_dir = Path(runtime_dir)
    components_root = runtime_components_root(runtime_dir)
    if not components_root.exists() or not components_root.is_dir():
        return []
    cleaned: list[str] = []
    for component_name, cleanup_patterns in _COMPONENTIZED_RUNTIME_CLEANUP_PATTERNS.items():
        component_root = components_root / component_name
        if not component_root.exists() or not component_root.is_dir():
            continue
        _clear_legacy_runtime_entries(runtime_dir, cleanup_patterns)
        cleaned.append(component_name)
    return cleaned


@contextmanager
def runtime_update_lock(runtime_dir: Path, *, timeout: float = 60.0) -> Iterator[None]:
    resolved_dir = Path(runtime_dir).resolve()
    lock_key = os.path.normcase(str(resolved_dir))
    depths = getattr(_LOCAL_LOCK_STATE, 'depths', None)
    if depths is None:
        depths = {}
        _LOCAL_LOCK_STATE.depths = depths
    if depths.get(lock_key, 0) > 0:
        depths[lock_key] += 1
        try:
            yield
        finally:
            depths[lock_key] -= 1
            if depths[lock_key] <= 0:
                depths.pop(lock_key, None)
        return

    lock_path = resolved_dir / RUNTIME_UPDATE_LOCK_FILENAME
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o600)
    locked = False
    try:
        deadline = time.monotonic() + max(0.05, float(timeout))
        while True:
            try:
                if os.name == 'nt':
                    import msvcrt
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'Timed out waiting for runtime update lock: {lock_path}')
                time.sleep(0.05)
        depths[lock_key] = 1
        try:
            yield
        finally:
            depths.pop(lock_key, None)
    finally:
        if locked:
            try:
                if os.name == 'nt':
                    import msvcrt
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)


_runtime_update_lock = runtime_update_lock


def apply_pending_runtime_updates(runtime_dir: Path, *, lock_timeout: float = 60.0) -> list[str]:
    runtime_dir = Path(runtime_dir)
    if not runtime_dir.exists() or not runtime_dir.is_dir():
        return []
    with _runtime_update_lock(runtime_dir, timeout=lock_timeout):
        recovered_components = _recover_interrupted_rollbacks(runtime_dir)
        normalized_components = _normalize_legacy_component_roots(runtime_dir)
        sanitized_components = _sanitize_componentized_runtime_root(runtime_dir)
        payloads = list_pending_runtime_updates(runtime_dir)
        if not payloads:
            seen: set[str] = set()
            ordered: list[str] = []
            for component_name in [*recovered_components, *normalized_components, *sanitized_components]:
                if component_name not in seen:
                    seen.add(component_name)
                    ordered.append(component_name)
            return ordered

        components_root = runtime_components_root(runtime_dir)
        components_root.mkdir(parents=True, exist_ok=True)
        pending_base = runtime_pending_root(runtime_dir)
        applied: list[str] = []
        for payload in payloads:
            raw_payload_dir = str(payload.get('payload_dir') or '').strip()
            if not raw_payload_dir:
                LOGGER.warning('Skipped pending runtime manifest with empty payload_dir: %s', payload.get('manifest_path'))
                continue
            payload_dir = Path(raw_payload_dir).resolve()
            manifest_path = Path(str(payload.get('manifest_path') or '')).resolve()
            component_name = normalize_runtime_component_id(str(payload.get('component') or 'runtime'))
            if not _is_strictly_under(payload_dir, pending_base):
                LOGGER.warning('Skipped pending runtime update outside pending root: %s', payload_dir)
                continue
            if not payload_dir.exists() or not payload_dir.is_dir():
                continue
            live_root = runtime_component_live_root(runtime_dir, component_name)
            if not _is_strictly_under(live_root, runtime_dir) or _is_same_or_under(live_root, pending_base):
                LOGGER.warning('Skipped pending runtime update targeting invalid path inside runtime root: %s', live_root)
                continue
            cleanup_patterns = tuple(payload.get('cleanup_patterns') or ())
            live_root.parent.mkdir(parents=True, exist_ok=True)
            backup_root = live_root.parent / f'.{live_root.name}.rollback.{os.getpid()}'
            if backup_root.exists() and _is_strictly_under(backup_root, runtime_dir):
                shutil.rmtree(backup_root, ignore_errors=False)
            had_existing_live = live_root.exists()
            if had_existing_live:
                shutil.move(str(live_root), str(backup_root))
            try:
                shutil.move(str(payload_dir), str(live_root))
            except Exception:
                if live_root.exists() and _is_strictly_under(live_root, runtime_dir):
                    shutil.rmtree(live_root, ignore_errors=True)
                if had_existing_live and backup_root.exists():
                    try:
                        shutil.move(str(backup_root), str(live_root))
                    except OSError:
                        LOGGER.exception('Failed to roll back runtime component %s after update failure.', component_name)
                raise
            _clear_legacy_runtime_entries(runtime_dir, cleanup_patterns)
            if backup_root.exists() and _is_strictly_under(backup_root, runtime_dir):
                shutil.rmtree(backup_root, ignore_errors=True)
            if _is_strictly_under(payload_dir.parent, pending_base):
                try:
                    shutil.rmtree(payload_dir.parent, ignore_errors=False)
                except OSError:
                    pass
            if _is_strictly_under(manifest_path, pending_base) and manifest_path.exists():
                manifest_path.unlink(missing_ok=True)
            applied.append(component_name)

        pending_root = runtime_pending_root(runtime_dir)
        if pending_root.exists():
            try:
                if not any(pending_root.iterdir()):
                    pending_root.rmdir()
            except OSError:
                pass
        seen: set[str] = set()
        ordered: list[str] = []
        for component_name in [*recovered_components, *normalized_components, *sanitized_components, *applied]:
            if component_name not in seen:
                seen.add(component_name)
                ordered.append(component_name)
        return ordered


def clear_runtime_component_registry(runtime_dir: Path, component_id: str, *, lock_timeout: float = 60.0) -> list[Path]:
    runtime_dir = Path(runtime_dir)
    if not runtime_dir.exists() or not runtime_dir.is_dir():
        return []
    component_name = normalize_runtime_component_id(component_id)
    registry_path = runtime_component_registry_path(runtime_dir)
    with _runtime_update_lock(runtime_dir, timeout=lock_timeout):
        registry = load_runtime_component_registry(runtime_dir)
        removed_roots: list[Path] = []
        payload = registry.pop(component_name, None)
        if payload:
            raw_path = str(payload.get('path') or '').strip()
            if raw_path:
                candidate = Path(raw_path)
                if not candidate.is_absolute():
                    candidate = runtime_dir / raw_path
                try:
                    resolved_candidate = candidate.resolve()
                except OSError:
                    resolved_candidate = None
                if resolved_candidate is not None and _is_strictly_under(resolved_candidate, runtime_dir):
                    removed_roots.append(resolved_candidate)
                else:
                    LOGGER.warning('Ignored out-of-root runtime component path during registry clear: %s', raw_path)
        if registry:
            registry_path.write_text(json.dumps(registry, ensure_ascii=True, indent=2), encoding='utf-8')
        else:
            registry_path.unlink(missing_ok=True)
        return removed_roots


def ensure_runtime_layout(runtime_dir: Path) -> list[str]:
    return apply_pending_runtime_updates(runtime_dir)
