from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any


PROBES: dict[str, dict[str, object]] = {
    'torch': {'import_name': 'torch', 'required_entries': ['__init__.py']},
    'numpy': {
        'import_name': 'numpy',
        'required_entries': ['__init__.py', '_core'],
        'attribute': '__version__',
        'submodules': ['numpy.core.multiarray'],
    },
    'scipy': {'import_name': 'scipy', 'required_entries': ['__init__.py', 'linalg']},
    'sentence_transformers': {
        'import_name': 'sentence_transformers',
        'required_entries': ['__init__.py'],
        'attribute': 'SentenceTransformer',
    },
    'transformers': {
        'import_name': 'transformers',
        'required_entries': ['__init__.py', 'utils'],
        'submodules': ['transformers.utils'],
    },
    'huggingface_hub': {
        'import_name': 'huggingface_hub',
        'required_entries': ['__init__.py', 'hf_api.py'],
        'submodules': ['huggingface_hub.hf_api'],
    },
    'safetensors': {'import_name': 'safetensors', 'required_entries': ['__init__.py']},
    'lancedb': {'import_name': 'lancedb', 'required_entries': ['__init__.py']},
    'onnxruntime': {'import_name': 'onnxruntime', 'required_entries': ['__init__.py']},
    'pyarrow': {
        'import_name': 'pyarrow',
        'required_entries': ['__init__.py'],
        'submodules': ['pyarrow.lib'],
    },
    'pandas': {'import_name': 'pandas', 'required_entries': ['__init__.py'], 'attribute': '__version__'},
}


def _utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')


_WRITE_TMP_SEQ = 0
_WRITE_TMP_LOCK = threading.Lock()


def _next_tmp_path(path: Path) -> Path:
    global _WRITE_TMP_SEQ
    with _WRITE_TMP_LOCK:
        _WRITE_TMP_SEQ += 1
        seq = _WRITE_TMP_SEQ
    return path.with_name(f'.{path.name}.{os.getpid()}.{seq}.tmp')


def _atomic_replace_json(
    path: Path,
    payload: dict[str, Any],
    *,
    retry_delays: tuple[float, ...],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    tmp_path = _next_tmp_path(path)
    try:
        tmp_path.write_text(serialized, encoding='utf-8')
        last_exc: OSError | None = None
        for attempt in range(len(retry_delays) + 1):
            try:
                os.replace(tmp_path, path)
                return
            except (PermissionError, OSError) as exc:
                last_exc = exc
                if attempt >= len(retry_delays):
                    raise
                time.sleep(retry_delays[attempt])
        if last_exc is not None:
            raise last_exc
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write critical metadata/result JSON atomically; propagate persistent errors."""
    _atomic_replace_json(path, payload, retry_delays=(0.02, 0.04, 0.08, 0.12, 0.20))


def _write_progress_json(path: Path, payload: dict[str, Any]) -> tuple[bool, str]:
    """Write non-critical progress snapshot atomically with bounded retries.

    Transient Windows sharing conflicts (e.g. WinError 5/32 while a reader or
    scanner holds the target) must not abort the download or installation.
    """
    try:
        _atomic_replace_json(path, payload, retry_delays=(0.015, 0.03, 0.06, 0.10))
        return True, ''
    except OSError as exc:
        return False, f'{type(exc).__name__}: {exc}'


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _print(message: str) -> None:
    print(message, flush=True)


def _merged_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    merged_env = dict(os.environ)
    merged_env['PIP_DISABLE_PIP_VERSION_CHECK'] = '1'
    merged_env['PYTHONNOUSERSITE'] = '1'
    if extra:
        merged_env.update(extra)
    return merged_env


def _run_live(
    args: list[str],
    *,
    env: dict[str, str] | None = None,
    timeout: int = 1800,
    heartbeat_message: str = '',
) -> subprocess.CompletedProcess[str]:
    process = subprocess.Popen(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors='replace',
        bufsize=1,
        env=_merged_env(env),
    )
    lines: list[str] = []
    line_queue: queue.Queue[str | None] = queue.Queue()

    def _pump_stdout() -> None:
        try:
            if process.stdout is not None:
                for line in iter(process.stdout.readline, ''):
                    line_queue.put(line)
        except (OSError, ValueError):
            pass
        finally:
            line_queue.put(None)

    reader = threading.Thread(target=_pump_stdout, daemon=True)
    reader.start()

    started_at = time.monotonic()
    last_output_at = started_at
    last_heartbeat_at = started_at
    eof_reached = False
    try:
        while True:
            try:
                item = line_queue.get(timeout=0.2)
            except queue.Empty:
                item = ''
            if item is None:
                eof_reached = True
            elif item:
                last_output_at = time.monotonic()
                lines.append(item)
                text = item.rstrip()
                if text:
                    _print(text)
                continue

            now = time.monotonic()
            if eof_reached and process.poll() is not None:
                break
            if heartbeat_message and now - last_output_at >= 5 and now - last_heartbeat_at >= 5:
                _print(heartbeat_message)
                last_heartbeat_at = now
            if now - started_at > timeout:
                process.kill()
                process.wait(timeout=5)
                raise TimeoutError(f'Command timed out after {timeout} seconds: {" ".join(args)}')
            if eof_reached and process.poll() is None:
                process.wait(timeout=max(0.1, min(1.0, timeout - (now - started_at))))
        return subprocess.CompletedProcess(args, process.returncode or 0, ''.join(lines), '')
    finally:
        if process.stdout is not None:
            try:
                process.stdout.close()
            except OSError:
                pass
        reader.join(timeout=1.0)


def _ensure_pip() -> None:
    try:
        import pip  # type: ignore # noqa: F401
    except Exception:
        completed = _run_live([sys.executable, '-Im', 'ensurepip', '--upgrade'], timeout=600)
        if completed.returncode != 0:
            raise RuntimeError(
                'Failed to bootstrap pip for bundled Python.\n'
                + (completed.stdout or '')
                + '\n'
                + (completed.stderr or '')
            )


def _load_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise RuntimeError(f'Invalid runtime manifest payload: {path}')
    payload.setdefault('manifest_path', str(path))
    return payload


def _is_strictly_under(candidate: Path, root: Path) -> bool:
    try:
        root_resolved = root.resolve()
        candidate_resolved = candidate.resolve()
        return candidate_resolved != root_resolved and candidate_resolved.is_relative_to(root_resolved)
    except (OSError, ValueError):
        return False


def _registered_component_root(runtime_root: Path, component_name: str) -> Path | None:
    registry_path = runtime_root / '_runtime_components.json'
    if registry_path.exists():
        try:
            registry = json.loads(registry_path.read_text(encoding='utf-8'))
        except Exception:
            registry = {}
        entry = registry.get(component_name) if isinstance(registry, dict) else None
        if isinstance(entry, dict):
            raw_path = str(entry.get('path') or '').strip()
            if raw_path:
                candidate = Path(raw_path)
                if not candidate.is_absolute():
                    candidate = runtime_root / candidate
                if _is_strictly_under(candidate, runtime_root) and candidate.exists() and candidate.is_dir():
                    return candidate.resolve()

    components_root = runtime_root / 'components'
    canonical = components_root / component_name
    if canonical.exists() and canonical.is_dir():
        return canonical.resolve()
    candidates = sorted(
        (
            item
            for item in components_root.glob(f'{component_name}-*')
            if item.exists() and item.is_dir()
        ),
        key=lambda item: (item.stat().st_mtime_ns, item.name),
        reverse=True,
    )
    if candidates:
        return candidates[0].resolve()
    return None


def _runtime_payload_has_modules(root: Path, module_names: list[str]) -> bool:
    return bool(module_names) and all((root / module_name).exists() for module_name in module_names)


def _runtime_payload_was_validated(root: Path) -> bool:
    marker = root / '_runtime_validation.json'
    if not marker.exists():
        return False
    try:
        payload = json.loads(marker.read_text(encoding='utf-8'))
    except Exception:
        return False
    return isinstance(payload, dict) and bool(payload.get('validated'))


def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _manifest_sha256(manifest: dict[str, Any]) -> str:
    manifest_path_raw = str(manifest.get('manifest_path') or '').strip()
    if manifest_path_raw:
        manifest_path = Path(manifest_path_raw)
        if manifest_path.exists() and manifest_path.is_file():
            try:
                return _sha256(manifest_path)
            except OSError:
                pass
    canonical = json.dumps(manifest, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def _manifest_expected_torch_spec(manifest: dict[str, Any]) -> dict[str, Any]:
    profile = str(manifest.get('profile') or '').strip().lower()
    required_modules = {str(item).strip().lower() for item in (manifest.get('required_modules') or []) if str(item).strip()}
    expected_version = ''
    for collection_key in ('requirements', 'artifacts'):
        for entry in (manifest.get(collection_key) or []):
            if not isinstance(entry, dict):
                continue
            name = str(entry.get('name') or '').strip().lower().replace('_', '-')
            requirement = str(entry.get('requirement') or '').strip()
            if not name and '==' in requirement:
                name = requirement.split('==', 1)[0].strip().lower().replace('_', '-')
            if name != 'torch':
                continue
            version = str(entry.get('version') or '').strip()
            if not version and '==' in requirement:
                version = requirement.split('==', 1)[1].strip()
            if version:
                expected_version = version
                break
        if expected_version:
            break
    torch_required = bool(expected_version or 'torch' in required_modules)
    expected_flavor = ''
    lowered_version = expected_version.lower()
    if '+cu' in lowered_version:
        expected_flavor = 'cuda'
    elif '+cpu' in lowered_version:
        expected_flavor = 'cpu'
    elif torch_required and profile in {'cuda', 'cpu'}:
        expected_flavor = profile
    return {
        'required': torch_required,
        'version': expected_version,
        'flavor': expected_flavor,
        'profile': profile,
    }


def _parse_torch_version_py(version_py: Path) -> tuple[str, str]:
    if not version_py.exists() or not version_py.is_file():
        return '', ''
    try:
        text = version_py.read_text(encoding='utf-8', errors='replace')
    except OSError:
        return '', ''
    version_match = re.search(r'''^\s*__version__\s*=\s*['"]([^'"]+)['"]''', text, re.MULTILINE)
    cuda_match = re.search(r'''^\s*cuda\s*=\s*(?:['"]([^'"]+)['"]|(None))''', text, re.MULTILINE)
    version = version_match.group(1).strip() if version_match else ''
    cuda_build = ''
    if cuda_match and cuda_match.group(1):
        cuda_build = cuda_match.group(1).strip()
    return version, cuda_build


def _inspect_torch_dist_info_version(root: Path) -> str:
    dist_dirs = sorted(
        (item for item in root.glob('torch-*.dist-info') if item.is_dir()),
        key=lambda item: item.name,
    )
    for dist_dir in dist_dirs:
        metadata_path = dist_dir / 'METADATA'
        if metadata_path.exists() and metadata_path.is_file():
            try:
                for line in metadata_path.read_text(encoding='utf-8', errors='replace').splitlines():
                    if line.lower().startswith('version:'):
                        version = line.split(':', 1)[1].strip()
                        if version:
                            return version
            except OSError:
                pass
        match = re.match(r'^torch-(.+)\.dist-info$', dist_dir.name, re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return ''


def _inspect_installed_torch(root: Path) -> dict[str, str]:
    file_version, file_cuda = _parse_torch_version_py(root / 'torch' / 'version.py')
    dist_version = _inspect_torch_dist_info_version(root)
    version = file_version or dist_version
    cuda_build = file_cuda
    lowered = version.lower()
    if not cuda_build and '+cu' in lowered:
        cuda_match = re.search(r'\+cu([0-9]+)', lowered)
        if cuda_match:
            cuda_build = cuda_match.group(1)
    flavor = ''
    if cuda_build or '+cu' in lowered:
        flavor = 'cuda'
    elif version:
        flavor = 'cpu'
    return {
        'version': version,
        'cuda_build': cuda_build,
        'dist_version': dist_version,
        'flavor': flavor,
    }


def _check_repair_compatibility(
    manifest: dict[str, Any],
    *,
    runtime_root: Path,
    source_root: Path,
    inherit_component: str,
) -> tuple[bool, str]:
    target_profile = str(manifest.get('profile') or '').strip().lower()
    torch_spec = _manifest_expected_torch_spec(manifest)

    validation_meta = _read_json_dict(source_root / '_runtime_validation.json')
    manifest_meta = _read_json_dict(source_root / '_runtime_manifest.json')
    registry = _read_json_dict(runtime_root / '_runtime_components.json')
    registry_entry = registry.get(inherit_component) if isinstance(registry.get(inherit_component), dict) else {}

    recorded_profiles = [
        ('validation', str(validation_meta.get('profile') or '').strip().lower()),
        ('manifest', str(manifest_meta.get('profile') or '').strip().lower()),
        ('registry', str(registry_entry.get('profile') or '').strip().lower()),
    ]
    if target_profile in {'cpu', 'cuda'}:
        for label, recorded in recorded_profiles:
            if recorded in {'cpu', 'cuda'} and recorded != target_profile:
                return False, f"existing {label} profile '{recorded}' does not match target profile '{target_profile}'"

    if torch_spec['required']:
        installed_torch = _inspect_installed_torch(source_root)
        actual_version = installed_torch['version']
        actual_dist_version = installed_torch['dist_version']
        actual_flavor = installed_torch['flavor']
        expected_version = str(torch_spec['version'] or '').strip()
        expected_flavor = str(torch_spec['flavor'] or '').strip()

        if not actual_version:
            return False, 'unable to determine installed torch version in existing runtime'
        if expected_version and actual_version.lower() != expected_version.lower():
            return False, f"installed torch '{actual_version}' does not match target '{expected_version}'"
        if expected_version and actual_dist_version and actual_dist_version.lower() != expected_version.lower():
            return False, f"installed torch dist-info '{actual_dist_version}' does not match target '{expected_version}'"
        if expected_flavor == 'cuda' and actual_flavor != 'cuda':
            return False, f"installed torch '{actual_version}' is not a CUDA build"
        if expected_flavor == 'cpu' and actual_flavor != 'cpu':
            return False, f"installed torch '{actual_version}' is not a CPU build"

    return True, ''


def _copy_or_link_file(source: str, destination: str) -> str:
    try:
        os.link(source, destination)
        return destination
    except OSError:
        return shutil.copy2(source, destination)


def _clone_runtime_payload(source_root: Path, payload_target: Path) -> None:
    excluded = {
        '.pending',
        'components',
        '_downloads',
        '_runtime_components.json',
        '_runtime_manifest.json',
        '_runtime_bootstrap.json',
        '_runtime_validation.json',
    }
    payload_target.mkdir(parents=True, exist_ok=True)
    for source in source_root.iterdir():
        if source.name in excluded:
            continue
        destination = payload_target / source.name
        if source.is_dir():
            shutil.copytree(
                source,
                destination,
                dirs_exist_ok=True,
                copy_function=_copy_or_link_file,
            )
        else:
            _copy_or_link_file(str(source), str(destination))


def _clear_payload_patterns(payload_target: Path, patterns: list[str]) -> None:
    for raw_pattern in patterns:
        pattern = str(raw_pattern or '').strip()
        if not pattern or '..' in pattern or '/' in pattern or '\\' in pattern:
            continue
        for candidate in list(payload_target.glob(pattern)):
            if not _is_strictly_under(candidate, payload_target):
                continue
            if candidate.is_dir():
                shutil.rmtree(candidate, ignore_errors=False)
            else:
                candidate.unlink(missing_ok=True)


def _prepare_repair_payload(
    manifest: dict[str, Any],
    *,
    runtime_root: Path,
    payload_target: Path,
) -> tuple[dict[str, Any], dict[str, str]]:
    repair = manifest.get('repair')
    if not isinstance(repair, dict):
        return manifest, {'install_mode': 'full'}
    inherit_component = str(repair.get('inherit_component') or '').strip().lower()
    repair_artifacts = [entry for entry in (repair.get('artifacts') or []) if isinstance(entry, dict)]
    minimum_modules = [str(item).strip() for item in (repair.get('minimum_existing_modules') or []) if str(item).strip()]
    if not inherit_component or not repair_artifacts:
        return manifest, {'install_mode': 'full'}
    source_root = _registered_component_root(runtime_root, inherit_component)
    if source_root is None and _runtime_payload_has_modules(runtime_root, minimum_modules):
        source_root = runtime_root.resolve()
    if source_root is None or source_root.resolve() == payload_target.resolve():
        return manifest, {'install_mode': 'full'}
    if not _runtime_payload_has_modules(source_root, minimum_modules):
        return manifest, {'install_mode': 'full'}
    if bool(repair.get('require_validated_existing')) and not _runtime_payload_was_validated(source_root):
        return manifest, {'install_mode': 'full', 'repair_fallback_reason': 'existing runtime is not validated'}

    compatible, reason = _check_repair_compatibility(
        manifest,
        runtime_root=runtime_root,
        source_root=source_root,
        inherit_component=inherit_component,
    )
    if not compatible:
        _print(f"[修复检查] 现有运行时不满足增量修复条件（{reason}），自动回退为完整安装。")
        return manifest, {'install_mode': 'full', 'repair_fallback_reason': reason}

    _clone_runtime_payload(source_root, payload_target)
    _clear_payload_patterns(
        payload_target,
        [str(item) for item in (repair.get('cleanup_patterns') or [])],
    )
    effective_manifest = dict(manifest)
    effective_manifest['artifacts'] = repair_artifacts
    return effective_manifest, {
        'install_mode': 'repair',
        'inherited_component': inherit_component,
        'inherited_root': str(source_root),
    }


def _source_sequence(manifest: dict[str, Any], requested_source: str) -> list[str]:
    profiles = dict(manifest.get('source_profiles') or {})
    normalized = (requested_source or 'official').strip().lower() or 'official'
    candidates = [normalized]
    for fallback in ('official', 'mirror'):
        if fallback not in candidates:
            candidates.append(fallback)
    return [candidate for candidate in candidates if candidate in profiles]


def _normalize_artifact_entry(entry: dict[str, Any]) -> dict[str, str]:
    filename = str(entry.get('filename') or '').strip()
    if not filename:
        raise RuntimeError(f'Runtime manifest artifact is missing filename: {entry!r}')
    requirement = str(entry.get('requirement') or '').strip()
    if not requirement:
        name = str(entry.get('name') or '').strip()
        version = str(entry.get('version') or '').strip()
        if not name or not version:
            raise RuntimeError(f'Runtime manifest artifact is missing requirement/name/version: {entry!r}')
        requirement = f'{name}=={version}'
    payload = {
        'name': str(entry.get('name') or '').strip(),
        'version': str(entry.get('version') or '').strip(),
        'requirement': requirement,
        'filename': filename,
        'sha256': str(entry.get('sha256') or '').strip().lower(),
        'source_key': str(entry.get('source_key') or 'pypi').strip() or 'pypi',
    }
    if not payload['sha256']:
        raise RuntimeError(f'Runtime manifest artifact is missing sha256: {entry!r}')
    return payload


def _manifest_artifacts(manifest: dict[str, Any]) -> list[dict[str, str]]:
    artifacts = [entry for entry in (manifest.get('artifacts') or []) if isinstance(entry, dict)]
    if artifacts:
        return [_normalize_artifact_entry(entry) for entry in artifacts]
    requirements = []
    for entry in (manifest.get('requirements') or []):
        if not isinstance(entry, dict):
            continue
        requirement = str(entry.get('requirement') or '').strip()
        if not requirement:
            continue
        requirements.append(
            {
                'name': str(entry.get('name') or '').strip(),
                'version': str(entry.get('version') or '').strip(),
                'requirement': requirement,
                'filename': '',
                'sha256': '',
                'source_key': str(entry.get('source_key') or 'pypi').strip() or 'pypi',
            }
        )
    return requirements


class DiagnosticsTracker:
    def __init__(self, path: Path, payload: dict[str, Any]) -> None:
        self.path = path
        self.payload = payload
        self.flush_failures = 0
        self.consecutive_flush_failures = 0
        self.last_flush_error = ''
        self.flush()

    def flush(self) -> bool:
        ok, error = _write_progress_json(self.path, self.payload)
        if ok:
            if self.consecutive_flush_failures > 0:
                self.consecutive_flush_failures = 0
            return True
        self.flush_failures += 1
        self.consecutive_flush_failures += 1
        self.last_flush_error = error
        if self.flush_failures == 1 or self.flush_failures % 10 == 0:
            _print(
                f"[进度提示] 诊断进度文件暂时无法更新（第 {self.flush_failures} 次，不影响主安装流程）：{error}"
            )
        return False

    def stage(self, name: str, *, total: int | None = None, current_artifact: str = '') -> None:
        now = _utc_now()
        stages = list(self.payload.get('stages') or [])
        if stages and 'completed_at' not in stages[-1]:
            stages[-1]['completed_at'] = now
        stages.append({'name': name, 'started_at': now})
        self.payload['stages'] = stages
        self.payload['current_stage'] = name
        self.payload['current_artifact'] = current_artifact
        if total is not None:
            self.payload['artifacts_total'] = int(total)
        self.flush()

    def set_current_artifact(self, artifact_name: str) -> None:
        self.payload['current_artifact'] = artifact_name
        self.flush()

    def update_counts(self, *, downloaded: int | None = None, verified: int | None = None) -> None:
        if downloaded is not None:
            self.payload['artifacts_downloaded'] = int(downloaded)
        if verified is not None:
            self.payload['artifacts_verified'] = int(verified)
        self.flush()

    def set_download_attempts(self, attempts: list[dict[str, Any]]) -> None:
        self.payload['download_attempts'] = attempts
        self.flush()

    def set_downloaded_artifacts(self, artifacts: list[dict[str, Any]]) -> None:
        self.payload['downloaded_artifacts'] = artifacts
        self.flush()

    def finish_ok(self) -> None:
        stages = list(self.payload.get('stages') or [])
        now = _utc_now()
        if stages and 'completed_at' not in stages[-1]:
            stages[-1]['completed_at'] = now
        self.payload['stages'] = stages
        self.payload['status'] = 'ok'
        self.payload['completed_at'] = now
        self.flush()

    def finish_error(self, exc: Exception) -> None:
        stages = list(self.payload.get('stages') or [])
        now = _utc_now()
        if stages and 'completed_at' not in stages[-1]:
            stages[-1]['completed_at'] = now
        self.payload['stages'] = stages
        self.payload['status'] = 'error'
        self.payload['completed_at'] = now
        self.payload['error_type'] = type(exc).__name__
        self.payload['error_message'] = str(exc)
        self.payload['traceback'] = traceback.format_exc()
        self.flush()


def _download_command(
    *,
    requirement: str,
    source_config: dict[str, Any],
    target_dir: Path,
) -> list[str]:
    find_links = [str(item).strip() for item in (source_config.get('find_links') or []) if str(item).strip()]
    index_url = str(source_config.get('index_url') or '').strip()
    command = [
        sys.executable,
        '-Im',
        'pip',
        'download',
        '--dest',
        str(target_dir),
        '--only-binary=:all:',
        '--prefer-binary', '--timeout', '20', '--retries', '1',
        '--no-deps',
    ]
    if find_links and not index_url:
        command.append('--no-index')
    for find_link in find_links:
        command.extend(['--find-links', find_link])
    if index_url:
        command.extend(['--index-url', index_url])
    extra_index_urls = [str(item).strip() for item in (source_config.get('extra_index_urls') or []) if str(item).strip()]
    for extra_url in extra_index_urls:
        command.extend(['--extra-index-url', extra_url])
    command.append(requirement)
    return command


def _prune_wheelhouse(wheelhouse: Path, expected_filenames: set[str]) -> None:
    wheelhouse.mkdir(parents=True, exist_ok=True)
    for existing in wheelhouse.glob('*.whl'):
        if existing.name not in expected_filenames:
            existing.unlink(missing_ok=True)


def _artifact_sources(manifest, requested_source, artifact):
    profiles = manifest['source_profiles']
    key = artifact['source_key']
    official = profiles.get('official', {}).get(key, {}).get('index_url', '')
    if requested_source == 'mirror' and key == 'pytorch' and official.startswith('https://download.pytorch.org/whl/'):
        from urllib.parse import quote
        flavor = official.rstrip('/').split('/')[-1]
        for base in ('mirrors.aliyun.com/pytorch-wheels', 'mirrors.nju.edu.cn/pytorch/whl',
                     'mirrors.sjtug.sjtu.edu.cn/pytorch-wheels'):
            yield base.split('/')[0], {'find_links': []}, f"https://{base}/{flavor}/{quote(artifact['filename'])}"
    elif requested_source == 'mirror' and key == 'pypi':
        for base in ('pypi.tuna.tsinghua.edu.cn', 'mirrors.aliyun.com/pypi', 'mirrors.ustc.edu.cn/pypi'):
            yield base.split('/')[0], {'index_url': f'https://{base}/simple'}, artifact['requirement']
    for source in _source_sequence(manifest, requested_source):
        if source == 'mirror' and official.startswith(('https://pypi.org/', 'https://download.pytorch.org/')):
            continue
        yield source, profiles[source].get(key), artifact['requirement']
    if official.startswith('https://download.pytorch.org/whl/'):
        from urllib.parse import quote
        yield 'torch-direct', {'find_links': []}, official.rstrip('/') + '/' + quote(artifact['filename'])
    elif official == 'https://pypi.org/simple':
        # Bypass the simple index if it is inaccessible. Only accept the locked
        # wheel from the PyPI file host. Installation also checks its SHA256.
        import urllib.request
        import http.client
        try:
            name, version = artifact['filename'].split('-')[:2]
            with urllib.request.urlopen(f'https://pypi.org/pypi/{name}/{version}/json', timeout=12) as response:
                files = json.load(response)['urls']
            for item in files:
                if item['filename'] == artifact['filename'] and item['url'].startswith('https://files.pythonhosted.org/'):
                    yield 'pypi-direct', {'find_links': []}, item['url']
                    break
        except (OSError, ValueError, KeyError, http.client.HTTPException) as exc:
            _print(f'PyPI lookup failed: {exc}')


def _download_artifact(
    artifact: dict[str, str],
    *,
    manifest: dict[str, Any],
    requested_source: str,
    wheelhouse: Path,
    tracker: DiagnosticsTracker,
    current_index: int,
    total: int,
    attempts: list[dict[str, Any]],
) -> str:
    filename = artifact['filename']
    expected_sha = artifact['sha256']
    artifact_path = wheelhouse / filename
    tracker.set_current_artifact(filename)
    if artifact_path.exists():
        actual_sha = _sha256(artifact_path)
        if actual_sha == expected_sha:
            _print(f"[下载 {current_index}/{total}] 复用已缓存 wheel：{filename}")
            return ''
        artifact_path.unlink(missing_ok=True)
    last_error = ''
    chosen_source = ''
    for candidate_source, source_config, requirement in _artifact_sources(manifest, requested_source, artifact):
        if not source_config:
            continue
        staging_dir = wheelhouse.parent / f"_download-{current_index:03d}-{candidate_source}"
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        staging_dir.mkdir(parents=True, exist_ok=True)
        _print(f"[下载 {current_index}/{total}] {filename} <- {candidate_source}")
        command = _download_command(requirement=requirement, source_config=source_config, target_dir=staging_dir)
        completed = _run_live(
            command,
            timeout=7200,
            heartbeat_message=f"[下载 {current_index}/{total}] 仍在下载 {filename}，请稍候…",
        )
        attempt_payload = {
            'source_key': artifact['source_key'],
            'selected_source': requested_source,
            'attempt_source': candidate_source,
            'requirement': artifact['requirement'],
            'filename': filename,
            'command': completed.args,
            'returncode': completed.returncode,
            'stdout': completed.stdout,
        }
        attempts.append(attempt_payload)
        tracker.set_download_attempts(attempts)
        downloaded = staging_dir / filename
        if completed.returncode == 0 and downloaded.exists() and _sha256(downloaded) == expected_sha:
            shutil.move(str(downloaded), str(artifact_path))
            chosen_source = candidate_source
            shutil.rmtree(staging_dir, ignore_errors=True)
            break
        available = ', '.join(item.name for item in staging_dir.glob('*.whl'))
        last_error = (
            f"{(completed.stdout or '').strip()}\n"
            f"Expected wheel: {filename}. Downloaded: {available or 'none'}"
        ).strip()
        shutil.rmtree(staging_dir, ignore_errors=True)
    if not artifact_path.exists():
        raise RuntimeError(f'Failed to download runtime wheel {filename}: {last_error}')
    actual_sha = _sha256(artifact_path)
    if actual_sha != expected_sha:
        artifact_path.unlink(missing_ok=True)
        raise RuntimeError(
            f'Runtime wheel checksum mismatch for {filename}: expected {expected_sha}, got {actual_sha}'
        )
    return chosen_source


def _prepare_exact_wheelhouse(
    *,
    manifest: dict[str, Any],
    requested_source: str,
    wheelhouse: Path,
    tracker: DiagnosticsTracker,
) -> tuple[list[dict[str, Any]], str]:
    _ensure_pip()
    artifacts = _manifest_artifacts(manifest)
    exact_artifacts = [item for item in artifacts if item.get('filename')]
    if not exact_artifacts:
        raise RuntimeError('Runtime manifest does not define any exact wheel artifacts.')
    _prune_wheelhouse(wheelhouse, {item['filename'] for item in exact_artifacts})
    tracker.stage('download', total=len(exact_artifacts))
    attempts: list[dict[str, Any]] = []
    selected_sources: list[str] = []
    downloaded_count = 0
    verified_count = 0
    for index, artifact in enumerate(exact_artifacts, start=1):
        chosen_source = _download_artifact(
            artifact,
            manifest=manifest,
            requested_source=requested_source,
            wheelhouse=wheelhouse,
            tracker=tracker,
            current_index=index,
            total=len(exact_artifacts),
            attempts=attempts,
        )
        downloaded_count += 1
        tracker.update_counts(downloaded=downloaded_count)
        if chosen_source:
            selected_sources.append(chosen_source)
    tracker.stage('verify', total=len(exact_artifacts))
    verified_artifacts: list[dict[str, Any]] = []
    for index, artifact in enumerate(exact_artifacts, start=1):
        tracker.set_current_artifact(artifact['filename'])
        artifact_path = wheelhouse / artifact['filename']
        if not artifact_path.exists():
            raise RuntimeError(f"Runtime wheel is missing after download: {artifact['filename']}")
        actual_sha = _sha256(artifact_path)
        if actual_sha != artifact['sha256']:
            raise RuntimeError(
                f"Runtime wheel checksum mismatch for {artifact['filename']}: expected {artifact['sha256']}, got {actual_sha}"
            )
        verified_count += 1
        tracker.update_counts(downloaded=downloaded_count, verified=verified_count)
        verified_artifacts.append(
            {
                'filename': artifact_path.name,
                'size': artifact_path.stat().st_size,
                'sha256': actual_sha,
            }
        )
        _print(f"[校验 {index}/{len(exact_artifacts)}] {artifact_path.name}")
    tracker.set_downloaded_artifacts(verified_artifacts)
    unique_sources = list(dict.fromkeys(item for item in selected_sources if item))
    if not unique_sources:
        selected_source = requested_source
    elif len(unique_sources) == 1:
        selected_source = unique_sources[0]
    else:
        selected_source = 'mixed'
    return verified_artifacts, selected_source


def _offline_install(*, payload_target: Path, wheelhouse: Path, manifest: dict[str, Any], tracker: DiagnosticsTracker) -> subprocess.CompletedProcess[str]:
    artifacts = _manifest_artifacts(manifest)
    wheel_paths = [str((wheelhouse / artifact['filename']).resolve()) for artifact in artifacts if artifact.get('filename')]
    if not wheel_paths:
        raise RuntimeError('Runtime manifest does not provide installable wheel files.')
    tracker.stage('install', total=len(wheel_paths))
    _print(f"[安装] 正在把 {len(wheel_paths)} 个 wheel 离线安装到目标目录…")
    command = [
        sys.executable,
        '-Im',
        'pip',
        'install',
        '--upgrade',
        '--force-reinstall',
        '--ignore-installed',
        '--no-deps',
        '--no-index',
        '--target',
        str(payload_target),
        *wheel_paths,
    ]
    return _run_live(command, timeout=7200, heartbeat_message='[安装] 仍在写入 runtime 组件，请稍候…')


def _runtime_candidate_paths(runtime_dir: Path, dll_dir: Path | None) -> list[Path]:
    candidates = [
        runtime_dir,
        runtime_dir / 'bin',
        runtime_dir / 'pyarrow.libs',
        runtime_dir / 'numpy.libs',
        runtime_dir / 'scipy.libs',
        runtime_dir / 'torch' / 'lib',
    ]
    if dll_dir is not None:
        candidates.append(dll_dir)
    unique: list[Path] = []
    for candidate in candidates:
        if not candidate.exists():
            continue
        resolved = candidate.resolve()
        if resolved not in unique:
            unique.append(resolved)
    return unique


def _collect_origins(module: object) -> list[Path]:
    origins: list[Path] = []
    module_file = getattr(module, '__file__', None)
    if module_file:
        origins.append(Path(str(module_file)).resolve())
    module_path = getattr(module, '__path__', None)
    if module_path:
        for entry in module_path:
            origins.append(Path(str(entry)).resolve())
    unique: list[Path] = []
    for origin in origins:
        if origin not in unique:
            unique.append(origin)
    return unique


def _is_under_runtime(runtime_root: Path, candidate: Path) -> bool:
    try:
        candidate.resolve().relative_to(runtime_root.resolve())
        return True
    except Exception:
        return False


_VALIDATION_SUBPROCESS_SCRIPT = r"""
import importlib
import json
import os
import re
import sys
from pathlib import Path


def _collect_origins(module):
    origins = []
    module_file = getattr(module, '__file__', None)
    if module_file:
        origins.append(Path(str(module_file)).resolve())
    module_path = getattr(module, '__path__', None)
    if module_path:
        for entry in module_path:
            origins.append(Path(str(entry)).resolve())
    unique = []
    for origin in origins:
        if origin not in unique:
            unique.append(origin)
    return unique


def _is_under_runtime(runtime_root, candidate):
    try:
        candidate.resolve().relative_to(runtime_root.resolve())
        return True
    except Exception:
        return False


def main():
    raw_stdin = sys.stdin.buffer.read().decode('utf-8')
    spec = json.loads(raw_stdin)
    payload_target = Path(spec['payload_target']).resolve()
    candidate_paths = [Path(item).resolve() for item in spec['candidate_paths']]
    probes = spec['probes']
    required = spec['required_modules']
    torch_spec = spec['torch_spec']

    for candidate in reversed(candidate_paths):
        sys.path.insert(0, str(candidate))
        if hasattr(os, 'add_dll_directory'):
            try:
                os.add_dll_directory(str(candidate))
            except OSError:
                pass
    if candidate_paths:
        os.environ['PATH'] = os.pathsep.join([str(item) for item in candidate_paths] + [os.environ.get('PATH', '')])

    failures = []
    validated_modules = []
    torch_version = ''
    torch_cuda_build = ''
    torch_module = None

    for module_name in required:
        probe = probes.get(module_name, {'import_name': module_name, 'required_entries': [], 'submodules': []})
        package_root = payload_target / module_name
        missing_entry = ''
        for required_entry in probe.get('required_entries', []):
            if not (package_root / str(required_entry)).exists():
                missing_entry = str(required_entry)
                break
        if missing_entry:
            failures.append(f'{module_name}: staged files are incomplete (missing {missing_entry})')
            continue
        try:
            module = importlib.import_module(str(probe['import_name']))
            origins = _collect_origins(module)
            if not getattr(module, '__file__', None):
                raise ImportError('imported without __file__')
            if not origins or not all(_is_under_runtime(payload_target, origin) for origin in origins):
                raise ImportError('module resolved outside staged runtime payload')
            required_attr = str(probe.get('attribute') or '').strip()
            if required_attr and not getattr(module, required_attr, None):
                raise ImportError(f'missing required attribute {required_attr}')
            for submodule_name in probe.get('submodules', []):
                submodule = importlib.import_module(str(submodule_name))
                submodule_origins = _collect_origins(submodule)
                if not submodule_origins or not all(_is_under_runtime(payload_target, origin) for origin in submodule_origins):
                    raise ImportError(f'{submodule_name} resolved outside staged runtime payload')
            validated_modules.append(module_name)
            if module_name == 'torch':
                torch_module = module
        except Exception as exc:
            failures.append(f'{module_name}: {type(exc).__name__}: {exc}')

    if torch_spec.get('required') and torch_module is None and not any(item.startswith('torch:') for item in failures):
        try:
            torch_module = importlib.import_module('torch')
            origins = _collect_origins(torch_module)
            if not origins or not all(_is_under_runtime(payload_target, origin) for origin in origins):
                raise ImportError('torch resolved outside staged runtime payload')
        except Exception as exc:
            failures.append(f'torch: {type(exc).__name__}: {exc}')

    if torch_module is not None:
        torch_version = str(getattr(torch_module, '__version__', '') or '').strip()
        torch_version_info = getattr(torch_module, 'version', None)
        torch_cuda_build = str(getattr(torch_version_info, 'cuda', '') or '').strip()
        expected_version = str(torch_spec.get('version') or '').strip()
        expected_flavor = str(torch_spec.get('flavor') or '').strip()
        lowered_actual = torch_version.lower()

        if expected_version and lowered_actual != expected_version.lower():
            failures.append(
                f"torch: version mismatch (expected '{expected_version}', got '{torch_version or 'unknown'}')"
            )
        if expected_flavor == 'cuda':
            if not torch_cuda_build or '+cpu' in lowered_actual:
                failures.append(
                    f"torch: CUDA build required (expected '{expected_version or 'cuda'}', got version='{torch_version}', cuda='{torch_cuda_build or 'None'}')"
                )
        elif expected_flavor == 'cpu':
            if torch_cuda_build or '+cu' in lowered_actual:
                failures.append(
                    f"torch: CPU build required (expected '{expected_version or 'cpu'}', got version='{torch_version}', cuda='{torch_cuda_build or 'None'}')"
                )

    result = {
        'ok': not failures,
        'failures': failures,
        'validated_modules': validated_modules,
        'torch_version': torch_version,
        'torch_cuda_build': torch_cuda_build,
    }
    print(json.dumps(result, ensure_ascii=True))


if __name__ == '__main__':
    main()
"""


def _validate_runtime(payload_target: Path, manifest: dict[str, Any], dll_dir: Path | None) -> dict[str, Any]:
    required = [str(item).strip() for item in (manifest.get('required_modules') or []) if str(item).strip()]
    candidate_paths = _runtime_candidate_paths(payload_target, dll_dir)
    torch_spec = _manifest_expected_torch_spec(manifest)
    torch_dist_version = _inspect_torch_dist_info_version(payload_target) if torch_spec['required'] else ''

    spec_payload = {
        'payload_target': str(payload_target.resolve()),
        'candidate_paths': [str(item) for item in candidate_paths],
        'probes': PROBES,
        'required_modules': required,
        'torch_spec': torch_spec,
    }
    completed = subprocess.run(
        [sys.executable, '-I', '-c', _VALIDATION_SUBPROCESS_SCRIPT],
        input=json.dumps(spec_payload, ensure_ascii=True).encode('utf-8'),
        capture_output=True,
        timeout=300,
        env=_merged_env(),
    )
    stdout_text = (completed.stdout or b'').decode('utf-8', errors='replace')
    stderr_text = (completed.stderr or b'').decode('utf-8', errors='replace')
    if completed.returncode != 0:
        detail = (stderr_text or stdout_text or '').strip()
        raise RuntimeError(f'Runtime validation subprocess failed (exit {completed.returncode}): {detail}')

    raw_output = stdout_text.strip().splitlines()
    if not raw_output:
        raise RuntimeError('Runtime validation subprocess produced no output.')
    try:
        report = json.loads(raw_output[-1])
    except Exception as exc:
        raise RuntimeError(f'Runtime validation subprocess returned invalid JSON: {stdout_text!r}') from exc

    failures = [str(item) for item in (report.get('failures') or []) if str(item).strip()]
    expected_version = str(torch_spec.get('version') or '').strip()
    if torch_spec['required'] and expected_version and torch_dist_version:
        if torch_dist_version.lower() != expected_version.lower():
            failures.append(
                f"torch: dist-info version mismatch (expected '{expected_version}', got '{torch_dist_version}')"
            )

    if failures:
        raise RuntimeError('Runtime validation failed:\n' + '\n'.join(failures))

    return {
        'validated_modules': list(report.get('validated_modules') or []),
        'torch_version': str(report.get('torch_version') or ''),
        'torch_cuda_build': str(report.get('torch_cuda_build') or ''),
        'torch_dist_version': torch_dist_version,
    }


def _write_bootstrap_metadata(payload_target: Path) -> dict[str, Any]:
    dll_dir = Path(sys.executable).resolve().parent
    payload = {
        'python_exe': str(Path(sys.executable).resolve()),
        'python_version': sys.version.split()[0],
        'stdlib': '',
        'platstdlib': '',
        'dll_dir': str(dll_dir),
        'python_home': str(Path(sys.executable).resolve().parent),
    }
    _write_json(payload_target / '_runtime_bootstrap.json', payload)
    return payload


def _write_validation_metadata(
    payload_target: Path,
    *,
    profile: str,
    component: str,
    manifest_sha256: str,
    install_mode: str,
    validation_info: dict[str, Any],
) -> dict[str, Any]:
    payload = {
        'validated': True,
        'validated_at': _utc_now(),
        'profile': profile,
        'component': component,
        'manifest_sha256': manifest_sha256,
        'install_mode': install_mode,
        'torch_version': str(validation_info.get('torch_version') or ''),
        'torch_cuda_build': str(validation_info.get('torch_cuda_build') or ''),
        'torch_dist_version': str(validation_info.get('torch_dist_version') or ''),
    }
    _write_json(payload_target / '_runtime_validation.json', payload)
    return payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Download and install Caelune Runtime components into an isolated payload target.')
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--profile', required=True)
    parser.add_argument('--component', required=True)
    parser.add_argument('--source', default='official')
    parser.add_argument('--runtime-root', required=True)
    parser.add_argument('--payload-target', required=True)
    parser.add_argument('--wheelhouse', required=True)
    parser.add_argument('--diagnostics-path', required=True)
    parser.add_argument('--result-path', required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest_path = Path(args.manifest).resolve()
    runtime_root = Path(args.runtime_root).resolve()
    payload_target = Path(args.payload_target).resolve()
    wheelhouse = Path(args.wheelhouse).resolve()
    diagnostics_path = Path(args.diagnostics_path).resolve()
    result_path = Path(args.result_path).resolve()
    diagnostics: dict[str, Any] = {
        'reported_at': _utc_now(),
        'status': 'running',
        'profile': args.profile,
        'component': args.component,
        'requested_source': args.source,
        'runtime_root': str(runtime_root),
        'payload_target': str(payload_target),
        'wheelhouse': str(wheelhouse),
        'manifest_path': str(manifest_path),
        'python_exe': str(Path(sys.executable).resolve()),
        'python_version': sys.version.split()[0],
        'current_stage': 'initializing',
        'current_artifact': '',
        'artifacts_total': 0,
        'artifacts_downloaded': 0,
        'artifacts_verified': 0,
        'stages': [],
    }
    tracker = DiagnosticsTracker(diagnostics_path, diagnostics)
    try:
        tracker.stage('read_manifest')
        full_manifest = _load_manifest(manifest_path)
        manifest_digest = _manifest_sha256(full_manifest)
        diagnostics['manifest'] = {
            'schema_version': full_manifest.get('schema_version'),
            'profile': full_manifest.get('profile'),
            'component': full_manifest.get('component'),
            'python_tag': full_manifest.get('python_tag'),
            'platform_tag': full_manifest.get('platform_tag'),
            'sha256': manifest_digest,
        }
        tracker.flush()

        if payload_target.exists():
            shutil.rmtree(payload_target, ignore_errors=True)
        payload_target.mkdir(parents=True, exist_ok=True)

        effective_manifest, install_context = _prepare_repair_payload(
            full_manifest,
            runtime_root=runtime_root,
            payload_target=payload_target,
        )
        diagnostics.update(install_context)
        tracker.flush()
        wheelhouse.mkdir(parents=True, exist_ok=True)

        artifacts, selected_source = _prepare_exact_wheelhouse(
            manifest=effective_manifest,
            requested_source=args.source,
            wheelhouse=wheelhouse,
            tracker=tracker,
        )
        diagnostics['selected_source'] = selected_source
        tracker.flush()

        completed = _offline_install(payload_target=payload_target, wheelhouse=wheelhouse, manifest=effective_manifest, tracker=tracker)
        diagnostics['install_stdout'] = completed.stdout
        diagnostics['install_stderr'] = completed.stderr
        diagnostics['install_returncode'] = completed.returncode
        if completed.returncode != 0:
            raise RuntimeError(
                'Runtime offline installation failed.\n'
                + (completed.stdout or '')
                + '\n'
                + (completed.stderr or '')
            )

        tracker.stage('validate')
        _print('[验证] 正在校验模块是否能从目标 runtime 目录正确导入…')
        # Remove any inherited validation marker before running fresh validation.
        (payload_target / '_runtime_validation.json').unlink(missing_ok=True)
        bootstrap_payload = _write_bootstrap_metadata(payload_target)
        _write_json(
            payload_target / '_runtime_manifest.json',
            {
                'profile': args.profile,
                'component': args.component,
                'selected_source': selected_source,
                'manifest_path': str(manifest_path),
                'manifest_sha256': manifest_digest,
                'install_mode': install_context.get('install_mode', 'full'),
                'requirements': list(full_manifest.get('requirements') or []),
                'artifacts': list(full_manifest.get('artifacts') or []),
                'downloaded_artifacts': artifacts,
            },
        )
        validation_info = _validate_runtime(payload_target, full_manifest, Path(str(bootstrap_payload['dll_dir'])).resolve())
        validation_payload = _write_validation_metadata(
            payload_target,
            profile=args.profile,
            component=args.component,
            manifest_sha256=manifest_digest,
            install_mode=str(install_context.get('install_mode') or 'full'),
            validation_info=validation_info,
        )
        diagnostics['validation'] = validation_payload
        result_payload = {
            'status': 'ok',
            'driver_validated': True,
            'registration_completed': False,
            'profile': args.profile,
            'component': args.component,
            'selected_source': selected_source,
            'runtime_root': str(runtime_root),
            'payload_target': str(payload_target),
            'wheelhouse': str(wheelhouse),
            'manifest_path': str(manifest_path),
            'manifest_sha256': manifest_digest,
            'torch_version': validation_payload['torch_version'],
            'torch_cuda_build': validation_payload['torch_cuda_build'],
            'cleanup_patterns': list(full_manifest.get('cleanup_patterns') or []),
            'required_modules': list(full_manifest.get('required_modules') or []),
            'downloaded_artifacts': artifacts,
            'bootstrap': bootstrap_payload,
            'validation': validation_payload,
            **install_context,
        }
        tracker.finish_ok()
        _write_json(result_path, result_payload)
        _print('Runtime validation succeeded.')
        _print('Runtime component was installed successfully.')
        return 0
    except Exception as exc:
        tracker.finish_error(exc)
        _write_json(
            result_path,
            {
                'status': 'error',
                'error_type': type(exc).__name__,
                'error_message': str(exc),
                'diagnostics_path': str(diagnostics_path),
            },
        )
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
