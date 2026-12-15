from __future__ import annotations

import gc
import logging
import math
import os
import sys
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from .canary_backend import CANARY_RERANKER_MODEL_ID, is_canary_reranker_model, rerank_score_tensor
from .config import AppConfig, DataPaths
from .errors import RuntimeDependencyError
from .models import RerankOutcome, SearchHit
from .resource_pacing import MemoryPacer
from .vector_index import (
    _clear_cuda_cache,
    _configure_huggingface_environment,
    _normalize_model_dir_name,
    _query_memory_pressure_snapshot,
    _runtime_import_environment,
    _torch_cuda_peak_memory,
    _torch_cuda_reset_peak_memory,
    _torch_cuda_synchronize,
    build_repo_download_guidance_context,
    detect_acceleration,
    download_hf_repo_snapshot,
    get_session_rerank_score,
    hf_repo_cache_dir,
    mark_semantic_query_cuda_memory_failure,
    mark_semantic_query_reranker_failure,
    resolve_vector_device,
    runtime_transformers_compatibility_issue,
    semantic_query_reranker_failure_message,
    semantic_query_reranker_failure_reason,
    semantic_query_session_active,
    set_session_rerank_scores,
)

RERANK_LENGTH_BUCKET_ENV = 'OMNICLIP_RERANK_LENGTH_BUCKET'
RERANK_EXACT_DEDUP_ENV = 'OMNICLIP_RERANK_EXACT_DEDUP'


def rerank_length_bucket_enabled() -> bool:
    raw = os.environ.get(RERANK_LENGTH_BUCKET_ENV)
    if raw is None or not str(raw).strip():
        return True
    return str(raw).strip().lower() not in {'0', 'false', 'off', 'no'}


def rerank_exact_dedup_enabled() -> bool:
    return str(os.environ.get(RERANK_EXACT_DEDUP_ENV, '0') or '0').strip() == '1'

GIB = 1024**3
MIB = 1024**2
_RERANKER_FALLBACK_WEIGHT_BYTES = 2 * GIB
_RERANKER_COMMIT_WEIGHT_FACTOR = 1.5
_RERANKER_PHYSICAL_WEIGHT_FACTOR = 1.1
_RERANKER_CUDA_WEIGHT_FACTOR = 1.15
_RERANKER_COMMIT_RESERVE_BYTES = 768 * MIB
_RERANKER_PHYSICAL_RESERVE_BYTES = 512 * MIB
_RERANKER_CUDA_RESERVE_BYTES = 512 * MIB
_RERANKER_WARM_COMMIT_RESERVE_BYTES = 256 * MIB
_RERANKER_WARM_PHYSICAL_RESERVE_BYTES = 256 * MIB
_RERANKER_WARM_CUDA_RESERVE_BYTES = 256 * MIB
_RERANKER_MIN_ACTIVATION_BYTES = 256 * MIB
_RERANKER_MAX_ACTIVATION_BYTES = 1 * GIB
LOGGER = logging.getLogger(__name__)
_RERANKER_MODEL_CACHE: dict[tuple[str, str], object] = {}


def _classify_reranker_exception(exc: Exception) -> tuple[str, str, str]:
    error_class = type(exc).__name__
    error_message = str(exc).strip()
    compatibility_issue = runtime_transformers_compatibility_issue()
    if (
        error_class == 'AttributeError'
        and "'dict' object has no attribute 'model_type'" in error_message
        and compatibility_issue
    ):
        return (
            'reranker_runtime_incompatible',
            'RuntimeCompatibilityError',
            f'{compatibility_issue} Original error: {error_message}',
        )
    return 'reranker_execution_failed', error_class, error_message


@dataclass(frozen=True, slots=True)
class RerankerResourceDecision:
    allowed: bool
    reason: str
    error_class: str
    error_message: str
    current: dict[str, object]
    required: dict[str, object]


def _reranker_weight_bytes(local_dir: Path) -> int:
    """Measure model weights without counting duplicate formats twice."""
    try:
        safetensors = [
            path
            for path in local_dir.rglob('*.safetensors')
            if path.is_file()
        ]
        candidates = safetensors or [
            path
            for path in local_dir.rglob('*.bin')
            if path.is_file() and (
                path.name == 'pytorch_model.bin'
                or path.name.startswith('pytorch_model-')
            )
        ]
        return sum(max(int(path.stat().st_size), 0) for path in candidates)
    except OSError:
        return 0


def _driver_can_try_shared_memory(decision: RerankerResourceDecision) -> bool:
    # Leave a reserve on both host budgets. Windows/driver policy can still
    # decline the allocation, so normal CUDA failure handling remains active.
    if sys.platform != 'win32' or decision.reason != 'low-cuda-memory':
        return False
    current, required = decision.current, decision.required
    deficit = required['min_cuda_free_bytes'] - current['cuda_free_bytes']
    # Keep at least 4 GiB outside the spill estimate for Windows and other apps.
    return (current.get('available_physical_bytes', 0) >= max(4 * GIB, required['min_physical_available_bytes'] + GIB) + deficit
            and current.get('commit_headroom_bytes', 0) >= required['min_commit_headroom_bytes'] + deficit + GIB)


def _query_cuda_memory_snapshot(device: str) -> dict[str, object]:
    if not str(device or '').startswith('cuda'):
        return {}
    try:
        with _runtime_import_environment(component_id='semantic-core'):
            import torch
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        return {
            'cuda_free_bytes': max(int(free_bytes), 0),
            'cuda_total_bytes': max(int(total_bytes), 0),
        }
    except Exception:
        return {}


def _estimate_reranker_resource_requirements(
    local_dir: Path,
    *,
    batch_size: int,
    max_chars: int,
    already_loaded: bool = False,
) -> dict[str, object]:
    measured_weight_bytes = _reranker_weight_bytes(local_dir)
    weight_bytes = measured_weight_bytes or _RERANKER_FALLBACK_WEIGHT_BYTES
    activation_bytes = max(
        _RERANKER_MIN_ACTIVATION_BYTES,
        min(
            max(int(batch_size), 1)
            * max(int(max_chars), 256)
            * 64
            * 1024,
            _RERANKER_MAX_ACTIVATION_BYTES,
        ),
    )
    if already_loaded:
        min_commit = int(_RERANKER_WARM_COMMIT_RESERVE_BYTES + activation_bytes * 0.5)
        min_physical = int(_RERANKER_WARM_PHYSICAL_RESERVE_BYTES + activation_bytes * 0.5)
        min_cuda = int(_RERANKER_WARM_CUDA_RESERVE_BYTES + activation_bytes)
    else:
        min_commit = int(
            weight_bytes * _RERANKER_COMMIT_WEIGHT_FACTOR
            + _RERANKER_COMMIT_RESERVE_BYTES
            + activation_bytes * 0.5
        )
        min_physical = int(
            weight_bytes * _RERANKER_PHYSICAL_WEIGHT_FACTOR
            + _RERANKER_PHYSICAL_RESERVE_BYTES
            + activation_bytes * 0.5
        )
        min_cuda = int(
            weight_bytes * _RERANKER_CUDA_WEIGHT_FACTOR
            + _RERANKER_CUDA_RESERVE_BYTES
            + activation_bytes
        )
    return {
        'model_weight_bytes': int(weight_bytes),
        'model_weight_measured': bool(measured_weight_bytes),
        'model_already_loaded': bool(already_loaded),
        'min_commit_headroom_bytes': min_commit,
        'min_physical_available_bytes': min_physical,
        'min_cuda_free_bytes': min_cuda,
        'estimated_activation_bytes': int(activation_bytes),
    }


def _evaluate_reranker_resources(
    local_dir: Path,
    *,
    device: str,
    batch_size: int,
    max_chars: int,
    already_loaded: bool = False,
) -> RerankerResourceDecision:
    current = dict(_query_memory_pressure_snapshot())
    current.update(_query_cuda_memory_snapshot(device))
    required = _estimate_reranker_resource_requirements(
        local_dir,
        batch_size=batch_size,
        max_chars=max_chars,
        already_loaded=already_loaded,
    )
    checks = (
        (
            'commit_headroom_bytes',
            'min_commit_headroom_bytes',
            'low-commit-headroom',
            'LowCommitHeadroom',
            'Windows commit headroom',
        ),
        (
            'available_physical_bytes',
            'min_physical_available_bytes',
            'low-physical-memory',
            'LowPhysicalMemory',
            'available physical memory',
        ),
        (
            'cuda_free_bytes',
            'min_cuda_free_bytes',
            'low-cuda-memory',
            'LowCudaMemory',
            'free CUDA memory',
        ),
    )
    for current_key, required_key, reason, error_class, label in checks:
        current_bytes = int(current.get(current_key) or 0)
        required_bytes = int(required.get(required_key) or 0)
        if current.get(current_key) is not None and 0 <= current_bytes < required_bytes:
            return RerankerResourceDecision(
                allowed=False,
                reason=reason,
                error_class=error_class,
                error_message=(
                    f'{label} is {current_bytes / GIB:.2f} GiB; '
                    f'this model is estimated to need {required_bytes / GIB:.2f} GiB.'
                ),
                current=current,
                required=required,
            )
    return RerankerResourceDecision(
        allowed=True,
        reason='allowed',
        error_class='',
        error_message='',
        current=current,
        required=required,
    )


class Reranker(Protocol):
    def warmup(
        self,
        *,
        allow_download: bool = False,
        download_source: str = 'official',
        download_log: Callable[[str], None] | None = None,
        warmup_after_download: bool = True,
    ) -> dict[str, object]: ...

    def rerank(self, query_text: str, hits: list[SearchHit], candidate_limit: int) -> tuple[list[SearchHit], RerankOutcome]: ...


class NullReranker:
    def __init__(self, config: AppConfig, paths: DataPaths) -> None:
        self.config = config
        self.paths = paths

    def warmup(
        self,
        *,
        allow_download: bool = False,
        download_source: str = 'official',
        download_log: Callable[[str], None] | None = None,
        warmup_after_download: bool = True,
    ) -> dict[str, object]:
        del allow_download, download_source, download_log, warmup_after_download
        return {
            'backend': 'disabled',
            'model': self.config.reranker_model,
            'model_ready': False,
            'requested_device': self.config.vector_device,
            'resolved_device': resolve_vector_device(self.config.vector_device),
        }

    def rerank(self, query_text: str, hits: list[SearchHit], candidate_limit: int) -> tuple[list[SearchHit], RerankOutcome]:
        return hits, RerankOutcome(enabled=False, applied=False, skipped_reason='disabled')


_LIVE_RERANKERS: weakref.WeakSet[CrossEncoderReranker] = weakref.WeakSet()


class CrossEncoderReranker:
    def __init__(self, config: AppConfig, paths: DataPaths, *, loader: Callable[[Path, str], object] | None = None) -> None:
        self.config = config
        self.paths = paths
        self._uses_default_loader = loader is None
        self._loader = loader or self._default_loader
        self._models: dict[str, object] = {}
        _LIVE_RERANKERS.add(self)

    def _cache_key(self, local_dir: Path, device: str) -> tuple[str, str]:
        mode = rank_runtime(self.config, local_dir)
        return (str(local_dir.resolve()), f'{device}:{mode}:{self.config.fixed_gpu}')

    def _get_cached_model(self, local_dir: Path, device: str) -> object | None:
        cached = self._models.get(device)
        if cached is not None:
            return cached
        if self._uses_default_loader:
            shared = _RERANKER_MODEL_CACHE.get(self._cache_key(local_dir, device))
            if shared is not None:
                self._models[device] = shared
                return shared
        return None

    def warmup(
        self,
        *,
        allow_download: bool = False,
        download_source: str = 'official',
        download_log: Callable[[str], None] | None = None,
        warmup_after_download: bool = True,
    ) -> dict[str, object]:
        local_dir = get_local_reranker_dir(self.config, self.paths)
        if allow_download and not is_local_reranker_ready(self.config, self.paths):
            self._download_model(local_dir, download_source=download_source, download_log=download_log)
        model_ready = is_local_reranker_ready(self.config, self.paths)
        requested_device = (self.config.vector_device or 'auto').strip().lower() or 'auto'
        if _onnx_rank(self.config):
            from .onnx_encoder import device_for
            from .vector_index import get_local_model_dir
            resolved_device = device_for(self.config, self.paths, get_local_model_dir(self.config, self.paths))
        else:
            resolved_device = resolve_vector_device(requested_device)
            if self.config.fixed_gpu and resolved_device != 'cuda':
                raise RuntimeError('GPU reranker unavailable. 当前重排模型无法使用所选显卡，请选择 Auto 或默认重排模型。')
        if model_ready and warmup_after_download:
            if download_log is not None:
                download_log(f'开始预热重排模型：{local_dir}')
            self._load_model(resolved_device)
            if download_log is not None:
                download_log(f'重排模型预热完成：{local_dir}')
        elif model_ready and download_log is not None:
            download_log(f'重排模型目录校验通过：{local_dir}')
        return {
            'backend': 'cross-encoder',
            'model': self.config.reranker_model,
            'model_ready': model_ready,
            'requested_device': requested_device,
            'resolved_device': resolved_device,
            **detect_acceleration(),
        }

    def rerank(self, query_text: str, hits: list[SearchHit], candidate_limit: int) -> tuple[list[SearchHit], RerankOutcome]:
        self.last_timing_report = {}
        limit = max(min(int(candidate_limit or 0), len(hits)), 0)
        requested_device = (self.config.vector_device or 'auto').strip().lower() or 'auto'
        try:
            if _onnx_rank(self.config):
                from .onnx_encoder import device_for
                from .vector_index import get_local_model_dir
                resolved_device = device_for(self.config, self.paths, get_local_model_dir(self.config, self.paths))
            else:
                resolved_device = resolve_vector_device(requested_device)
                if self.config.fixed_gpu and resolved_device != 'cuda':
                    raise RuntimeError('GPU reranker unavailable. 当前重排模型无法使用所选显卡，请选择 Auto 或默认重排模型。')
        except (RuntimeError, ValueError) as exc:
            if not self.config.fixed_gpu:
                raise
            return hits, RerankOutcome(enabled=True, applied=False, candidate_count=limit,
                                       requested_device=requested_device, skipped_reason='gpu_unavailable',
                                       fallback_reason='reranker_execution_failed',
                                       error_class=type(exc).__name__, error_message=str(exc))
        if not self.config.fixed_gpu and _onnx_rank(self.config) and not is_local_reranker_ready(self.config, self.paths):
            previous = replace(self.config, vector_runtime='torch')
            if is_local_reranker_ready(previous, self.paths):
                return CrossEncoderReranker(previous, self.paths).rerank(query_text, hits, candidate_limit)
        prior_failure = semantic_query_reranker_failure_reason()
        if prior_failure:
            return hits, RerankOutcome(
                enabled=True,
                applied=False,
                model=self.config.reranker_model,
                requested_device=requested_device,
                resolved_device=resolved_device,
                candidate_count=limit,
                reranked_count=0,
                skipped_reason='query_circuit_open',
                fallback_reason='reranker_query_circuit_open',
                error_class=prior_failure,
                error_message=semantic_query_reranker_failure_message(),
            )
        if limit <= 1:
            return hits, RerankOutcome(
                enabled=True,
                applied=False,
                model=self.config.reranker_model,
                requested_device=requested_device,
                resolved_device=resolved_device,
                candidate_count=limit,
                reranked_count=limit,
                skipped_reason='insufficient_candidates',
            )
        if not is_local_reranker_ready(self.config, self.paths):
            return hits, RerankOutcome(
                enabled=True,
                applied=False,
                model=self.config.reranker_model,
                requested_device=requested_device,
                resolved_device=resolved_device,
                candidate_count=limit,
                reranked_count=0,
                skipped_reason='model_missing',
            )
        batch_size = self._initial_batch_size(resolved_device)
        local_dir = get_local_reranker_dir(self.config, self.paths)
        already_loaded = self._get_cached_model(local_dir, resolved_device) is not None
        pacer = MemoryPacer()
        try:
            gpu = _query_cuda_memory_snapshot(resolved_device).get('cuda_free_bytes') if resolved_device == 'cuda' else None
            batch_size = pacer.check(batch_size, gpu)
        except MemoryError as exc:
            return hits, RerankOutcome(enabled=True, applied=False, model=self.config.reranker_model,
                                       requested_device=requested_device, resolved_device=resolved_device,
                                       candidate_count=limit, skipped_reason='resource_guard',
                                       fallback_reason='reranker_resource_guard', error_class='LowPhysicalMemory',
                                       error_message=str(exc))
        resource_decision: RerankerResourceDecision | None = None
        if resolved_device == 'cuda':
            resource_decision = _evaluate_reranker_resources(
                local_dir,
                device=resolved_device,
                batch_size=batch_size,
                max_chars=self.config.reranker_max_chars,
                already_loaded=already_loaded,
            )
            if not resource_decision.allowed and batch_size > 1:
                batch_size = 1
                resource_decision = _evaluate_reranker_resources(
                    local_dir, device=resolved_device, batch_size=1,
                    max_chars=self.config.reranker_max_chars, already_loaded=already_loaded)
            # Auto is allowed to make a conservative resource choice, but an
            # explicit GPU selection must remain an actual user override. GUI
            # queries run in a disposable child process, so native failures
            # cannot take down the interactive application.
            if (requested_device == 'auto' and not resource_decision.allowed
                    and not _driver_can_try_shared_memory(resource_decision)):
                return hits, RerankOutcome(
                    enabled=True,
                    applied=False,
                    model=self.config.reranker_model,
                    requested_device=requested_device,
                    resolved_device=resolved_device,
                    candidate_count=limit,
                    reranked_count=0,
                    skipped_reason='resource_guard',
                    fallback_reason='reranker_resource_guard',
                    error_class=resource_decision.error_class,
                    error_message=resource_decision.error_message,
                    resource_snapshot=resource_decision.current,
                    resource_requirements=resource_decision.required,
                )

        started_at = time.perf_counter()
        prefix = list(hits[:limit])
        suffix = list(hits[limit:])
        pairs = [(query_text, _compact_hit_text(hit, self.config.reranker_max_chars)) for hit in prefix]
        used_device = resolved_device
        degraded_to_cpu = False
        oom_recovered = False
        scores: list[float] | None = None

        while True:
            try:
                scores, model_device, cuda_before, cuda_after, cuda_delta, score_space = self._predict(
                    pairs,
                    used_device,
                    batch_size,
                )
                break
            except Exception as exc:
                if _is_oom_error(exc) and used_device == 'cuda':
                    oom_recovered = True
                    mark_semantic_query_cuda_memory_failure()
                    _clear_cuda_cache()
                    # If model construction itself failed, retrying smaller
                    # batches only reloads the same large model. Batch reduction
                    # is useful solely when a loaded model failed in predict().
                    if self._models.get(used_device) is not None and batch_size > 1:
                        batch_size = max(batch_size // 2, 1)
                        continue
                    if requested_device != 'cpu' and not self.config.fixed_gpu:
                        self._discard_model(used_device)
                        used_device = 'cpu'
                        degraded_to_cpu = True
                        batch_size = self._initial_batch_size('cpu')
                        continue
                fallback_reason, error_class, error_message = _classify_reranker_exception(exc)
                LOGGER.warning('Reranker execution failed: %s: %s', error_class, error_message, exc_info=True)
                mark_semantic_query_reranker_failure(error_class, error_message)
                return hits, RerankOutcome(
                    enabled=True,
                    applied=False,
                    model=self.config.reranker_model,
                    requested_device=requested_device,
                    resolved_device=used_device,
                    candidate_count=limit,
                    reranked_count=0,
                    batch_size=batch_size,
                    elapsed_ms=max(int((time.perf_counter() - started_at) * 1000), 0),
                    degraded_to_cpu=degraded_to_cpu,
                    oom_recovered=oom_recovered,
                    skipped_reason=error_class,
                    fallback_reason=fallback_reason,
                    error_class=error_class,
                    error_message=error_message,
                    resource_snapshot=resource_decision.current if resource_decision else {},
                    resource_requirements=resource_decision.required if resource_decision else {},
                )

        if resolved_device == 'directml' and model_device == 'cpu':
            degraded_to_cpu = True
        normalized_scores = _normalize_rerank_scores(scores or [], score_space=score_space)
        rescored: list[SearchHit] = []
        for hit, rerank_score in zip(prefix, normalized_scores, strict=True):
            combined = hit.score * 0.35 + rerank_score * 0.65
            # Reranking changes relevance only. Preserve source identity so PDF
            # and Tika hits keep their labels, kinds, and page numbers.
            rescored.append(replace(hit, score=max(0.0, min(combined, 100.0))))
        rescored.sort(key=lambda item: item.score, reverse=True)
        outcome = RerankOutcome(
            enabled=True,
            applied=True,
            model=self.config.reranker_model,
            requested_device=requested_device,
            resolved_device=used_device,
            model_device=model_device,
            actual_device=model_device or used_device,
            candidate_count=limit,
            reranked_count=len(rescored),
            batch_size=batch_size,
            elapsed_ms=max(int((time.perf_counter() - started_at) * 1000), 0),
            degraded_to_cpu=degraded_to_cpu,
            oom_recovered=oom_recovered,
            fallback_reason=('directml_to_cpu' if resolved_device == 'directml' else 'cuda_oom_to_cpu') if degraded_to_cpu else '',
            cuda_peak_mem_before=cuda_before,
            cuda_peak_mem_after=cuda_after,
            cuda_peak_mem_delta=cuda_delta,
            resource_snapshot=resource_decision.current if resource_decision else {},
            resource_requirements=resource_decision.required if resource_decision else {},
        )
        return rescored + suffix, outcome

    def _rerank_dedup_compat_key(self, *, device_str: str, score_space: str) -> tuple[object, ...]:
        is_onnx = _onnx_rank(self.config)
        return (
            str(getattr(self.config, 'reranker_model', '') or ''),
            str(get_local_reranker_dir(self.config, self.paths)),
            'onnx' if is_onnx else 'torch',
            str(device_str or ''),
            str(getattr(self.config, 'onnx_reranker_precision', '') or '') if is_onnx else 'torch-default',
            int(getattr(self.config, 'reranker_max_chars', 1200) or 1200),
            str(score_space or ''),
        )

    def _run_model_predict(
        self,
        model,
        pairs: list[tuple[str, str]],
        device_str: str,
        batch_size: int,
    ) -> tuple[list[float], int, int, int]:
        cuda_before = 0
        cuda_after = 0
        cuda_delta = 0
        if device_str.startswith('cuda'):
            try:
                with _runtime_import_environment(component_id='semantic-core'):
                    import torch
                _torch_cuda_reset_peak_memory(torch, device_str)
                cuda_before = _torch_cuda_peak_memory(torch, device_str)
                raw_scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
                _torch_cuda_synchronize(torch, device_str)
                cuda_after = _torch_cuda_peak_memory(torch, device_str)
                cuda_delta = max(int(cuda_after) - int(cuda_before), 0)
            except Exception as exc:
                if _is_oom_error(exc) or isinstance(exc, MemoryError):
                    raise
                raw_scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        else:
            raw_scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        return [float(value) for value in raw_scores], cuda_before, cuda_after, cuda_delta

    def _predict(self, pairs: list[tuple[str, str]], device: str, batch_size: int) -> tuple[list[float], str, int, int, int, str]:
        load_started = time.perf_counter()
        model = self._load_model(device)
        load_ms = round((time.perf_counter() - load_started) * 1000.0, 2)
        model_device = _resolve_model_device(model, device)
        if self.config.fixed_gpu and not model_device.startswith(device):
            raise RuntimeError('The loaded reranker does not use the selected GPU.')
        score_space = _resolve_model_score_space(model)
        effective_device_str = str(model_device or device)

        use_dedup = rerank_exact_dedup_enabled()
        use_length_bucket = (
            rerank_length_bucket_enabled()
            and effective_device_str.startswith('cuda')
            and not _onnx_rank(self.config)
        )

        # Fast-path when both optimizations are off: identical to original execution path.
        if not use_dedup and not use_length_bucket:
            infer_started = time.perf_counter()
            scores, cuda_before, cuda_after, cuda_delta = self._run_model_predict(
                model, pairs, effective_device_str, batch_size
            )
            infer_ms = round((time.perf_counter() - infer_started) * 1000.0, 2)
            self.last_timing_report = {
                'model_load_ms': load_ms,
                'infer_ms': infer_ms,
                'model_cache_hit': bool(getattr(self, '_last_model_cache_hit', False)),
                'batch_size': int(batch_size),
                'length_bucket_applied': False,
                'dedup_reused_pairs': 0,
            }
            model_device = _resolve_model_device(model, device)
            return scores, str(model_device or device), cuda_before, cuda_after, cuda_delta, score_space

        compat_key = self._rerank_dedup_compat_key(device_str=effective_device_str, score_space=score_space)
        session_active = semantic_query_session_active()
        dedup_reused = 0
        cached_map: dict[tuple[str, str], float] = {}
        pairs_to_run: list[tuple[str, str]] = []

        if use_dedup:
            seen_to_run: set[tuple[str, str]] = set()
            for p in pairs:
                pkey = (p[0], p[1])
                if pkey in cached_map:
                    dedup_reused += 1
                    continue
                if session_active:
                    hit_val = get_session_rerank_score(compat_key, pkey)
                    if hit_val is not None:
                        cached_map[pkey] = hit_val
                        dedup_reused += 1
                        continue
                if pkey in seen_to_run:
                    dedup_reused += 1
                    continue
                seen_to_run.add(pkey)
                pairs_to_run.append(p)
        else:
            pairs_to_run = list(pairs)

        cuda_before = 0
        cuda_after = 0
        cuda_delta = 0
        bucket_applied = False
        infer_started = time.perf_counter()

        if pairs_to_run:
            if use_length_bucket and len(pairs_to_run) > batch_size:
                order = sorted(range(len(pairs_to_run)), key=lambda i: len(pairs_to_run[i][0]) + len(pairs_to_run[i][1]))
                sorted_pairs = [pairs_to_run[i] for i in order]
                sorted_scores, cuda_before, cuda_after, cuda_delta = self._run_model_predict(
                    model, sorted_pairs, effective_device_str, batch_size
                )
                if len(sorted_scores) != len(pairs_to_run):
                    raise RuntimeError('Reranker returned mismatched score count.')
                computed_scores = [0.0] * len(pairs_to_run)
                for pos, orig_idx in enumerate(order):
                    computed_scores[orig_idx] = sorted_scores[pos]
                bucket_applied = True
            else:
                computed_scores, cuda_before, cuda_after, cuda_delta = self._run_model_predict(
                    model, pairs_to_run, effective_device_str, batch_size
                )
                if len(computed_scores) != len(pairs_to_run):
                    raise RuntimeError('Reranker returned mismatched score count.')

            if use_dedup:
                newly_scored = {
                    (p[0], p[1]): float(sc)
                    for p, sc in zip(pairs_to_run, computed_scores, strict=True)
                }
                cached_map.update(newly_scored)
                if session_active:
                    set_session_rerank_scores(compat_key, newly_scored)
                final_scores = [cached_map[(p[0], p[1])] for p in pairs]
            else:
                final_scores = computed_scores
        else:
            # 100% session cache hit: verify live model device/space without reusing historical state
            final_scores = [cached_map[(p[0], p[1])] for p in pairs]

        infer_ms = round((time.perf_counter() - infer_started) * 1000.0, 2)
        self.last_timing_report = {
            'model_load_ms': load_ms,
            'infer_ms': infer_ms,
            'model_cache_hit': bool(getattr(self, '_last_model_cache_hit', False)),
            'batch_size': int(batch_size),
            'length_bucket_applied': bucket_applied,
            'dedup_reused_pairs': dedup_reused,
        }
        model_device = _resolve_model_device(model, device)
        return final_scores, str(model_device or device), cuda_before, cuda_after, cuda_delta, score_space

    def _load_model(self, device: str):
        local_dir = get_local_reranker_dir(self.config, self.paths)
        cached = self._get_cached_model(local_dir, device)
        if cached is not None:
            self._last_model_cache_hit = True
            return cached
        self._last_model_cache_hit = False
        model = self._loader(local_dir, device)
        self._models[device] = model
        if self._uses_default_loader:
            _RERANKER_MODEL_CACHE[self._cache_key(local_dir, device)] = model
        return model

    def _release_models(self) -> None:
        # Dropping the final references is enough for gc + empty_cache below to
        # release CUDA memory. Moving a large model to CPU first duplicates its
        # storage and can terminate the process inside c10.dll under pressure.
        self._models.clear()

    def _discard_model(self, device: str) -> None:
        model = self._models.pop(str(device or ''), None)
        if self._uses_default_loader:
            local_dir = get_local_reranker_dir(self.config, self.paths)
            _RERANKER_MODEL_CACHE.pop(self._cache_key(local_dir, device), None)
            if model is not None:
                for key, cached in list(_RERANKER_MODEL_CACHE.items()):
                    if cached is model:
                        _RERANKER_MODEL_CACHE.pop(key, None)
        del model
        try:
            gc.collect()
        except Exception:
            pass
        _clear_cuda_cache()

    def _download_model(
        self,
        local_dir: Path,
        *,
        download_source: str = 'official',
        download_log: Callable[[str], None] | None = None,
    ) -> None:
        download_hf_repo_snapshot(
            repo_id=reranker_repository(self.config),
            **({'runtime': rank_runtime(self.config, local_dir)} if _onnx_rank(self.config) else {}),
            local_dir=local_dir,
            hf_home_dir=self.paths.cache_dir / 'models' / '_hf_home',
            local_files_only=False,
            download_source=download_source,
            download_log=download_log,
            missing_dependency_message='当前还缺少 huggingface-hub 运行时，暂时不能下载重排模型缓存。',
        )

    def _default_loader(self, local_dir: Path, device: str):
        if _onnx_rank(self.config):
            from .onnx_encoder import OnnxEncoder
            encoder = OnnxEncoder(self.paths, local_dir, device, rank=True, fp32=rank_runtime(self.config, local_dir) == 'onnx-fp32')
            encoder.fixed_gpu = self.config.fixed_gpu
            return encoder
        _configure_huggingface_environment(self.paths.cache_dir / 'models' / '_hf_home')
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeDependencyError('当前还缺少 sentence-transformers 运行时，无法启用 reranker。') from exc
        return CrossEncoder(str(local_dir), device=device, local_files_only=True)

    def _initial_batch_size(self, device: str) -> int:
        if device in ('cuda', 'directml'):
            return max(int(self.config.reranker_batch_size_cuda or 8), 1)
        return max(int(self.config.reranker_batch_size_cpu or 4), 1)


class CanaryTorchReranker:
    def __init__(self, config: AppConfig, paths: DataPaths) -> None:
        self.config = config
        self.paths = paths

    def warmup(
        self,
        *,
        allow_download: bool = False,
        download_source: str = 'official',
        download_log: Callable[[str], None] | None = None,
        warmup_after_download: bool = True,
    ) -> dict[str, object]:
        del allow_download, download_source, download_log, warmup_after_download
        requested_device = (self.config.vector_device or 'auto').strip().lower() or 'auto'
        resolved_device = resolve_vector_device(requested_device)
        return {
            'backend': 'canary-cross-encoder',
            'model': self.config.reranker_model,
            'model_ready': True,
            'requested_device': requested_device,
            'resolved_device': resolved_device,
            **detect_acceleration(),
        }

    def rerank(self, query_text: str, hits: list[SearchHit], candidate_limit: int) -> tuple[list[SearchHit], RerankOutcome]:
        self.last_timing_report = {}
        limit = max(min(int(candidate_limit or 0), len(hits)), 0)
        requested_device = (self.config.vector_device or 'auto').strip().lower() or 'auto'
        resolved_device = resolve_vector_device(requested_device)
        if limit <= 1:
            return hits, RerankOutcome(
                enabled=True,
                applied=False,
                model=self.config.reranker_model,
                requested_device=requested_device,
                resolved_device=resolved_device,
                candidate_count=limit,
                reranked_count=limit,
                skipped_reason='insufficient_candidates',
            )
        try:
            with _runtime_import_environment(component_id='semantic-core'):
                import torch
            device_name = 'cuda:0' if resolved_device == 'cuda' else 'cpu'
            cuda_before = 0
            if device_name.startswith('cuda'):
                _torch_cuda_reset_peak_memory(torch, device_name)
                cuda_before = _torch_cuda_peak_memory(torch, device_name)
            scores = [
                float(rerank_score_tensor(torch, query_text, _compact_hit_text(hit, self.config.reranker_max_chars), device=device_name).item())
                for hit in hits[:limit]
            ]
            if device_name.startswith('cuda'):
                _torch_cuda_synchronize(torch, device_name)
                cuda_after = _torch_cuda_peak_memory(torch, device_name)
                cuda_delta = max(int(cuda_after) - int(cuda_before), 0)
            else:
                cuda_after = 0
                cuda_delta = 0
        except Exception as exc:
            fallback_reason, error_class, error_message = _classify_reranker_exception(exc)
            LOGGER.warning('Canary reranker execution failed: %s: %s', error_class, error_message, exc_info=True)
            mark_semantic_query_reranker_failure(error_class, error_message)
            return hits, RerankOutcome(
                enabled=True,
                applied=False,
                model=self.config.reranker_model,
                requested_device=requested_device,
                resolved_device=resolved_device,
                candidate_count=limit,
                reranked_count=0,
                skipped_reason=error_class,
                fallback_reason=fallback_reason,
                error_class=error_class,
                error_message=error_message,
            )
        normalized_scores = _normalize_rerank_scores(scores, score_space='probability')
        rescored: list[SearchHit] = []
        for hit, rerank_score in zip(hits[:limit], normalized_scores, strict=True):
            combined = hit.score * 0.35 + rerank_score * 0.65
            rescored.append(
                SearchHit(
                    score=max(0.0, min(combined, 100.0)),
                    title=hit.title,
                    anchor=hit.anchor,
                    source_path=hit.source_path,
                    rendered_text=hit.rendered_text,
                    chunk_id=hit.chunk_id,
                    display_text=hit.display_text,
                    preview_text=hit.preview_text,
                    reason=hit.reason,
                    source_family=hit.source_family,
                    source_kind=hit.source_kind,
                    source_label=hit.source_label,
                    page_no=hit.page_no,
                )
            )
        rescored.sort(key=lambda item: item.score, reverse=True)
        return rescored + list(hits[limit:]), RerankOutcome(
            enabled=True,
            applied=True,
            model=self.config.reranker_model,
            requested_device=requested_device,
            resolved_device=resolved_device,
            model_device=device_name,
            actual_device=device_name,
            candidate_count=limit,
            reranked_count=len(rescored),
            batch_size=max(int(self.config.reranker_batch_size_cuda if device_name.startswith('cuda') else self.config.reranker_batch_size_cpu), 1),
            elapsed_ms=0,
            degraded_to_cpu=False,
            oom_recovered=False,
            fallback_reason='',
            cuda_peak_mem_before=cuda_before,
            cuda_peak_mem_after=cuda_after,
            cuda_peak_mem_delta=cuda_delta,
        )


def create_reranker(config: AppConfig, paths: DataPaths, *, loader: Callable[[Path, str], object] | None = None) -> Reranker:
    if not getattr(config, 'reranker_enabled', False):
        return NullReranker(config, paths)
    if is_canary_reranker_model(config.reranker_model):
        return CanaryTorchReranker(config, paths)
    return CrossEncoderReranker(config, paths, loader=loader)


def release_process_reranker_resources(*, clear_cuda: bool = True) -> None:
    for reranker in list(_LIVE_RERANKERS):
        try:
            reranker._release_models()
        except Exception:
            continue
    _RERANKER_MODEL_CACHE.clear()
    try:
        gc.collect()
    except Exception:
        pass
    if clear_cuda:
        _clear_cuda_cache()


def _onnx_rank(config):
    from .downloads import RANK
    return config.vector_runtime == 'onnx' and config.reranker_model == RANK


def rank_runtime(config, folder):
    if not _onnx_rank(config):
        return 'torch'
    from .downloads import ORT_RANK, missing
    requested = getattr(config, 'onnx_reranker_precision', 'auto')
    if requested in ('fp16', 'fp32'):
        return 'onnx-' + requested
    # Prefer a complete local export. Use full precision on CPU, lighter weights
    # on Auto where dedicated GPU memory may be unknown or shared.
    from .onnx_encoder import verified_adapter
    # Only use the adapter recorded by an actual successful local probe.
    shared = folder.parent.parent.parent
    _, dedicated = verified_adapter(shared) if folder.parent.name == 'models' else ('', 0)
    full = config.vector_device == 'cpu' or dedicated >= 8 * 1024**3
    preferred = ('onnx-fp32', 'onnx-fp16') if full else ('onnx-fp16', 'onnx-fp32')
    return next((mode for mode in preferred if not any(missing(ORT_RANK, mode, folder))), preferred[0])


def reranker_repository(config):
    from .downloads import ORT_RANK
    return ORT_RANK if _onnx_rank(config) else config.reranker_model


def get_local_reranker_dir(config: AppConfig, paths: DataPaths) -> Path:
    return paths.cache_dir / 'models' / _normalize_model_dir_name(reranker_repository(config))


def reranker_download_guidance_context(config: AppConfig, paths: DataPaths) -> dict[str, str]:
    model_root = paths.cache_dir / 'models'
    model_dir = get_local_reranker_dir(config, paths)
    hf_home_dir = model_root / '_hf_home'
    model_root.mkdir(parents=True, exist_ok=True)
    return build_repo_download_guidance_context(reranker_repository(config), model_dir, hf_home_dir, rank_runtime(config, model_dir))


def is_local_reranker_ready(config: AppConfig, paths: DataPaths) -> bool:
    if is_canary_reranker_model(config.reranker_model):
        return True
    path = get_local_reranker_dir(config, paths)
    if _onnx_rank(config):
        from .downloads import missing
        return not any(missing(reranker_repository(config), rank_runtime(config, path), path))
    if not path.exists() or not (path / 'config.json').exists():
        return False
    weight_files = (
        path / 'pytorch_model.bin',
        path / 'model.safetensors',
        path / 'pytorch_model.bin.index.json',
        path / 'model.safetensors.index.json',
    )
    return any(candidate.exists() for candidate in weight_files)


def get_local_reranker_repo_cache_dir(config: AppConfig, paths: DataPaths) -> Path:
    return hf_repo_cache_dir(paths.cache_dir / 'models' / '_hf_home', reranker_repository(config))


def _compact_hit_text(hit: SearchHit, limit: int) -> str:
    prefix = f"标题：{hit.title}\n路径：{hit.anchor}\n内容：{hit.display_text or hit.rendered_text}".strip()
    if len(prefix) <= max(limit, 0):
        return prefix
    return prefix[: max(limit - 1, 0)].rstrip() + '…'


def _resolve_model_score_space(model: object) -> str:
    declared = getattr(model, 'score_space', None) or getattr(model, 'rerank_score_space', None)
    normalized_declared = str(declared or '').strip().lower()
    if normalized_declared in {'probability', 'logit'}:
        return normalized_declared
    activation_fn = getattr(model, 'activation_fn', None) or getattr(model, 'default_activation_function', None)
    if activation_fn is not None:
        activation_name = type(activation_fn).__name__.lower()
        if 'sigmoid' in activation_name:
            return 'probability'
        if 'identity' in activation_name:
            return 'logit'
    return 'probability'


def _normalize_rerank_scores(scores: list[float], *, score_space: str = 'probability') -> list[float]:
    """Map cross-encoder scores independently to [0, 100] from the declared backend space."""
    if not scores:
        return []
    space = str(score_space or 'probability').strip().lower()
    if space == 'probability':
        return [max(0.0, min(float(value), 1.0)) * 100.0 for value in scores]
    if space == 'logit':
        return [100.0 / (1.0 + math.exp(-max(min(float(value), 60.0), -60.0))) for value in scores]
    raise ValueError(f'Unsupported reranker score_space: {score_space}')


def _is_oom_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return 'out of memory' in message or 'cuda out of memory' in message


def _resolve_model_device(model: object, fallback_device: str) -> str:
    direct = getattr(model, 'device', None)
    if direct:
        return str(direct)
    nested_model = getattr(model, 'model', None)
    nested_device = getattr(nested_model, 'device', None)
    if nested_device:
        return str(nested_device)
    target_device = getattr(model, '_target_device', None)
    if target_device:
        return str(target_device)
    return str(fallback_device or 'cpu')


def _clear_cuda_cache() -> None:
    torch = sys.modules.get('torch')
    if torch is None:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        return
    gc.collect()
