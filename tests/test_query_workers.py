from __future__ import annotations

import unittest
import json
import logging
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from omniclip_rag.config import AppConfig, ensure_data_paths
from omniclip_rag.app_logging import _close_fault_handler
from omniclip_rag.errors import BuildCancelledError
from omniclip_rag.models import (
    QueryInsights,
    QueryLimitRecommendation,
    QueryResult,
    RerankOutcome,
    SearchHit,
)
from omniclip_rag.query_subprocess import (
    ResidentQueryWorkerManager,
    _signal_query_worker_job_terminate,
    config_to_payload,
    execute_query_request,
    query_worker_command,
    query_worker_environment,
    query_worker_runtime_signature,
    query_result_from_payload,
    query_result_to_payload,
    run_query_worker,
    write_json_atomic,
)
from omniclip_rag.service import OmniClipService
from omniclip_rag.ui_next_qt.workers import (
    QueryWorker,
    WatchWorker,
    _FairWatchReindexGate,
)


class MultiVaultQueryWorkerTests(unittest.TestCase):
    def test_watch_reindex_gate_serves_waiting_vaults_in_fifo_order(self) -> None:
        gate = _FairWatchReindexGate()
        stop_event = threading.Event()
        self.assertTrue(gate.acquire(stop_event))
        order: list[str] = []

        def wait_for_turn(name: str) -> None:
            self.assertTrue(gate.acquire(stop_event))
            order.append(name)
            gate.release()

        first = threading.Thread(target=wait_for_turn, args=('first',))
        second = threading.Thread(target=wait_for_turn, args=('second',))
        first.start()
        deadline = time.monotonic() + 2.0
        while len(gate._queue) < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        second.start()
        deadline = time.monotonic() + 2.0
        while len(gate._queue) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)

        gate.release()
        first.join(timeout=2.0)
        second.join(timeout=2.0)

        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(order, ['first', 'second'])

    def test_watch_reindex_gate_removes_cancelled_waiter(self) -> None:
        gate = _FairWatchReindexGate()
        holder_stop = threading.Event()
        waiter_stop = threading.Event()
        self.assertTrue(gate.acquire(holder_stop))
        acquired: list[bool] = []

        waiter = threading.Thread(
            target=lambda: acquired.append(gate.acquire(waiter_stop)),
        )
        waiter.start()
        deadline = time.monotonic() + 2.0
        while len(gate._queue) < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        waiter_stop.set()
        waiter.join(timeout=2.0)
        gate.release()

        self.assertFalse(waiter.is_alive())
        self.assertEqual(acquired, [False])
        self.assertEqual(len(gate._queue), 0)

    def test_watch_reindex_gate_balances_repeated_turns_between_two_vaults(self) -> None:
        gate = _FairWatchReindexGate()
        stop_event = threading.Event()
        self.assertTrue(gate.acquire(stop_event))
        order: list[str] = []

        def run_vault(name: str) -> None:
            for _ in range(4):
                self.assertTrue(gate.acquire(stop_event))
                order.append(name)
                time.sleep(0.005)
                gate.release()

        vault_a = threading.Thread(target=run_vault, args=('a',))
        vault_b = threading.Thread(target=run_vault, args=('b',))
        vault_a.start()
        vault_b.start()
        deadline = time.monotonic() + 2.0
        while len(gate._queue) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        gate.release()
        vault_a.join(timeout=3.0)
        vault_b.join(timeout=3.0)

        self.assertFalse(vault_a.is_alive())
        self.assertFalse(vault_b.is_alive())
        self.assertEqual(len(order), 8)
        self.assertEqual(order.count('a'), 4)
        self.assertEqual(order.count('b'), 4)
        self.assertTrue(all(left != right for left, right in zip(order, order[1:])))

    def test_watch_worker_stop_waits_for_thread_and_keeps_monitor_lightweight(self) -> None:
        entered = threading.Event()
        close_release_values: list[bool] = []

        class FakeService:
            def __init__(self, config, paths) -> None:
                pass

            def watch_until_stopped(self, stop_event, **kwargs) -> None:
                self.reindex_runner = kwargs.get('reindex_runner')
                entered.set()
                stop_event.wait(2.0)

            def close(self, *, release_process_resources: bool = True) -> None:
                close_release_values.append(release_process_resources)

        worker = WatchWorker(
            config=SimpleNamespace(vault_path='C:/vault'),
            paths=SimpleNamespace(),
            interval=0.01,
            force_polling=True,
        )
        with patch('omniclip_rag.ui_next_qt.workers.OmniClipService', FakeService):
            worker.start()
            self.assertTrue(entered.wait(1.0))
            self.assertTrue(worker.is_running())
            worker.stop()
            self.assertTrue(worker.wait(timeout=2.0))
        self.assertFalse(worker.is_running())
        self.assertEqual(close_release_values, [True])

    def test_watch_worker_stop_terminates_and_reaps_active_reindex_child(self) -> None:
        root = Path(tempfile.mkdtemp(prefix='omniclip-watch-stop-test-'))
        try:
            worker = WatchWorker(
                config=AppConfig(vault_path=str(root), data_root=str(root / 'data')),
                paths=SimpleNamespace(),
                interval=10.0,
                force_polling=False,
            )
            errors: list[BaseException] = []

            def run_child() -> None:
                try:
                    worker._run_reindex_child(['page.md'], [], threading.Event())
                except BaseException as exc:
                    errors.append(exc)

            with patch(
                'omniclip_rag.ui_next_qt.workers.watch_reindex_worker_command',
                return_value=[sys.executable, '-c', 'import time; time.sleep(30)'],
            ):
                thread = threading.Thread(target=run_child)
                thread.start()
                deadline = time.monotonic() + 5.0
                while worker._process is None and time.monotonic() < deadline:
                    time.sleep(0.02)
                process = worker._process
                self.assertIsNotNone(process)
                worker.stop()
                thread.join(timeout=5.0)
            self.assertFalse(thread.is_alive())
            assert process is not None
            self.assertIsNotNone(process.poll())
            self.assertTrue(errors)
            self.assertIsInstance(errors[0], BuildCancelledError)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_query_worker_subprocess_round_trip_uses_synthetic_vault(self) -> None:
        root = Path(tempfile.mkdtemp(prefix='omniclip-query-worker-test-'))
        try:
            vault = root / 'vault'
            vault.mkdir()
            (vault / 'notes.md').write_text(
                '- 我的重要笔记\n  - 子进程查询可以找到这一条\n',
                encoding='utf-8',
            )
            paths = ensure_data_paths(str(root / 'data'), str(vault))
            config = AppConfig(
                vault_path=str(vault),
                data_root=str(paths.global_root),
                vector_backend='disabled',
                reranker_enabled=False,
                query_score_threshold=0.0,
            )
            service = OmniClipService(config, paths)
            try:
                service.rebuild_index()
            finally:
                service.close()

            request_path = root / 'request.json'
            output_path = root / 'result.json'
            progress_path = root / 'progress.json'
            write_json_atomic(request_path, {
                'config': config_to_payload(config),
                'query_text': '重要笔记',
                'copy_result': False,
                'score_threshold': 0.0,
                'allowed_families': ['markdown'],
                'query_mode': 'lexical-only',
            })
            completed = subprocess.run(
                query_worker_command(
                    request_path=request_path,
                    output_path=output_path,
                    progress_path=progress_path,
                ),
                env=query_worker_environment(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            payload = json.loads(output_path.read_text(encoding='utf-8'))
            self.assertEqual(payload['status'], 'ok')
            self.assertGreaterEqual(len(payload['result']['hits']), 1)
        finally:
            _close_fault_handler()
            logging.shutdown()
            shutil.rmtree(root, ignore_errors=True)

    def test_query_result_round_trip_preserves_nested_insights(self) -> None:
        original = QueryResult(
            hits=[
                SearchHit(
                    score=88.0,
                    title='Title',
                    anchor='Anchor',
                    source_path='page.md',
                    rendered_text='Body',
                    chunk_id='chunk-1',
                )
            ],
            context_text='context',
            insights=QueryInsights(
                runtime_warnings=('warning',),
                runtime_requirements=({
                    'kind': 'reranker',
                    'reason': 'reranker_execution_failed',
                    'error_class': 'OSError',
                    'error_message': 'model shard cannot be opened',
                },),
                trace_lines=('trace',),
                recommendation=QueryLimitRecommendation(
                    device='cpu',
                    preferred=15,
                    minimum=5,
                    maximum=30,
                    reason_code='stable',
                ),
                reranker=RerankOutcome(
                    enabled=True,
                    applied=True,
                    resource_snapshot={'commit_headroom_bytes': 6 * 1024**3},
                    resource_requirements={'min_commit_headroom_bytes': 4 * 1024**3},
                ),
            ),
        )
        restored = query_result_from_payload(query_result_to_payload(original))
        self.assertEqual(restored.context_text, 'context')
        self.assertEqual(restored.hits[0].chunk_id, 'chunk-1')
        self.assertEqual(restored.insights.runtime_warnings, ('warning',))
        self.assertEqual(restored.insights.runtime_requirements[0]['error_class'], 'OSError')
        self.assertEqual(restored.insights.recommendation.preferred, 15)
        self.assertTrue(restored.insights.reranker.applied)
        self.assertEqual(
            restored.insights.reranker.resource_snapshot['commit_headroom_bytes'],
            6 * 1024**3,
        )
        self.assertEqual(
            restored.insights.reranker.resource_requirements['min_commit_headroom_bytes'],
            4 * 1024**3,
        )

    def test_isolated_worker_reaps_completed_child_process(self) -> None:
        config = AppConfig(
            vault_path=str(Path('vault').resolve()),
            data_root=str(Path('data-root').resolve()),
        )
        worker = QueryWorker(
            config=config,
            paths=SimpleNamespace(),
            query_text='test',
            copy_result=False,
            score_threshold=0.0,
            allowed_families=('markdown',),
        )

        class FakeProcess:
            def __init__(self) -> None:
                self.returncode = 0
                self.wait_calls = 0

            def poll(self):
                return self.returncode

            def wait(self, timeout=None):
                del timeout
                self.wait_calls += 1
                return self.returncode

            def kill(self):
                self.returncode = -9

        process = FakeProcess()
        with patch(
            'omniclip_rag.ui_next_qt.workers.subprocess.Popen',
            return_value=process,
        ):
            payload, message = worker._run_child(worker._request_payload())

        self.assertIsNone(payload)
        self.assertIn('异常退出', message)
        self.assertGreaterEqual(process.wait_calls, 2)
        self.assertIsNone(worker._process)

    def test_isolated_worker_reaps_cancelled_child_process(self) -> None:
        config = AppConfig(
            vault_path=str(Path('vault').resolve()),
            data_root=str(Path('data-root').resolve()),
        )
        worker = QueryWorker(
            config=config,
            paths=SimpleNamespace(),
            query_text='test',
            copy_result=False,
            score_threshold=0.0,
            allowed_families=('markdown',),
        )

        class FakeProcess:
            def __init__(self) -> None:
                self.returncode = None
                self.killed = False
                self.wait_calls = 0

            def poll(self):
                return self.returncode

            def wait(self, timeout=None):
                del timeout
                self.wait_calls += 1
                if self.returncode is None:
                    self.returncode = -9
                return self.returncode

            def kill(self):
                self.killed = True
                self.returncode = -9

        process = FakeProcess()
        worker._cancel_event.set()
        with patch(
            'omniclip_rag.ui_next_qt.workers.subprocess.Popen',
            return_value=process,
        ):
            payload, message = worker._run_child(worker._request_payload())

        self.assertIsNone(payload)
        self.assertEqual(message, '查询已取消')
        self.assertTrue(process.killed)
        self.assertGreaterEqual(process.wait_calls, 1)
        self.assertIsNone(worker._process)

    def test_isolated_worker_recovers_native_crash_with_cpu_semantic_process(self) -> None:
        config = AppConfig(
            vault_path=str(Path('vault').resolve()),
            data_root=str(Path('data-root').resolve()),
        )
        worker = QueryWorker(
            config=config,
            paths=SimpleNamespace(),
            query_text='test',
            copy_result=False,
            score_threshold=0.0,
            allowed_families=('markdown',),
        )
        result = QueryResult(hits=[], context_text='', insights=QueryInsights())
        success_payload = {
            'status': 'ok',
            'query_text': 'test',
            'copied': False,
            'score_threshold': 0.0,
            'allowed_families': ['markdown'],
            'result': query_result_to_payload(result),
            'status_snapshot': {},
        }
        successes = []
        failures = []
        worker.succeeded.connect(successes.append)
        worker.failed.connect(lambda message, detail: failures.append((message, detail)))
        with patch.object(
            worker,
            '_run_child',
            side_effect=[
                (None, '查询子进程异常退出（代码 3221225477）'),
                (success_payload, ''),
            ],
        ) as run_child:
            worker._run()

        self.assertEqual(len(successes), 1)
        self.assertEqual(failures, [])
        self.assertIn(
            'semantic_query_process_cpu_recovered',
            successes[0].result.insights.runtime_warnings,
        )
        recovery_request = run_child.call_args_list[1].args[0]
        self.assertEqual(recovery_request['query_mode'], 'hybrid_no_rerank')
        self.assertEqual(recovery_request['config']['vector_device'], 'cpu')

    def test_isolated_worker_uses_lexical_process_after_cpu_semantic_crash(self) -> None:
        config = AppConfig(
            vault_path=str(Path('vault').resolve()),
            data_root=str(Path('data-root').resolve()),
        )
        worker = QueryWorker(
            config=config,
            paths=SimpleNamespace(),
            query_text='test',
            copy_result=False,
            score_threshold=0.0,
            allowed_families=('markdown',),
        )
        result = QueryResult(hits=[], context_text='', insights=QueryInsights())
        success_payload = {
            'status': 'ok',
            'query_text': 'test',
            'copied': False,
            'score_threshold': 0.0,
            'allowed_families': ['markdown'],
            'result': query_result_to_payload(result),
            'status_snapshot': {},
        }
        successes = []
        worker.succeeded.connect(successes.append)
        with patch.object(
            worker,
            '_run_child',
            side_effect=[
                (None, 'GPU semantic crash'),
                (None, 'CPU semantic crash'),
                (success_payload, ''),
            ],
        ) as run_child:
            worker._run()

        self.assertEqual(len(successes), 1)
        self.assertIn(
            'semantic_query_process_recovered',
            successes[0].result.insights.runtime_warnings,
        )
        self.assertEqual(run_child.call_args_list[2].args[0]['query_mode'], 'lexical-only')

    def test_extension_scope_uses_active_workspace_once(self):
        a, b = (str(Path(name).resolve()) for name in ('a', 'b'))
        for active, selected, kinds, expected in [
            (a, [b, a], ['markdown', 'pdf', 'tika'], [(b, ('markdown',)), (a, ('markdown', 'pdf', 'tika'))]),
            (b, [a, b], ['pdf', 'tika'], [(b, ('pdf', 'tika'))]),
            (a, [b], ['markdown', 'pdf'], [(b, ('markdown',)), (a, ('pdf',))]),
        ]:
            config = AppConfig(vault_path=active, data_root=str(Path('data-root').resolve()), md_selected_vault_paths=selected)
            calls = []

            class Service:
                reranker = None

                def __init__(self, cfg, paths):
                    self.path = cfg.vault_path

                def status_snapshot(self):
                    return {'query_available_families': ['markdown']}

                def query(self, text, *, allowed_families, **kwargs):
                    calls.append((self.path, allowed_families))
                    warnings = ('pdf_extension_disabled',) if 'pdf' in allowed_families else ()
                    return QueryResult(hits=[], context_text='', insights=QueryInsights(runtime_warnings=warnings))

                def close(self, **kwargs):
                    pass

            with patch('omniclip_rag.query_subprocess.ensure_data_paths'), patch(
                    'omniclip_rag.query_subprocess.OmniClipService', Service):
                result, _ = execute_query_request(dict(config=config_to_payload(config),
                    query_text='test', allowed_families=kinds), release_process_resources=False)
            self.assertEqual(calls, expected)
            self.assertEqual(result.insights.runtime_warnings, ('pdf_extension_disabled',))
            self.assertFalse(result.insights.scoped_warnings)

    def test_multi_vault_query_worker_keeps_models_until_process_exit(self) -> None:
        vaults = [str(Path('vault-a').resolve()), str(Path('vault-b').resolve())]
        config = AppConfig(
            vault_path=vaults[0],
            data_root=str(Path('data-root').resolve()),
            md_selected_vault_paths=vaults,
            query_limit=15,
        )
        instances = []

        class FakeService:
            def __init__(self, service_config, paths) -> None:
                self.config = service_config
                self.paths = paths
                self.reranker = object()
                self.close_calls: list[bool] = []
                instances.append(self)

            def status_snapshot(self):
                return {'query_available_families': ['markdown']}

            def query(self, *_args, **_kwargs):
                return QueryResult(
                    hits=[
                        SearchHit(
                            score=75.0,
                            title=Path(self.config.vault_path).name,
                            anchor='A',
                            source_path='page.md',
                            rendered_text='result',
                            chunk_id=self.config.vault_path,
                        )
                    ],
                    context_text='',
                    insights=QueryInsights(
                        runtime_warnings=('markdown_reranker_unavailable',),
                        runtime_requirements=({
                            'kind': 'reranker',
                            'reason': 'reranker_execution_failed',
                            'error_class': 'OSError',
                            'error_message': 'model shard cannot be opened',
                        },),
                    ),
                )

            def close(self, *, release_process_resources=True) -> None:
                self.close_calls.append(bool(release_process_resources))

        request = {
            'config': config_to_payload(config),
            'query_text': 'test',
            'copy_result': False,
            'score_threshold': 0.0,
            'allowed_families': ['markdown'],
            'query_mode': 'hybrid',
        }
        with patch('omniclip_rag.query_subprocess.ensure_data_paths', return_value=SimpleNamespace()), \
             patch('omniclip_rag.query_subprocess.OmniClipService', FakeService), \
             patch('omniclip_rag.query_subprocess.release_process_query_resources') as release_mock:
            result, snapshot = execute_query_request(
                request,
                release_process_resources=False,
            )

        self.assertEqual(len(instances), 2)
        self.assertIs(instances[1].reranker, instances[0].reranker)
        self.assertEqual([service.close_calls for service in instances], [[False], [False]])
        release_mock.assert_not_called()
        self.assertEqual(len(result.hits), 2)
        self.assertEqual(result.insights.runtime_warnings, ('markdown_reranker_unavailable',))
        self.assertEqual(len(result.insights.runtime_requirements), 2)
        self.assertEqual(
            {Path(str(item['vault_path'])).name for item in result.insights.runtime_requirements},
            {'vault-a', 'vault-b'},
        )
        self.assertEqual(snapshot['mode'], 'multi_vault_fanout')

    def test_query_worker_disables_explicit_process_resource_cleanup(self) -> None:
        root = Path(tempfile.mkdtemp(prefix='omniclip-query-worker-cleanup-test-'))
        try:
            request_path = root / 'request.json'
            output_path = root / 'result.json'
            progress_path = root / 'progress.json'
            write_json_atomic(request_path, {
                'query_text': 'test',
                'copy_result': False,
                'score_threshold': 0.0,
                'allowed_families': ['markdown'],
            })
            result = QueryResult(hits=[], context_text='', insights=QueryInsights())
            with patch(
                'omniclip_rag.query_subprocess.execute_query_request',
                return_value=(result, {}),
            ) as execute_mock:
                return_code = run_query_worker(
                    request_path=str(request_path),
                    output_path=str(output_path),
                    progress_path=str(progress_path),
                )

            self.assertEqual(return_code, 0)
            self.assertFalse(execute_mock.call_args.kwargs['release_process_resources'])
            self.assertEqual(
                json.loads(output_path.read_text(encoding='utf-8'))['status'],
                'ok',
            )
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def _build_indexed_vault(self, data_root: Path, vault_dir: Path, note_text: str) -> AppConfig:
        vault_dir.mkdir(parents=True, exist_ok=True)
        (vault_dir / 'note.md').write_text(note_text, encoding='utf-8')
        paths = ensure_data_paths(str(data_root), str(vault_dir))
        config = AppConfig(
            vault_path=str(vault_dir),
            data_root=str(paths.global_root),
            vector_backend='disabled',
            reranker_enabled=False,
            query_score_threshold=0.0,
        )
        service = OmniClipService(config, paths)
        try:
            service.rebuild_index()
        finally:
            service.close()
        return config

    def test_resident_query_worker_reuses_pid_across_queries_and_vault_switches_but_recycles_on_config_change(self) -> None:
        root = Path(tempfile.mkdtemp(prefix='omniclip-resident-query-test-'))
        manager = ResidentQueryWorkerManager(idle_timeout=30.0)
        try:
            data_root = root / 'data'
            cfg_a = self._build_indexed_vault(
                data_root,
                root / 'vault_a',
                '- AlphaVaultKeyword 专属内容\n  - 这是第一个库\n',
            )
            cfg_b = self._build_indexed_vault(
                data_root,
                root / 'vault_b',
                '- BetaVaultKeyword 专属内容\n  - 这是第二个库\n',
            )

            progress_events: list[dict[str, object]] = []
            req1 = {
                'config': config_to_payload(cfg_a),
                'query_text': 'AlphaVaultKeyword',
                'copy_result': False,
                'score_threshold': 0.0,
                'allowed_families': ['markdown'],
                'query_mode': 'hybrid',
            }
            payload1, err1 = manager.run_query(req1, on_progress=progress_events.append)
            self.assertEqual(err1, '')
            assert payload1 is not None
            self.assertEqual(payload1['status'], 'ok')
            pid1 = payload1['worker_pid']
            self.assertEqual(manager.worker_pid, pid1)
            self.assertTrue(progress_events)
            self.assertTrue(any('AlphaVaultKeyword' in str(h.get('rendered_text') or '') for h in payload1['result']['hits']))

            # Same data_root & model signature, different vault -> must reuse SAME resident PID!
            req2 = {
                'config': config_to_payload(cfg_b),
                'query_text': 'BetaVaultKeyword',
                'copy_result': False,
                'score_threshold': 0.0,
                'allowed_families': ['markdown'],
                'query_mode': 'hybrid',
            }
            payload2, err2 = manager.run_query(req2)
            self.assertEqual(err2, '')
            assert payload2 is not None
            self.assertEqual(payload2['worker_pid'], pid1)
            self.assertTrue(any('BetaVaultKeyword' in str(h.get('rendered_text') or '') for h in payload2['result']['hits']))

            # Changing runtime signature (e.g. vector_device='cpu') -> must spawn NEW resident PID!
            cfg_b_cpu = AppConfig(**{**config_to_payload(cfg_b), 'vector_device': 'cpu'})
            self.assertNotEqual(
                query_worker_runtime_signature(cfg_b),
                query_worker_runtime_signature(cfg_b_cpu),
            )
            req3 = {
                'config': config_to_payload(cfg_b_cpu),
                'query_text': 'BetaVaultKeyword',
                'copy_result': False,
                'score_threshold': 0.0,
                'allowed_families': ['markdown'],
                'query_mode': 'hybrid',
            }
            payload3, err3 = manager.run_query(req3)
            self.assertEqual(err3, '')
            assert payload3 is not None
            self.assertNotEqual(payload3['worker_pid'], pid1)
        finally:
            manager.shutdown(graceful=False)
            _close_fault_handler()
            logging.shutdown()
            shutil.rmtree(root, ignore_errors=True)

    def test_resident_query_worker_idle_exit_and_transparent_respawn(self) -> None:
        root = Path(tempfile.mkdtemp(prefix='omniclip-resident-idle-test-'))
        manager = ResidentQueryWorkerManager(idle_timeout=0.5)
        try:
            cfg = self._build_indexed_vault(
                root / 'data',
                root / 'vault',
                '- IdleTimeoutNote\n  - 空闲退出后再次唤醒\n',
            )
            req = {
                'config': config_to_payload(cfg),
                'query_text': 'IdleTimeoutNote',
                'copy_result': False,
                'score_threshold': 0.0,
                'allowed_families': ['markdown'],
                'query_mode': 'hybrid',
            }
            payload1, err1 = manager.run_query(req)
            self.assertEqual(err1, '')
            assert payload1 is not None
            pid1 = payload1['worker_pid']

            deadline = time.monotonic() + 5.0
            while manager.worker_pid is not None and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertIsNone(manager.worker_pid)

            payload2, err2 = manager.run_query(req)
            self.assertEqual(err2, '')
            assert payload2 is not None
            self.assertNotEqual(payload2['worker_pid'], pid1)
            self.assertGreaterEqual(len(payload2['result']['hits']), 1)
        finally:
            manager.shutdown(graceful=False)
            _close_fault_handler()
            logging.shutdown()
            shutil.rmtree(root, ignore_errors=True)

    def test_resident_query_worker_recovers_when_idle_child_dies_between_queries(self) -> None:
        root = Path(tempfile.mkdtemp(prefix='omniclip-resident-dead-idle-'))
        manager = ResidentQueryWorkerManager(idle_timeout=30.0)
        try:
            cfg = self._build_indexed_vault(
                root / 'data',
                root / 'vault',
                '- CrashRecoverNote\n  - 崩溃后重新拉起\n',
            )
            req = {
                'config': config_to_payload(cfg),
                'query_text': 'CrashRecoverNote',
                'copy_result': False,
                'score_threshold': 0.0,
                'allowed_families': ['markdown'],
                'query_mode': 'hybrid',
            }
            payload1, err1 = manager.run_query(req)
            self.assertEqual(err1, '')
            assert payload1 is not None
            pid1 = payload1['worker_pid']
            with manager._state_lock:
                proc = manager._process
                job_handle = manager._job_handle
            if job_handle:
                _signal_query_worker_job_terminate(job_handle)
            if proc is not None and proc.poll() is None:
                proc.kill()
            if proc is not None:
                proc.wait(timeout=5)

            payload2, err2 = manager.run_query(req)
            self.assertEqual(err2, '')
            assert payload2 is not None
            self.assertNotEqual(payload2['worker_pid'], pid1)
            self.assertGreaterEqual(len(payload2['result']['hits']), 1)
        finally:
            manager.shutdown(graceful=False)
            _close_fault_handler()
            logging.shutdown()
            shutil.rmtree(root, ignore_errors=True)

    def test_resident_query_worker_cancel_and_mid_query_crash_recovery(self) -> None:
        slow_or_crash_script = """
import json, os, socket, sys, time
port = int(sys.argv[1])
mode = sys.argv[2]
token = os.environ['OMNICLIP_QUERY_WORKER_TOKEN']
s = socket.create_connection(('127.0.0.1', port), timeout=10)
s.sendall((json.dumps({'auth': token, 'pid': os.getpid()}) + '\\n').encode())
buf = bytearray()
while True:
    chunk = s.recv(4096)
    if not chunk:
        break
    buf.extend(chunk)
    while b'\\n' in buf:
        idx = buf.find(b'\\n')
        line = bytes(buf[:idx]).decode()
        del buf[:idx + 1]
        msg = json.loads(line)
        op = msg.get('op')
        if op == 'ping':
            s.sendall((json.dumps({'type': 'pong', 'pid': os.getpid()}) + '\\n').encode())
        elif op == 'shutdown':
            s.sendall((json.dumps({'type': 'bye'}) + '\\n').encode())
            sys.exit(0)
        elif op == 'query':
            if mode == 'crash':
                os._exit(77)
            s.sendall((json.dumps({'type': 'progress', 'request_id': msg['request_id'], 'payload': {'overall_percent': 10}}) + '\\n').encode())
            time.sleep(30)
"""
        # 1) Test cancellation via worker.cancel()
        mode_box = ['hang']
        cancel_manager = ResidentQueryWorkerManager(
            idle_timeout=30.0,
            command_builder=lambda *, worker_port, idle_timeout: [
                sys.executable, '-c', slow_or_crash_script, str(worker_port), mode_box[0],
            ],
        )
        try:
            from PySide6 import QtCore

            config = AppConfig(vault_path=str(Path('vault').resolve()), data_root=str(Path('data-root').resolve()))
            worker = QueryWorker(
                config=config,
                paths=SimpleNamespace(),
                query_text='cancel-me',
                copy_result=False,
                score_threshold=0.0,
                allowed_families=('markdown',),
                worker_manager=cancel_manager,
            )
            progress_seen = threading.Event()
            worker.progress.connect(lambda _p: progress_seen.set(), QtCore.Qt.ConnectionType.DirectConnection)
            results: list[tuple[object, str]] = []

            def run_in_thread() -> None:
                worker._using_resident = True
                try:
                    results.append(cancel_manager.run_query(
                        worker._request_payload(),
                        on_progress=lambda p: worker.progress.emit(p),
                        cancel_event=worker._cancel_event,
                    ))
                finally:
                    worker._using_resident = False

            th = threading.Thread(target=run_in_thread)
            th.start()
            self.assertTrue(progress_seen.wait(timeout=5.0))
            worker.cancel()
            th.join(timeout=5.0)
            self.assertFalse(th.is_alive())
            self.assertEqual(results, [(None, '查询已取消')])
            self.assertIsNone(cancel_manager.worker_pid)
        finally:
            cancel_manager.shutdown(graceful=False)

        # 2) Test mid-query crash triggers QueryWorker CPU-semantic fallback
        mode_box[0] = 'crash'
        crash_manager = ResidentQueryWorkerManager(
            idle_timeout=30.0,
            command_builder=lambda *, worker_port, idle_timeout: [
                sys.executable, '-c', slow_or_crash_script, str(worker_port), mode_box[0],
            ],
        )
        try:
            config = AppConfig(vault_path=str(Path('vault').resolve()), data_root=str(Path('data-root').resolve()))
            worker = QueryWorker(
                config=config,
                paths=SimpleNamespace(),
                query_text='crash-me',
                copy_result=False,
                score_threshold=0.0,
                allowed_families=('markdown',),
                worker_manager=crash_manager,
            )
            fallback_result = QueryResult(hits=[], context_text='', insights=QueryInsights())
            fallback_payload = {
                'status': 'ok',
                'query_text': 'crash-me',
                'copied': False,
                'score_threshold': 0.0,
                'allowed_families': ['markdown'],
                'result': query_result_to_payload(fallback_result),
                'status_snapshot': {},
            }
            successes: list[object] = []
            worker.succeeded.connect(successes.append)
            orig_run_child = worker._run_child

            def fake_run_child(req, *, use_resident=False):
                if use_resident:
                    return orig_run_child(req, use_resident=True)
                return fallback_payload, ''

            with patch.object(worker, '_run_child', side_effect=fake_run_child):
                worker._run()
            self.assertEqual(len(successes), 1)
            self.assertIn('semantic_query_process_cpu_recovered', successes[0].result.insights.runtime_warnings)
            self.assertIsNone(crash_manager.worker_pid)
        finally:
            crash_manager.shutdown(graceful=False)

    def test_query_workspace_lifecycle_shuts_down_or_invalidates_resident_worker(self) -> None:
        from PySide6 import QtWidgets
        from omniclip_rag.ui_next_qt.query_workspace import QueryWorkspace
        from omniclip_rag.ui_next_qt.theme import build_theme

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        del app
        root = Path(tempfile.mkdtemp(prefix='omniclip-qw-lifecycle-'))
        try:
            paths = ensure_data_paths(str(root / 'data'), str(root / 'vault'))
            config = AppConfig(vault_path=str(root / 'vault'), data_root=str(paths.global_root))
            qw = QueryWorkspace(
                config=config,
                paths=paths,
                language_code='zh-CN',
                theme=build_theme('dark', 100),
            )
            with patch('omniclip_rag.ui_next_qt.query_workspace.shutdown_resident_query_worker') as shutdown_mock, \
                 patch('omniclip_rag.ui_next_qt.query_workspace.get_resident_query_worker_manager') as mgr_mock:
                qw.update_runtime(config=config, paths=paths)
                mgr_mock.return_value.invalidate_for_config.assert_called_once_with(config)
                qw.set_external_block_state(blocked=False)
                shutdown_mock.assert_not_called()
                qw.set_external_block_state(blocked=True, title='重建中')
                shutdown_mock.assert_called_once_with(graceful=True)
                qw.shutdown()
                self.assertEqual(shutdown_mock.call_count, 2)
            qw.deleteLater()
        finally:
            _close_fault_handler()
            logging.shutdown()
            shutil.rmtree(root, ignore_errors=True)

    def test_resident_query_worker_cancel_during_startup_before_handshake_returns_promptly(self) -> None:
        hang_before_connect = 'import time; time.sleep(30)'
        manager = ResidentQueryWorkerManager(
            idle_timeout=30.0,
            startup_timeout=15.0,
            command_builder=lambda *, worker_port, idle_timeout: [
                sys.executable, '-c', hang_before_connect,
            ],
        )
        try:
            config = AppConfig(vault_path=str(Path('vault').resolve()), data_root=str(Path('data-root').resolve()))
            worker = QueryWorker(
                config=config,
                paths=SimpleNamespace(),
                query_text='cancel-before-handshake',
                copy_result=False,
                score_threshold=0.0,
                allowed_families=('markdown',),
                worker_manager=manager,
            )
            results: list[tuple[object, str]] = []

            def run_in_thread() -> None:
                worker._using_resident = True
                try:
                    results.append(manager.run_query(
                        worker._request_payload(),
                        cancel_event=worker._cancel_event,
                    ))
                finally:
                    worker._using_resident = False

            th = threading.Thread(target=run_in_thread)
            th.start()
            deadline = time.monotonic() + 5.0
            spawned_proc = None
            while time.monotonic() < deadline:
                with manager._state_lock:
                    spawned_proc = manager._process
                if spawned_proc is not None:
                    break
                time.sleep(0.02)
            self.assertIsNotNone(spawned_proc)

            cancel_started = time.monotonic()
            worker.cancel()
            th.join(timeout=3.0)
            elapsed = time.monotonic() - cancel_started

            self.assertFalse(th.is_alive())
            self.assertLess(elapsed, 2.5)
            self.assertEqual(results, [(None, '查询已取消')])
            self.assertIsNone(manager.worker_pid)
            self.assertIsNone(manager._job_handle)
            assert spawned_proc is not None
            self.assertIsNotNone(spawned_proc.poll())
        finally:
            manager.shutdown(graceful=False)

    def test_resident_query_worker_binds_owned_job_object_on_windows(self) -> None:
        if sys.platform != 'win32':
            self.skipTest('Windows JobObject ownership test')
        root = Path(tempfile.mkdtemp(prefix='omniclip-resident-job-test-'))
        manager = ResidentQueryWorkerManager(idle_timeout=30.0)
        try:
            cfg = self._build_indexed_vault(
                root / 'data',
                root / 'vault',
                '- JobObjectOwnership\n  - 仅作用于自有句柄\n',
            )
            req = {
                'config': config_to_payload(cfg),
                'query_text': 'JobObjectOwnership',
                'copy_result': False,
                'score_threshold': 0.0,
                'allowed_families': ['markdown'],
                'query_mode': 'hybrid',
            }
            payload, err = manager.run_query(req)
            self.assertEqual(err, '')
            assert payload is not None
            with manager._state_lock:
                job_handle = manager._job_handle
            self.assertIsNotNone(job_handle)
            manager.shutdown(graceful=True)
            with manager._state_lock:
                self.assertIsNone(manager._job_handle)
                self.assertIsNone(manager._process)
        finally:
            manager.shutdown(graceful=False)
            _close_fault_handler()
            logging.shutdown()
            shutil.rmtree(root, ignore_errors=True)

    def test_windows_job_bind_failure_terminates_suspended_process_and_fails_explicitly(self) -> None:
        if sys.platform != 'win32':
            self.skipTest('Windows suspended JobObject bind failure test')
        from omniclip_rag.query_subprocess import _query_worker_kernel32

        real_kernel32 = _query_worker_kernel32()
        resume_calls: list[int] = []
        assign_calls: list[tuple[int, int]] = []

        class _Kernel32Wrapper:
            def __getattr__(self, name: str):
                return getattr(real_kernel32, name)

            def AssignProcessToJobObject(self, job, proc):
                assign_calls.append((int(getattr(job, 'value', job) or 0), int(getattr(proc, 'value', proc) or 0)))
                return 0

            def ResumeThread(self, thread_handle):
                resume_calls.append(int(getattr(thread_handle, 'value', thread_handle) or 0))
                return real_kernel32.ResumeThread(thread_handle)

        manager = ResidentQueryWorkerManager(
            idle_timeout=30.0,
            command_builder=lambda *, worker_port, idle_timeout: [
                sys.executable, '-c', 'import time; time.sleep(10)',
            ],
        )
        config = AppConfig(vault_path=str(Path('vault').resolve()), data_root=str(Path('data-root').resolve()))
        req = {
            'config': config_to_payload(config),
            'query_text': 'bind-failure',
            'copy_result': False,
            'score_threshold': 0.0,
            'allowed_families': ['markdown'],
            'query_mode': 'hybrid',
        }
        try:
            with patch('omniclip_rag.query_subprocess._query_worker_kernel32', return_value=_Kernel32Wrapper()):
                payload, err = manager.run_query(req)
            self.assertIsNone(payload)
            self.assertIn('查询子进程启动失败', err)
            self.assertTrue(assign_calls)
            self.assertEqual(resume_calls, [])
            self.assertIsNone(manager.worker_pid)
            with manager._state_lock:
                self.assertIsNone(manager._job_handle)
                self.assertIsNone(manager._process)
        finally:
            manager.shutdown(graceful=False)
