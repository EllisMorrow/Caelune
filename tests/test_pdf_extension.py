import os
import shutil
import sys
import threading
import time
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pytest
from pypdf import PdfWriter, get_configuration
from pypdf.errors import PdfReadError
from pypdf.generic import ArrayObject, DictionaryObject, NameObject, NumberObject

import omniclip_rag  # noqa: F401

from omniclip_rag.config import AppConfig, ensure_data_paths
from omniclip_rag.errors import BuildCancelledError
from omniclip_rag.extensions import service as extension_service
from omniclip_rag.extensions.build_state import read_extension_build_state
from omniclip_rag.extensions.models import ExtensionDirectoryState, ExtensionIndexState, ExtensionSourceDirectory
from omniclip_rag.extensions.normalizers.pdf import normalize_pdf_pages
from omniclip_rag.extensions.registry import ExtensionRegistry, ExtensionRegistryState
from omniclip_rag.extensions.service import PdfExtensionService
from omniclip_rag.extensions.paths import build_extension_data_paths
from omniclip_rag.extensions.parsers.pdf import extract_pdf_pages, inspect_pdf_file, parse_pdf_file
from omniclip_rag.models import ChunkRecord, ParsedFile
from omniclip_rag.service import OmniClipService
from omniclip_rag.storage import MetadataStore

ROOT = Path(__file__).resolve().parents[1]
TEST_ROOT = ROOT / '.tmp' / 'test_pdf_extension'


@pytest.mark.parametrize('cyclic', [False, True])
def test_pdf_deep_page_tree_retry(tmp_path, cyclic):
    writer = PdfWriter()
    page = writer.add_blank_page(width=100, height=200)
    root = writer.root_object.raw_get('/Pages')
    parent = root
    for _ in range(105):
        node = DictionaryObject({
            NameObject('/Type'): NameObject('/Pages'),
            NameObject('/Count'): NumberObject(1),
            NameObject('/Parent'): parent,
        })
        reference = writer._add_object(node)
        parent.get_object()[NameObject('/Kids')] = ArrayObject([reference])
        parent = reference
    page[NameObject('/Parent')] = parent
    parent.get_object()[NameObject('/Kids')] = ArrayObject([root if cyclic else page.indirect_reference])
    output = BytesIO()
    writer.write(output)
    path = tmp_path / 'deep.pdf'
    path.write_bytes(output.getvalue())

    if cyclic:
        with pytest.raises(PdfReadError, match='cyclic page references'):
            inspect_pdf_file(path, isolated=False)
    else:
        assert inspect_pdf_file(path, isolated=False)['page_count'] == 1
        assert extract_pdf_pages(path, isolated=False) == [{'page_no': 1, 'text': ''}]
    assert get_configuration().page_tree_maximum_depth == 100


class _FakeProgressVectorIndex:
    def __init__(self) -> None:
        self.rebuild_doc_counts: list[int] = []
        self.upsert_doc_counts: list[int] = []
        self.deleted_batches: list[list[str]] = []
        self.stored_chunk_ids: set[str] = set()

    def rebuild(self, documents, *, total=None, on_progress=None, pause_event=None, cancel_event=None, progress_offset=0, reset_index=True):
        del total, pause_event, progress_offset, reset_index
        docs = list(documents)
        self.rebuild_doc_counts.append(len(docs))
        self.stored_chunk_ids = {str(doc.get('chunk_id') or '') for doc in docs if str(doc.get('chunk_id') or '')}
        if cancel_event is not None and cancel_event.is_set():
            raise BuildCancelledError('cancelled')
        if on_progress is not None and docs:
            on_progress({'current': len(docs), 'total': len(docs), 'written_count': len(docs), 'eta_seconds': 0})

    def upsert(self, documents, *, on_progress=None, pause_event=None, cancel_event=None):
        del pause_event
        docs = list(documents)
        self.upsert_doc_counts.append(len(docs))
        self.stored_chunk_ids.update(str(doc.get('chunk_id') or '') for doc in docs if str(doc.get('chunk_id') or ''))
        if not docs:
            return
        halfway = max(len(docs) // 2, 1)
        if on_progress is not None:
            on_progress({'current': halfway, 'total': len(docs), 'written_count': halfway, 'eta_seconds': 2})
        if cancel_event is not None and cancel_event.is_set():
            raise BuildCancelledError('cancelled')
        if on_progress is not None:
            on_progress({'current': len(docs), 'total': len(docs), 'written_count': len(docs), 'eta_seconds': 0})

    def delete(self, chunk_ids):
        batch = list(chunk_ids)
        self.deleted_batches.append(batch)
        self.stored_chunk_ids.difference_update(batch)

    def existing_chunk_ids(self, chunk_ids):
        return {str(cid) for cid in chunk_ids if str(cid) in self.stored_chunk_ids}

    def search(self, query_text, limit):
        del query_text, limit
        return []

    def warmup(self):
        return {}

    def status(self):
        return {'table_ready': True}

    def reset(self):
        return None


class PdfExtensionTests(unittest.TestCase):
    def setUp(self) -> None:
        if TEST_ROOT.exists():
            shutil.rmtree(TEST_ROOT, ignore_errors=True)

    def tearDown(self) -> None:
        if TEST_ROOT.exists():
            shutil.rmtree(TEST_ROOT, ignore_errors=True)

    def test_normalize_pdf_pages_merges_soft_wrapped_lines(self) -> None:
        rows = normalize_pdf_pages(
            [
                {
                    'page_no': 1,
                    'text': 'This line has no period\nand continues here.\n\nNew paragraph starts.',
                }
            ]
        )

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['page_no'], 1)
        self.assertEqual(rows[0]['text'], 'This line has no period and continues here.')
        self.assertEqual(rows[1]['text'], 'New paragraph starts.')

    def test_parse_pdf_file_extracts_page_label_and_stitched_paragraphs(self) -> None:
        source_root = TEST_ROOT / 'pdf_source'
        source_root.mkdir(parents=True, exist_ok=True)
        pdf_path = source_root / 'guide.pdf'
        write_text_pdf(
            pdf_path,
            [
                'This line has no period',
                'and continues here.',
                'New paragraph starts.',
            ],
        )

        parsed = parse_pdf_file(source_root, pdf_path)

        self.assertEqual(parsed.kind, 'pdf')
        self.assertEqual(parsed.title, 'guide.pdf')
        self.assertGreaterEqual(len(parsed.chunks), 2)
        self.assertEqual(parsed.chunks[0].anchor, '第 1 页')
        self.assertIn('This line has no period and continues here.', [chunk.raw_text for chunk in parsed.chunks])

    def test_pdf_full_rebuild_skips_broken_files_and_uses_isolated_storage(self) -> None:
        vault = TEST_ROOT / 'vault'
        vault.mkdir(parents=True, exist_ok=True)
        (vault / 'note.md').write_text('# Main\n\nMarkdown should stay isolated.', encoding='utf-8')
        pdf_root = TEST_ROOT / 'pdf_source'
        pdf_root.mkdir(parents=True, exist_ok=True)
        write_text_pdf(pdf_root / 'guide.pdf', ['PdfUniqueToken', 'continues here.'])
        (pdf_root / 'broken.pdf').write_bytes(b'not-a-real-pdf')

        paths = ensure_data_paths(str(TEST_ROOT / 'data'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
        state = ExtensionRegistryState()
        state.pdf_config.enabled = True
        state.pdf_config.source_directories = [
            ExtensionSourceDirectory(
                path=str(pdf_root),
                selected=True,
                state=ExtensionDirectoryState.ENABLED,
            )
        ]
        ExtensionRegistry().save(paths, state)

        service = PdfExtensionService(config, paths)
        try:
            report = service.full_rebuild()
        finally:
            service.close()

        self.assertEqual(report.indexed_files, 1)
        self.assertEqual(report.skipped_files, 1)
        isolated_paths = build_extension_data_paths(paths, 'pdf')
        self.assertTrue(isolated_paths.sqlite_file.exists())
        self.assertIn('extensions', str(isolated_paths.sqlite_file))

        main_store = MetadataStore(paths.sqlite_file)
        try:
            self.assertEqual(main_store.stats()['files'], 0)
        finally:
            main_store.close()

        reloaded = ExtensionRegistry().load(paths)
        self.assertEqual(reloaded.snapshot.pdf.index_state, ExtensionIndexState.READY)
        self.assertEqual(reloaded.snapshot.pdf.indexed_document_count, 1)

    def test_pdf_preflight_tolerates_missing_pypdf_metadata_when_module_is_bundled(self) -> None:
        vault = TEST_ROOT / 'vault_preflight'
        vault.mkdir(parents=True, exist_ok=True)
        pdf_root = TEST_ROOT / 'pdf_preflight'
        pdf_root.mkdir(parents=True, exist_ok=True)
        write_text_pdf(pdf_root / 'guide.pdf', ['Pdf preflight token'])

        paths = ensure_data_paths(str(TEST_ROOT / 'data_preflight'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
        state = ExtensionRegistryState()
        state.pdf_config.enabled = True
        state.pdf_config.source_directories = [
            ExtensionSourceDirectory(path=str(pdf_root), selected=True, state=ExtensionDirectoryState.ENABLED)
        ]
        ExtensionRegistry().save(paths, state)

        service = PdfExtensionService(config, paths)
        try:
            with patch(
                'omniclip_rag.extensions.service.importlib_metadata.version',
                side_effect=extension_service.importlib_metadata.PackageNotFoundError('pypdf'),
            ):
                report = service.preflight()
        finally:
            service.close()

        self.assertEqual(report.total_files, 1)
        self.assertEqual(report.skipped_files, 0)
        self.assertGreater(report.total_bytes, 0)

    def test_pdf_preflight_emits_inspection_progress_without_extracting_text(self) -> None:
        vault = TEST_ROOT / 'vault_preflight_progress'
        vault.mkdir(parents=True, exist_ok=True)
        pdf_root = TEST_ROOT / 'pdf_preflight_progress'
        pdf_root.mkdir(parents=True, exist_ok=True)
        write_text_pdf(pdf_root / 'guide.pdf', ['Pdf preflight progress token'])

        paths = ensure_data_paths(str(TEST_ROOT / 'data_preflight_progress'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
        state = ExtensionRegistryState()
        state.pdf_config.enabled = True
        state.pdf_config.source_directories = [
            ExtensionSourceDirectory(path=str(pdf_root), selected=True, state=ExtensionDirectoryState.ENABLED)
        ]
        ExtensionRegistry().save(paths, state)

        progress_events: list[dict[str, object]] = []
        service = PdfExtensionService(config, paths)
        try:
            with patch('omniclip_rag.extensions.service._extract_pdf_pages', side_effect=AssertionError('preflight must stay lightweight')):
                report = service.preflight(on_progress=progress_events.append)
        finally:
            service.close()

        self.assertEqual(report.total_files, 1)
        self.assertEqual(report.total_pages, 1)
        stage_sequence = [str(item.get('stage_status') or '') for item in progress_events]
        self.assertIn('scan_sources', stage_sequence)
        self.assertIn('inspect_pdf', stage_sequence)
        self.assertIn('finalizing', stage_sequence)

    def test_pdf_scan_once_vector_upsert_emits_progress_after_92_percent(self) -> None:
        vault = TEST_ROOT / 'vault_scan_progress'
        vault.mkdir(parents=True, exist_ok=True)
        pdf_root = TEST_ROOT / 'pdf_scan_progress'
        pdf_root.mkdir(parents=True, exist_ok=True)
        pdf_path = pdf_root / 'guide.pdf'
        write_text_pdf(pdf_path, ['Pdf progress token v1'])

        paths = ensure_data_paths(str(TEST_ROOT / 'data_scan_progress'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
        state = ExtensionRegistryState()
        state.pdf_config.enabled = True
        state.pdf_config.source_directories = [
            ExtensionSourceDirectory(path=str(pdf_root), selected=True, state=ExtensionDirectoryState.ENABLED)
        ]
        ExtensionRegistry().save(paths, state)

        fake_vector_index = _FakeProgressVectorIndex()
        service = PdfExtensionService(config, paths)
        service._vector_enabled = True
        service.vector_index = fake_vector_index
        try:
            service.full_rebuild()
            time.sleep(0.02)
            write_text_pdf(pdf_path, ['Pdf progress token v2'])
            progress_events: list[dict[str, object]] = []
            report = service.scan_once(on_progress=progress_events.append)
        finally:
            service.close()

        self.assertFalse(report.cancelled)
        self.assertTrue(fake_vector_index.upsert_doc_counts)
        write_vector_events = [item for item in progress_events if str(item.get('stage_status') or '') == 'write_vector']
        self.assertTrue(write_vector_events)
        self.assertTrue(any(float(item.get('overall_percent') or 0.0) > 92.0 for item in write_vector_events))

    def test_pdf_full_rebuild_regroups_oversized_text_carrier_and_writes_issue_log(self) -> None:
        vault = TEST_ROOT / 'vault_oversized'
        vault.mkdir(parents=True, exist_ok=True)
        pdf_root = TEST_ROOT / 'pdf_oversized'
        pdf_root.mkdir(parents=True, exist_ok=True)
        pdf_path = pdf_root / 'huge.pdf'
        pdf_path.write_bytes(b'%PDF-oversized-placeholder')

        paths = ensure_data_paths(str(TEST_ROOT / 'data_oversized'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
        state = ExtensionRegistryState()
        state.pdf_config.enabled = True
        state.pdf_config.source_directories = [
            ExtensionSourceDirectory(path=str(pdf_root), selected=True, state=ExtensionDirectoryState.ENABLED)
        ]
        ExtensionRegistry().save(paths, state)

        service = PdfExtensionService(config, paths)
        try:
            with patch(
                'omniclip_rag.extensions.service._parse_pdf_file',
                return_value=build_oversized_parsed_file(pdf_root, pdf_path, kind='pdf'),
            ):
                report = service.full_rebuild()
                manifest = service.store.fetch_file_manifest()
        finally:
            service.close()

        self.assertEqual(report.indexed_files, 1)
        self.assertEqual(report.skipped_files, 0)
        self.assertEqual(report.regrouped_files, 1)
        self.assertTrue(report.issue_log_path)
        self.assertIn('huge.pdf', manifest)
        self.assertLess(report.indexed_chunks, 5501)
        issue_lines = Path(report.issue_log_path).read_text(encoding='utf-8').splitlines()
        self.assertTrue(issue_lines)
        self.assertIn('regrouped_oversized_text_carrier', issue_lines[0])

    def test_main_query_broker_returns_pdf_hits_with_page_identity(self) -> None:
        vault = TEST_ROOT / 'vault_query'
        vault.mkdir(parents=True, exist_ok=True)
        (vault / 'note.md').write_text('# Main\n\nMarkdown content unrelated to the PDF token.', encoding='utf-8')
        pdf_root = TEST_ROOT / 'pdf_query'
        pdf_root.mkdir(parents=True, exist_ok=True)
        write_text_pdf(pdf_root / 'guide.pdf', ['PhaseThreePdfMagicToken', 'and supporting context.'])

        paths = ensure_data_paths(str(TEST_ROOT / 'data_query'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)

        registry_state = ExtensionRegistryState()
        registry_state.pdf_config.enabled = True
        registry_state.pdf_config.source_directories = [
            ExtensionSourceDirectory(
                path=str(pdf_root),
                selected=True,
                state=ExtensionDirectoryState.ENABLED,
            )
        ]
        ExtensionRegistry().save(paths, registry_state)

        pdf_service = PdfExtensionService(config, paths)
        try:
            pdf_service.full_rebuild()
        finally:
            pdf_service.close()

        main_service = OmniClipService(config, paths)
        try:
            main_service.rebuild_index()
            result = main_service.query('PhaseThreePdfMagicToken', limit=5, score_threshold=0)
        finally:
            main_service.close()

        pdf_hits = [hit for hit in result.hits if hit.source_family == 'pdf']
        self.assertTrue(pdf_hits)
        self.assertEqual(pdf_hits[0].page_no, 1)
        self.assertEqual(pdf_hits[0].source_kind, 'pdf')
        self.assertIn('PDF · guide.pdf · 第 1 页', pdf_hits[0].title)
        self.assertEqual(pdf_hits[0].source_label, 'PDF · guide.pdf · 第 1 页')
        self.assertEqual(pdf_hits[0].anchor, '第 1 页')

    def test_pdf_full_rebuild_cancel_marks_resumable_state(self) -> None:
        vault = TEST_ROOT / 'vault_cancel'
        vault.mkdir(parents=True, exist_ok=True)
        pdf_root = TEST_ROOT / 'pdf_cancel'
        pdf_root.mkdir(parents=True, exist_ok=True)
        write_text_pdf(pdf_root / 'guide.pdf', ['Pdf cancel token'])

        paths = ensure_data_paths(str(TEST_ROOT / 'data_cancel'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
        state = ExtensionRegistryState()
        state.pdf_config.enabled = True
        state.pdf_config.source_directories = [
            ExtensionSourceDirectory(path=str(pdf_root), selected=True, state=ExtensionDirectoryState.ENABLED)
        ]
        ExtensionRegistry().save(paths, state)

        cancel_event = threading.Event()
        cancel_event.set()
        service = PdfExtensionService(config, paths)
        try:
            report = service.full_rebuild(cancel_event=cancel_event)
        finally:
            service.close()

        self.assertTrue(report.cancelled)
        self.assertTrue(report.resume_available)
        reloaded = ExtensionRegistry().load(paths)
        self.assertEqual(reloaded.snapshot.pdf.index_state, ExtensionIndexState.RESUMABLE)
        build_state = read_extension_build_state(build_extension_data_paths(paths, 'pdf'))
        self.assertIsInstance(build_state, dict)
        self.assertEqual(str(build_state.get('status') or ''), 'resumable')

    def test_pdf_full_rebuild_runtime_failure_marks_resumable_state(self) -> None:
        vault = TEST_ROOT / 'vault_failure'
        vault.mkdir(parents=True, exist_ok=True)
        pdf_root = TEST_ROOT / 'pdf_failure'
        pdf_root.mkdir(parents=True, exist_ok=True)
        write_text_pdf(pdf_root / 'guide.pdf', ['Pdf fatal token'])

        paths = ensure_data_paths(str(TEST_ROOT / 'data_failure'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
        state = ExtensionRegistryState()
        state.pdf_config.enabled = True
        state.pdf_config.source_directories = [
            ExtensionSourceDirectory(path=str(pdf_root), selected=True, state=ExtensionDirectoryState.ENABLED)
        ]
        ExtensionRegistry().save(paths, state)

        progress_events: list[dict[str, object]] = []
        service = PdfExtensionService(config, paths)
        try:
            with patch.object(service, '_replace_one_pdf', side_effect=RuntimeError('pdf_fatal_failure')):
                with self.assertRaisesRegex(RuntimeError, 'pdf_fatal_failure'):
                    service.full_rebuild(on_progress=progress_events.append)
        finally:
            service.close()

        reloaded = ExtensionRegistry().load(paths)
        self.assertEqual(reloaded.snapshot.pdf.index_state, ExtensionIndexState.RESUMABLE)
        self.assertTrue(reloaded.snapshot.pdf.resume_available)
        self.assertFalse(reloaded.snapshot.pdf.query_ready)
        build_state = read_extension_build_state(build_extension_data_paths(paths, 'pdf'))
        self.assertIsInstance(build_state, dict)
        self.assertEqual(str(build_state.get('status') or ''), 'resumable')
        self.assertIn('pdf_fatal_failure', str(build_state.get('last_error') or ''))
        self.assertTrue(progress_events)

    def test_pdf_build_watchdog_writes_diagnostic_report_when_parse_stalls(self) -> None:
        vault = TEST_ROOT / 'vault_watchdog'
        vault.mkdir(parents=True, exist_ok=True)
        pdf_root = TEST_ROOT / 'pdf_watchdog'
        pdf_root.mkdir(parents=True, exist_ok=True)
        write_text_pdf(pdf_root / 'guide.pdf', ['Pdf watchdog token'])

        paths = ensure_data_paths(str(TEST_ROOT / 'data_watchdog'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
        state = ExtensionRegistryState()
        state.pdf_config.enabled = True
        state.pdf_config.source_directories = [
            ExtensionSourceDirectory(path=str(pdf_root), selected=True, state=ExtensionDirectoryState.ENABLED)
        ]
        ExtensionRegistry().save(paths, state)

        progress_events: list[dict[str, object]] = []
        service = PdfExtensionService(config, paths)
        original_replace = service._replace_one_pdf

        def slow_replace(source_root: Path, pdf_path: Path, *, build_context=None):
            time.sleep(0.12)
            return original_replace(source_root, pdf_path, build_context=build_context)

        try:
            with patch('omniclip_rag.extensions.service.EXTENSION_BUILD_HEARTBEAT_SECONDS', 0.02), \
                patch('omniclip_rag.extensions.service.EXTENSION_BUILD_WATCHDOG_STALL_SECONDS', 0.05), \
                patch('omniclip_rag.extensions.service.EXTENSION_BUILD_WATCHDOG_REPEAT_SECONDS', 0.05), \
                patch.object(service, '_replace_one_pdf', side_effect=slow_replace):
                report = service.full_rebuild(on_progress=progress_events.append)
        finally:
            service.close()

        self.assertGreaterEqual(report.indexed_files, 1)
        self.assertTrue(any(bool(item.get('watchdog_stalled')) for item in progress_events))
        diagnostics_dir = build_extension_data_paths(paths, 'pdf').logs_dir / 'diagnostics'
        diagnostics = sorted(diagnostics_dir.glob('pdf-build-watchdog-*.json'))
        self.assertTrue(diagnostics)


def write_text_pdf(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(build_text_pdf(lines))


def build_oversized_parsed_file(source_root: Path, absolute_path: Path, *, kind: str) -> ParsedFile:
    source_root = source_root.resolve()
    absolute_path = absolute_path.resolve()
    stat = absolute_path.stat()
    relative_path = str(absolute_path.relative_to(source_root)).replace('\\', '/')
    chunks: list[ChunkRecord] = []
    for index in range(5501):
        page_no = (index // 80) + 1
        text = f'第{index + 1}段中文正文。'
        chunks.append(
            ChunkRecord(
                chunk_id=f'{relative_path}::pdf::{index + 1}',
                source_path=relative_path,
                kind=kind,
                block_id=None,
                parent_chunk_id=None,
                title=absolute_path.name,
                anchor=f'第 {page_no} 页',
                raw_text=text,
                properties={'page_no': str(page_no)},
                refs=[],
                position=index,
                depth=0,
                line_start=page_no,
                line_end=page_no,
            )
        )
    return ParsedFile(
        vault_root=source_root,
        absolute_path=absolute_path,
        relative_path=relative_path,
        title=absolute_path.name,
        kind=kind,
        page_properties={},
        chunks=chunks,
        content_hash='oversized-pdf',
        mtime=float(stat.st_mtime),
        size=int(stat.st_size),
    )


def build_text_pdf(lines: list[str]) -> bytes:
    y = 760
    operations: list[str] = []
    for line in lines:
        safe = line.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')
        operations.append(f'BT /F1 12 Tf 72 {y} Td ({safe}) Tj ET')
        y -= 18
    stream = '\n'.join(operations).encode('latin-1')
    objects = [
        b'1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n',
        b'2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n',
        b'3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n',
        b'4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n',
        f'5 0 obj << /Length {len(stream)} >> stream\n'.encode('ascii') + stream + b'\nendstream endobj\n',
    ]
    parts = [b'%PDF-1.4\n']
    offsets = [0]
    current = len(parts[0])
    for obj in objects:
        offsets.append(current)
        parts.append(obj)
        current += len(obj)
    xref_start = current
    xref = [f'xref\n0 {len(offsets)}\n'.encode('ascii'), b'0000000000 65535 f \n']
    for offset in offsets[1:]:
        xref.append(f'{offset:010d} 00000 n \n'.encode('ascii'))
    trailer = f'trailer << /Root 1 0 R /Size {len(offsets)} >>\nstartxref\n{xref_start}\n%%EOF\n'.encode('ascii')
    return b''.join(parts + xref + [trailer])


class PdfIncrementalDedupTests(unittest.TestCase):
    def test_pdf_parse_failure_preserves_index_and_retries(self) -> None:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'pdfs'
            source.mkdir()
            target = source / 'test.pdf'
            write_text_pdf(target, ['Original PDF phrase'])
            paths = ensure_data_paths(str(root / 'data'), str(source))
            config = AppConfig(vault_path=str(source), data_root=str(paths.global_root), vector_backend='disabled')
            state = ExtensionRegistryState()
            state.pdf_config.enabled = True
            state.pdf_config.source_directories = [
                ExtensionSourceDirectory(path=str(source), selected=True, state=ExtensionDirectoryState.ENABLED)
            ]
            ExtensionRegistry().save(paths, state)
            svc = PdfExtensionService(config, paths, probe_vector_runtime=False)
            try:
                self.assertEqual(svc.scan_once(source_paths=[str(source)]).skipped_files, 0)
                target.write_bytes(b'Invalid replacement PDF')
                self.assertEqual(svc.scan_once(source_paths=[str(source)]).skipped_files, 1)
                self.assertTrue(svc.store.search_candidates('Original PDF phrase', 5))
                retry = extension_service._read_extension_index_signature(svc.extension_paths)
                self.assertIn(str(target.resolve()), retry['retry_paths'])
                write_text_pdf(target, ['New replacement PDF phrase'])
                self.assertEqual(svc.scan_once(source_paths=[str(source)]).skipped_files, 0)
                self.assertTrue(svc.store.search_candidates('New replacement PDF phrase', 5))
                self.assertEqual(svc.scan_once(source_paths=[str(source)]).parsed_files, 0)
            finally:
                svc.close()

    def test_cancelled_pdf_source_update_retries_same_file_on_next_update(self) -> None:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'source'
            source.mkdir()
            target = source / 'test.pdf'
            write_text_pdf(target, ['Pdf retry after cancellation'])
            paths = ensure_data_paths(str(root / 'data'), str(source))
            config = AppConfig(vault_path=str(source), data_root=str(paths.global_root), vector_backend='disabled')
            state = ExtensionRegistryState()
            state.pdf_config.enabled = True
            state.pdf_config.source_directories = [
                ExtensionSourceDirectory(path=str(source), selected=True, state=ExtensionDirectoryState.ENABLED)
            ]
            ExtensionRegistry().save(paths, state)
            svc = PdfExtensionService(config, paths, probe_vector_runtime=False)
            svc._vector_enabled = True
            svc.vector_index = _FakeProgressVectorIndex()
            cancelled = threading.Event()
            progress = []

            def stop_during_write(payload):
                progress.append(payload)
                if payload.get('stage_status') == 'write_vector':
                    cancelled.set()

            try:
                report = svc.scan_once(source_paths=[str(source)], on_progress=stop_during_write, cancel_event=cancelled)
                self.assertTrue(report.cancelled)
                self.assertTrue(any(item.get('stage_status') == 'write_vector' for item in progress))
                pending = read_extension_build_state(svc.extension_paths)
                self.assertIn(str(target.resolve()), pending['retry_paths'])
                self.assertFalse(svc.vector_index.stored_chunk_ids)
                retried = svc.scan_once(source_paths=[str(source)])
                self.assertEqual(retried.parsed_files, 1)
                self.assertEqual(retried.reencoded_chunks, 1)
                self.assertTrue(svc.store.search_candidates('retry after cancellation', 5))
                self.assertIsNone(read_extension_build_state(svc.extension_paths))
            finally:
                svc.close()

    def test_pdf_scan_once_skips_unchanged_and_guards_old_incomplete_and_settings_changes(self) -> None:
        import tempfile

        root = Path(tempfile.mkdtemp(prefix='omniclip-pdf-dedup-'))
        try:
            vault = root / 'vault'
            vault.mkdir()
            pdf_root = root / 'pdfs'
            pdf_root.mkdir()
            pdf_path = pdf_root / 'guide.pdf'
            write_text_pdf(pdf_path, ['Pdf dedup initial v1'])

            paths = ensure_data_paths(str(root / 'data'), str(vault))
            # 1) Keyword-only index (vector_backend='disabled')
            kw_cfg = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
            state = ExtensionRegistryState()
            state.pdf_config.enabled = True
            state.pdf_config.source_directories = [
                ExtensionSourceDirectory(path=str(pdf_root), selected=True, state=ExtensionDirectoryState.ENABLED)
            ]
            ExtensionRegistry().save(paths, state)

            svc_kw = PdfExtensionService(kw_cfg, paths, probe_vector_runtime=False)
            try:
                svc_kw.full_rebuild()
                new_mtime = pdf_path.stat().st_mtime + 15.0
                os.utime(pdf_path, (new_mtime, new_mtime))
                with patch('omniclip_rag.extensions.service._parse_pdf_file') as parse_mock:
                    rep_skip = svc_kw.scan_once()
                parse_mock.assert_not_called()
                self.assertEqual(rep_skip.unchanged_skipped_files, 1)
                self.assertEqual(rep_skip.parsed_files, 0)
                self.assertEqual(rep_skip.reencoded_chunks, 0)
                self.assertAlmostEqual(svc_kw.store.fetch_file_manifest()[str(pdf_path.resolve())][0], new_mtime, delta=0.5)

                # Real edit parses and updates text
                write_text_pdf(pdf_path, ['Pdf dedup modified v2'])
                rep_edit = svc_kw.scan_once()
                self.assertEqual(rep_edit.unchanged_skipped_files, 0)
                self.assertEqual(rep_edit.parsed_files, 1)
                self.assertTrue(svc_kw.store.search_candidates('modified v2', 5))
            finally:
                svc_kw.close()

            # 2) Vector-enabled index with safety guards
            vec_root = root / 'pdfs_vec'
            vec_root.mkdir()
            vec_pdf = vec_root / 'vec.pdf'
            write_text_pdf(vec_pdf, ['Vector pdf initial v1'])
            vec_paths = ensure_data_paths(str(root / 'data_vec'), str(vault))
            vec_cfg = AppConfig(vault_path=str(vault), data_root=str(vec_paths.global_root), vector_backend='lancedb', reranker_enabled=False)
            vec_state = ExtensionRegistryState()
            vec_state.pdf_config.enabled = True
            vec_state.pdf_config.source_directories = [
                ExtensionSourceDirectory(path=str(vec_root), selected=True, state=ExtensionDirectoryState.ENABLED)
            ]
            ExtensionRegistry().save(vec_paths, vec_state)

            fake_vec = _FakeProgressVectorIndex()
            fake_vec.status = lambda: {'backend': 'lancedb', 'table_ready': True, 'runtime_ready': True}
            svc_vec = PdfExtensionService(vec_cfg, vec_paths, probe_vector_runtime=False)
            svc_vec._vector_enabled = True
            svc_vec.vector_index = fake_vec
            try:
                svc_vec.full_rebuild()
                fake_vec.upsert_doc_counts.clear()
                fake_vec.deleted_batches.clear()

                bumped = vec_pdf.stat().st_mtime + 10.0
                os.utime(vec_pdf, (bumped, bumped))
                with patch('omniclip_rag.extensions.service._parse_pdf_file') as parse_mock:
                    rep_vec_skip = svc_vec.scan_once()
                parse_mock.assert_not_called()
                self.assertEqual(rep_vec_skip.unchanged_skipped_files, 1)
                self.assertEqual(rep_vec_skip.reencoded_chunks, 0)
                self.assertEqual(fake_vec.upsert_doc_counts, [])
                self.assertEqual(fake_vec.deleted_batches, [])

                # Real edit re-parses and re-upserts vectors
                write_text_pdf(vec_pdf, ['Vector pdf changed v2'])
                rep_vec_edit = svc_vec.scan_once()
                self.assertEqual(rep_vec_edit.parsed_files, 1)
                self.assertGreater(rep_vec_edit.reencoded_chunks, 0)
                self.assertTrue(fake_vec.upsert_doc_counts)

                # Guard A: Old index lacking index_signature.json MUST re-parse
                sig_file = svc_vec.extension_paths.state_dir / 'index_signature.json'
                sig_file.unlink()
                bumped += 10.0
                os.utime(vec_pdf, (bumped, bumped))
                rep_old = svc_vec.scan_once()
                self.assertEqual(rep_old.unchanged_skipped_files, 0)
                self.assertEqual(rep_old.parsed_files, 1)
                self.assertTrue(sig_file.exists())

                # Guard B: Incomplete chunk (empty rendered_text) MUST re-parse
                svc_vec.store.connection.execute('UPDATE chunks SET rendered_text = ""')
                svc_vec.store.connection.commit()
                bumped += 10.0
                os.utime(vec_pdf, (bumped, bumped))
                rep_incomplete = svc_vec.scan_once()
                self.assertEqual(rep_incomplete.unchanged_skipped_files, 0)
                self.assertEqual(rep_incomplete.parsed_files, 1)

                # Guard C: Missing vectors (table_ready == False) MUST re-parse
                fake_vec.upsert_doc_counts.clear()
                fake_vec.status = lambda: {'backend': 'lancedb', 'table_ready': False, 'runtime_ready': True}
                bumped += 10.0
                os.utime(vec_pdf, (bumped, bumped))
                rep_missing_vec = svc_vec.scan_once()
                self.assertEqual(rep_missing_vec.unchanged_skipped_files, 0)
                self.assertEqual(rep_missing_vec.parsed_files, 1)
                self.assertTrue(fake_vec.upsert_doc_counts)
                fake_vec.status = lambda: {'backend': 'lancedb', 'table_ready': True, 'runtime_ready': True}
                bumped += 10.0
                os.utime(vec_pdf, (bumped, bumped))
                svc_vec.scan_once()

                # Guard D: Parser settings changed MUST re-parse
                bumped += 10.0
                os.utime(vec_pdf, (bumped, bumped))
                with patch('omniclip_rag.extensions.service._pdf_parse_settings_signature', return_value='{"changed":true}'):
                    rep_settings = svc_vec.scan_once()
                self.assertEqual(rep_settings.unchanged_skipped_files, 0)
                self.assertEqual(rep_settings.parsed_files, 1)

                # Guard E: Table is ready, but target file's vector chunk is missing -> MUST NOT skip and MUST restore
                target_chunk_id = svc_vec.store.get_chunk_ids_for_paths([str(vec_pdf.resolve())])[0]
                fake_vec.stored_chunk_ids.discard(target_chunk_id)
                fake_vec.stored_chunk_ids.add('other-pdf-chunk-present')
                fake_vec.upsert_doc_counts.clear()
                bumped += 10.0
                os.utime(vec_pdf, (bumped, bumped))
                rep_per_file_missing = svc_vec.scan_once()
                self.assertEqual(rep_per_file_missing.unchanged_skipped_files, 0)
                self.assertEqual(rep_per_file_missing.parsed_files, 1)
                self.assertGreater(rep_per_file_missing.reencoded_chunks, 0)
                self.assertIn(target_chunk_id, fake_vec.stored_chunk_ids)
            finally:
                svc_vec.close()
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_pdf_removes_default_hard_limits_and_adapts_worker_memory(self) -> None:
        from omniclip_rag.extensions.parsers import pdf as pdf_parser

        self.assertEqual(pdf_parser.MAX_PDF_FILE_BYTES, 0)
        self.assertEqual(pdf_parser.MAX_PDF_PAGES, 0)
        self.assertEqual(pdf_parser._compute_adaptive_pdf_worker_memory_mb(available_mb=1024), 384)
        self.assertEqual(pdf_parser._compute_adaptive_pdf_worker_memory_mb(available_mb=4096), 1792)
        self.assertEqual(pdf_parser._compute_adaptive_pdf_worker_memory_mb(available_mb=16384), 4096)
        self.assertEqual(pdf_parser._compute_adaptive_pdf_worker_memory_mb(96, available_mb=16384), 96)

        from pypdf import PdfWriter

        sample = TEST_ROOT / 'explicit_limits.pdf'
        sample.parent.mkdir(parents=True, exist_ok=True)
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        writer.add_blank_page(width=200, height=200)
        with sample.open('wb') as handle:
            writer.write(handle)
        info = pdf_parser.inspect_pdf_file(sample, isolated=False)
        self.assertEqual(info['page_count'], 2)
        with self.assertRaises(ValueError):
            pdf_parser.inspect_pdf_file(sample, max_file_bytes=4, isolated=False)
        with self.assertRaises(ValueError):
            pdf_parser.inspect_pdf_file(sample, max_pages=1, isolated=False)

    def test_pdf_worker_progress_heartbeat_prevents_false_timeout_and_detects_stall(self) -> None:
        from omniclip_rag.extensions.parsers import pdf as pdf_parser

        sample = TEST_ROOT / 'heartbeat_worker.pdf'
        sample.parent.mkdir(parents=True, exist_ok=True)
        write_text_pdf(sample, ['Heartbeat page'])
        pdf_parser.shutdown_pdf_worker()
        try:
            heartbeat_worker_code = '\n'.join(
                [
                    'import json, os, socket, sys, time',
                    's = socket.socket()',
                    's.connect(("127.0.0.1", int(sys.argv[1])))',
                    's.sendall((json.dumps({"auth": os.environ["OMNICLIP_PDF_WORKER_TOKEN"]}) + "\\n").encode())',
                    's.recv(4096)',
                    'for p in (1, 2, 3):',
                    '    time.sleep(0.14)',
                    '    s.sendall((json.dumps({"event": "progress", "page_no": p, "total_pages": 3}) + "\\n").encode())',
                    'time.sleep(0.14)',
                    's.sendall((json.dumps({"ok": True, "result": [{"page_no": 1, "text": "alive"}]}) + "\\n").encode())',
                ]
            )
            progress_ticks: list[dict[str, object]] = []
            with patch(
                'omniclip_rag.extensions.parsers.pdf._pdf_worker_command',
                side_effect=lambda port: [sys.executable, '-c', heartbeat_worker_code, str(port)],
            ):
                pages = pdf_parser.extract_pdf_pages(
                    sample,
                    timeout=0.30,
                    isolated=True,
                    on_progress=progress_ticks.append,
                )
            self.assertEqual(pages, [{'page_no': 1, 'text': 'alive'}])
            self.assertEqual([int(item['page_no']) for item in progress_ticks], [1, 2, 3])

            pdf_parser.shutdown_pdf_worker()
            stall_worker_code = (
                'import json, os, socket, sys, time; '
                's = socket.socket(); s.connect(("127.0.0.1", int(sys.argv[1]))); '
                's.sendall((json.dumps({"auth": os.environ["OMNICLIP_PDF_WORKER_TOKEN"]}) + "\\n").encode()); '
                's.recv(4096); time.sleep(2.0)'
            )
            with patch(
                'omniclip_rag.extensions.parsers.pdf._pdf_worker_command',
                side_effect=lambda port: [sys.executable, '-c', stall_worker_code, str(port)],
            ):
                with self.assertRaises(TimeoutError):
                    pdf_parser.extract_pdf_pages(sample, timeout=0.25, isolated=True)
        finally:
            pdf_parser.shutdown_pdf_worker()

    def test_pdf_worker_retries_once_on_memory_error_with_expanded_budget(self) -> None:
        from omniclip_rag.extensions.parsers import pdf as pdf_parser

        sample = TEST_ROOT / 'retry_oom_worker.pdf'
        sample.parent.mkdir(parents=True, exist_ok=True)
        write_text_pdf(sample, ['Retry OOM page'])
        pdf_parser.shutdown_pdf_worker()
        attempt_counter = {'count': 0}
        seen_limits: list[int] = []

        def fake_assign_job(pid: int, *, max_memory_mb: int = 512):
            del pid
            seen_limits.append(int(max_memory_mb))
            return object()

        mem_err_worker = (
            'import json, os, socket, sys; '
            's = socket.socket(); s.connect(("127.0.0.1", int(sys.argv[1]))); '
            's.sendall((json.dumps({"auth": os.environ["OMNICLIP_PDF_WORKER_TOKEN"]}) + "\\n").encode()); '
            's.recv(4096); '
            's.sendall((json.dumps({"ok": False, "error_class": "MemoryError", "error_message": "MemoryError"}) + "\\n").encode())'
        )
        ok_worker = (
            'import json, os, socket, sys; '
            's = socket.socket(); s.connect(("127.0.0.1", int(sys.argv[1]))); '
            's.sendall((json.dumps({"auth": os.environ["OMNICLIP_PDF_WORKER_TOKEN"]}) + "\\n").encode()); '
            's.recv(4096); '
            's.sendall((json.dumps({"ok": True, "result": [{"page_no": 1, "text": "recovered"}]}) + "\\n").encode())'
        )

        def pick_worker(port: int):
            attempt_counter['count'] += 1
            script = mem_err_worker if attempt_counter['count'] == 1 else ok_worker
            return [sys.executable, '-c', script, str(port)]

        try:
            with patch('omniclip_rag.extensions.parsers.pdf.read_available_memory_mb', side_effect=[1024, 4096, 4096]), \
                patch('omniclip_rag.extensions.parsers.pdf._assign_pdf_worker_job', side_effect=fake_assign_job), \
                patch('omniclip_rag.extensions.parsers.pdf._pdf_worker_command', side_effect=pick_worker):
                pages = pdf_parser.extract_pdf_pages(sample, timeout=5.0, isolated=True)
            self.assertEqual(pages, [{'page_no': 1, 'text': 'recovered'}])
            self.assertEqual(attempt_counter['count'], 2)
            self.assertEqual(seen_limits, [384, 1792])
        finally:
            pdf_parser.shutdown_pdf_worker()

    def test_upsert_extension_vectors_chunks_large_batches_for_progress(self) -> None:
        fake_vec = _FakeProgressVectorIndex()
        docs = [{'chunk_id': f'c-{i}', 'text': f'doc {i}'} for i in range(1500)]
        events: list[dict[str, object]] = []
        ctx = extension_service.ExtensionBuildContext(
            pipeline='tika',
            build_id='tika-chunk-progress',
            task_kind=extension_service.ExtensionTaskKind.SCAN_ONCE,
            manifest_signature='m',
            parser_schema_version='v2',
            source_roots=(),
            enabled_formats=(),
            on_progress=events.append,
        )
        total = extension_service._upsert_extension_vectors_in_chunks(
            fake_vec,
            docs,
            build_context=ctx,
            stage='tika_scan_once',
            total_files=10,
            processed_files=10,
            skipped_files=0,
            failed_files=0,
            deleted_files=0,
            recent_issue='',
        )
        self.assertEqual(total, 1500)
        self.assertEqual(fake_vec.upsert_doc_counts, [1024, 476])
        percents = [float(item['overall_percent']) for item in events]
        self.assertEqual(percents[0], 92.0)
        self.assertAlmostEqual(percents[-1], 99.0, places=4)
        self.assertEqual(percents, sorted(percents))


if __name__ == '__main__':
    unittest.main()
