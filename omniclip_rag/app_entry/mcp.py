from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from ..data_root_bootstrap import (
    DATA_ROOT_OVERRIDE_ENV,
    LEGACY_DATA_ROOT_OVERRIDE_ENV,
    resolve_active_data_root,
)
from ..errors import ActiveDataRootUnavailableError
from ..headless.bootstrap import create_headless_context
from ..mcp.core import DESKTOP_RELEASES_URL, DESKTOP_SETUP_STEPS, MCP_SELFTEST_QUERY, OmniClipMcpApplication


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog='Caelune-MCP',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description='Run Caelune as a read-only MCP server (stdio) or read-only CLI (`Caelune-MCP cli ...`).',
        epilog=(
            'Read-only notice:\n'
            '  Caelune-MCP never builds indexes, installs Runtime models, or modifies config.\n'
            f'  First-time setup: download Caelune desktop app (Caelune.exe) from {DESKTOP_RELEASES_URL}\n'
            '  to choose your notes folder and complete the first index build.\n'
            '  Already built an index before? Pass --data-root <dir> (or set OMNICLIP_DATA_ROOT)\n'
            '  to reconnect without rebuilding.\n\n'
            'Read-only CLI mode:\n'
            '  Caelune-MCP cli status [--json] [--data-root <dir>]\n'
            '  Caelune-MCP cli query "<keywords>" [--vaults all] [--json] [--data-root <dir>]\n'
            '  Caelune-MCP cli read <ref> [--before 1] [--after 1] [--json] [--data-root <dir>]\n'
            '  Run `Caelune-MCP cli --help` for full CLI usage.'
        ),
    )
    parser.add_argument('--data-root', default='', help='Use an existing Caelune global data directory.')
    parser.add_argument('--vault', default='', help='Active vault path override for this session.')
    parser.add_argument('--mcp-selfcheck', action='store_true', help='Run headless MCP selfcheck and exit.')
    parser.add_argument('--query', default=MCP_SELFTEST_QUERY, help='Query text used with --mcp-selfcheck.')
    parser.add_argument('--output', default='', help='Write --mcp-selfcheck JSON output to file.')
    return parser.parse_args(argv)


def _configure_stdio_utf8() -> None:
    for stream_name in ('stdout', 'stderr'):
        stream = getattr(sys, stream_name, None)
        if stream is None or not hasattr(stream, 'reconfigure'):
            continue
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except (ValueError, OSError):
            continue


def _cli_query_mode(raw_mode: str | None) -> str:
    lowered = str(raw_mode or 'hybrid').strip().lower().replace('_', '-')
    if lowered in {'lexical', 'lexical-only'}:
        return 'lexical-only'
    return 'hybrid'


def build_readonly_cli_parser(*, prog: str = 'Caelune-MCP cli') -> argparse.ArgumentParser:
    shared_epilog = (
        'First-time setup & existing index guide:\n'
        '  1. Check status & current data root: Caelune-MCP cli status\n'
        f'  2. First time using Caelune? Download Caelune.exe from {DESKTOP_RELEASES_URL},\n'
        '     choose a notes folder, and finish your first index build.\n'
        '  3. Already built an index before? Pass --data-root <existing_dir> (or set OMNICLIP_DATA_ROOT).\n'
        '  4. Search & expand passages:\n'
        '     Caelune-MCP cli query "<keywords>" --json\n'
        '     Caelune-MCP cli read <ref_from_query> --before 1 --after 1 --json'
    )
    parser = argparse.ArgumentParser(
        prog=prog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description='Read-only Caelune CLI interface (does not build indexes or modify config).',
        epilog=shared_epilog,
    )
    subparsers = parser.add_subparsers(dest='command', required=True)

    status_parser = subparsers.add_parser(
        'status',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        help='Show vault readiness, current data_root, and setup guidance.',
        epilog=shared_epilog,
    )
    status_parser.add_argument('--data-root', '--data-dir', dest='data_root', default='', help='Path to an existing Caelune global data directory.')
    status_parser.add_argument('--vault', default='', help='Active vault path override.')
    status_parser.add_argument('--json', action='store_true', help='Emit machine-readable JSON.')

    query_parser = subparsers.add_parser(
        'query',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        help='Run a read-only knowledge search (returns scoped `ref` handles for `read`).',
        epilog=shared_epilog,
    )
    query_parser.add_argument('query_text', help='Search query text.')
    query_parser.add_argument('--limit', type=int, default=None, help='Maximum hits to return (1-8).')
    query_parser.add_argument('--vault', default='', help='Active vault override.')
    query_parser.add_argument('--vaults', nargs='+', default=None, help='Explicit vault IDs/names or `all`.')
    query_parser.add_argument('--mode', default='hybrid', help='Retrieval mode: hybrid or lexical.')
    query_parser.add_argument('--threshold', type=float, default=None, help='Minimum score threshold (0-100).')
    query_parser.add_argument('--family', action='append', dest='families', default=None, help='Allowed source family (markdown/pdf/tika).')
    query_parser.add_argument('--max-snippet-chars', type=int, default=None, help='Max characters per hit snippet.')
    query_parser.add_argument('--data-root', '--data-dir', dest='data_root', default='', help='Path to an existing Caelune global data directory.')
    query_parser.add_argument('--json', action='store_true', help='Emit machine-readable JSON.')

    query_parser.add_argument('--document-id', help='Document ID returned by find.')
    query_parser.add_argument('--directory', help='Directory relative to the vault or extension source root.')

    find_parser = subparsers.add_parser('find', help='Find indexed documents by title, filename, or relative path.')
    find_parser.add_argument('query_text')
    find_parser.add_argument('--vault', default='', help='Active vault path override.')
    find_parser.add_argument('--vaults', nargs='+', default=None)
    find_parser.add_argument('--family', action='append', dest='families', default=None)
    find_parser.add_argument('--limit', type=int, default=10)
    find_parser.add_argument('--data-root', '--data-dir', dest='data_root', default='')
    find_parser.add_argument('--json', action='store_true')

    read_parser = subparsers.add_parser(
        'read',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        help='Expand a scoped passage ref returned by `query` (or `omniclip.search`).',
        epilog=(
            'Note:\n'
            '  `read` requires an opaque `ref` returned by `query` (or `omniclip.search`),\n'
            '  e.g. `v1:<vault_id>:<source_family>:<chunk_id>`. Raw file paths are rejected.\n\n'
            + shared_epilog
        ),
    )
    read_parser.add_argument('ref', nargs='+', help='Scoped passage ref returned by query/search (v1:<vault_id>:<source_family>:<chunk_id>).')
    read_parser.add_argument('--before', type=int, default=None, help='Adjacent chunks before match (0-5).')
    read_parser.add_argument('--after', type=int, default=None, help='Adjacent chunks after match (0-5).')
    read_parser.add_argument('--max-chars', type=int, default=None, help='Max characters to return (200-12000).')
    read_parser.add_argument('--vault', default='', help='Active vault path override.')
    read_parser.add_argument('--data-root', '--data-dir', dest='data_root', default='', help='Path to an existing Caelune global data directory.')
    read_parser.add_argument('--json', action='store_true', help='Emit machine-readable JSON.')
    return parser


def execute_readonly_cli(app: OmniClipMcpApplication, args: argparse.Namespace) -> int:
    as_json = bool(getattr(args, 'json', False))
    if args.command == 'status':
        payload = app.status_payload()
        text = json.dumps(payload, ensure_ascii=False, indent=2, default=str) if as_json else app._format_status_text(payload)
        print(text)
        return 0
    if args.command == 'find':
        payload, failed = app.find_documents_payload(args.query_text, args.vaults, args.families, args.limit)
        print(json.dumps(payload, ensure_ascii=False, indent=2) if as_json else app.format_document_results(payload))
        return int(failed)
    if args.command == 'query':
        payload, is_error = app.search_payload(
            query=args.query_text,
            allowed_families=getattr(args, 'families', None),
            top_k=getattr(args, 'limit', None),
            max_snippet_chars=getattr(args, 'max_snippet_chars', None),
            vaults=getattr(args, 'vaults', None),
            query_mode=_cli_query_mode(getattr(args, 'mode', 'hybrid')),
            score_threshold=getattr(args, 'threshold', None),
            document_id=getattr(args, 'document_id', None),
            directory=getattr(args, 'directory', None),
        )
        if as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
        else:
            formatter = app._format_search_error_text if is_error else app._format_search_text
            print(formatter(payload))
        return 1 if is_error else 0
    if args.command == 'read':
        payload, is_error = app.read_payload(
            ref=args.ref[0] if len(args.ref) == 1 else None,
            refs=args.ref if len(args.ref) > 1 else None,
            before_chunks=getattr(args, 'before', None),
            after_chunks=getattr(args, 'after', None),
            max_chars=getattr(args, 'max_chars', None),
        )
        if as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
        else:
            formatter = app._format_read_error_text if is_error else app._format_read_text
            print(formatter(payload))
        return 1 if is_error else 0
    return 2


def _resolve_startup_error_data_root(exc: BaseException, *, data_root: str) -> tuple[str, bool]:
    """Return the failing data root path and whether it could be determined."""
    if isinstance(exc, ActiveDataRootUnavailableError):
        exc_path = str(exc.path or '').strip()
        if exc_path:
            return exc_path, True
    try:
        resolved = resolve_active_data_root(data_root)
    except Exception:
        resolved = None
    if resolved is not None:
        if resolved.bootstrap_state == 'invalid':
            bootstrap_file = str(resolved.bootstrap_file or '').strip()
            if bootstrap_file:
                return bootstrap_file, True
        resolved_path = str(resolved.path or '').strip()
        if resolved_path:
            return resolved_path, True
    fallback = str(
        data_root
        or os.environ.get(DATA_ROOT_OVERRIDE_ENV)
        or os.environ.get(LEGACY_DATA_ROOT_OVERRIDE_ENV)
        or ''
    ).strip()
    if fallback:
        return fallback, True
    return '(unable to determine active data root)', False


def _startup_error_payload(exc: BaseException, *, data_root: str) -> dict[str, object]:
    requested_root, determined = _resolve_startup_error_data_root(exc, data_root=data_root)
    message = str(exc).strip() or exc.__class__.__name__
    if determined:
        guidance = (
            f'Unable to open Caelune data directory "{requested_root}": {message}. '
            'Check that the path exists, is writable/accessible, and points to a valid Caelune environment directory.'
        )
    else:
        guidance = (
            f'Unable to determine or open the active Caelune data directory: {message}. '
            f'Pass --data-root <existing_data_dir> (or set {DATA_ROOT_OVERRIDE_ENV} / {LEGACY_DATA_ROOT_OVERRIDE_ENV}) '
            'to specify a valid Caelune environment directory.'
        )
    return {
        'error_code': 'data_root_unavailable',
        'message': message,
        'data_root': requested_root,
        'guidance': guidance,
        'next_steps': [
            f'If you already built an index elsewhere, pass --data-root <existing_data_dir> (or set {DATA_ROOT_OVERRIDE_ENV} / {LEGACY_DATA_ROOT_OVERRIDE_ENV}) pointing to that existing Caelune data directory.',
            *DESKTOP_SETUP_STEPS,
        ],
    }


def _format_startup_error_text(payload: dict[str, object]) -> str:
    lines = [
        'Caelune startup failed.',
        f"Error: {payload.get('error_code')}",
        f"Message: {payload.get('message')}",
        f"Data root: {payload.get('data_root')}",
        f"Guidance: {payload.get('guidance')}",
        'Next steps:',
    ]
    for idx, step in enumerate(list(payload.get('next_steps') or []), start=1):
        lines.append(f'  {idx}. {step}')
    return '\n'.join(lines)


def run_readonly_cli(argv: list[str], *, prog: str = 'Caelune-MCP cli') -> int:
    _configure_stdio_utf8()
    parser = build_readonly_cli_parser(prog=prog)
    args = parser.parse_args(argv)
    data_root_arg = str(getattr(args, 'data_root', '') or '')
    try:
        context = create_headless_context(
            data_root=data_root_arg,
            vault_path=str(getattr(args, 'vault', '') or ''),
            apply_runtime_updates=False,
        )
    except (PermissionError, OSError, ValueError, RuntimeError) as exc:
        payload = _startup_error_payload(exc, data_root=data_root_arg)
        if bool(getattr(args, 'json', False)):
            print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
        else:
            print(_format_startup_error_text(payload), file=sys.stderr)
        return 1
    try:
        app = OmniClipMcpApplication(context)
        return execute_readonly_cli(app, args)
    finally:
        context.close()


def _write_payload(output_path: str, payload: dict[str, object]) -> None:
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    target = str(output_path or '').strip()
    if target:
        path = Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(serialized, encoding='utf-8')
        return
    print(serialized)


def run_mcp_selfcheck(*, data_root: str, vault_path: str, query: str, output_path: str) -> int:
    try:
        context = create_headless_context(data_root=data_root, vault_path=vault_path)
    except (PermissionError, OSError, ValueError, RuntimeError) as exc:
        payload = {'ok': False, **_startup_error_payload(exc, data_root=data_root)}
        _write_payload(output_path, payload)
        return 1
    try:
        app = OmniClipMcpApplication(context)
        payload = app.selfcheck_payload(query=str(query or '').strip() or MCP_SELFTEST_QUERY)
        _write_payload(output_path, payload)
        return 0 if payload.get('ok') else 1
    finally:
        context.close()


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == 'cli':
        return run_readonly_cli(raw_argv[1:])
    args = parse_args(raw_argv)
    if bool(args.mcp_selfcheck):
        return run_mcp_selfcheck(
            data_root=args.data_root,
            vault_path=args.vault,
            query=args.query,
            output_path=args.output,
        )
    _configure_stdio_utf8()
    try:
        context = create_headless_context(data_root=args.data_root, vault_path=args.vault)
    except (PermissionError, OSError, ValueError, RuntimeError) as exc:
        payload = _startup_error_payload(exc, data_root=args.data_root)
        # Keep stdout strictly clean for MCP stdio protocol framing; emit diagnostics to stderr only.
        print(_format_startup_error_text(payload), file=sys.stderr)
        return 1
    try:
        app = OmniClipMcpApplication(context)
        app.run_stdio()
        return 0
    finally:
        context.close()
