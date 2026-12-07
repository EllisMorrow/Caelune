from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from .models import ChunkRecord, ParsedFile


BULLET_RE = re.compile(r"^(?P<indent>[ \t]*)-\s+(?P<value>.*)$")
PROPERTY_RE = re.compile(r"^(?P<indent>[ \t]*)(?P<key>[^:\n]+?)::\s*(?P<value>.*)$")
HEADING_RE = re.compile(r"^(?P<marks>#{1,6})\s+(?P<title>.+?)\s*$")
BLOCK_REF_RE = re.compile(r"\(\(([0-9a-fA-F-]{36})\)\)")
EMBED_RE = re.compile(r"\{\{embed\s+\(\(([0-9a-fA-F-]{36})\)\)\}\}")
PAGE_REF_RE = re.compile(r"\[\[([^\]]+)\]\]")
_FENCE_OPEN_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})(.*)$")
SENTENCE_BOUNDARY_RE = re.compile(r"[。！？.!?;；]\s*")

LONG_MARKDOWN_SECTION_MAX_CHARS = 1200
LONG_MARKDOWN_CHUNK_TARGET_CHARS = 950


@dataclass(slots=True)
class _LogseqNode:
    indent: int
    line_start: int
    raw_title: str
    position: int
    parent: "_LogseqNode | None" = None
    block_id: str | None = None
    properties: dict[str, str] = field(default_factory=dict)
    extra_lines: list[str] = field(default_factory=list)
    line_end: int = 1


def parse_markdown_file(vault_root: Path, absolute_path: Path) -> ParsedFile:
    text = absolute_path.read_text(encoding="utf-8", errors="ignore")
    stat = absolute_path.stat()
    relative_path = absolute_path.resolve().relative_to(vault_root.resolve()).as_posix()
    file_hash = hashlib.sha1(text.encode("utf-8")).hexdigest()
    kind = _detect_kind(absolute_path, text)
    if kind == "logseq":
        parsed = _parse_logseq(vault_root, absolute_path, relative_path, text)
    else:
        parsed = _parse_standard_markdown(vault_root, absolute_path, relative_path, text)
    parsed.content_hash = file_hash
    parsed.mtime = stat.st_mtime
    parsed.size = stat.st_size
    return parsed


def _detect_kind(path: Path, text: str) -> str:
    lowered = path.as_posix().lower()
    expanded_lines = [line.expandtabs(4) for line in text.splitlines() if line.strip()]
    has_bullets = any(BULLET_RE.match(line) for line in expanded_lines)
    has_headings = any(HEADING_RE.match(line) for line in expanded_lines)
    has_logseq_markers = any(marker in text for marker in ("id::", "{{embed", "((", "alias::", "file::"))
    property_count = sum(1 for line in expanded_lines if PROPERTY_RE.match(line))
    bullet_count = sum(1 for line in expanded_lines if BULLET_RE.match(line))
    heading_count = sum(1 for line in expanded_lines if HEADING_RE.match(line))
    plain_count = len(expanded_lines) - bullet_count - heading_count - property_count
    outline_like = has_bullets and (
        has_logseq_markers
        or property_count > 0
        or (not has_headings and bullet_count >= max(plain_count, 1))
    )

    if "/pages/" in lowered or "/journals/" in lowered:
        if outline_like:
            return "logseq"
    return "logseq" if outline_like else "markdown"


def _parse_logseq(vault_root: Path, absolute_path: Path, relative_path: str, text: str) -> ParsedFile:
    title = absolute_path.stem
    page_properties: dict[str, str] = {}
    nodes: list[_LogseqNode] = []
    stack: list[_LogseqNode] = []
    saw_first_block = False

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        expanded = raw_line.expandtabs(4)
        stripped = expanded.strip()
        if not stripped:
            continue

        bullet_match = BULLET_RE.match(expanded)
        property_match = PROPERTY_RE.match(expanded)

        if not saw_first_block and property_match and len(property_match.group("indent")) == 0:
            key = property_match.group("key").strip()
            value = property_match.group("value").strip()
            page_properties[key] = value
            continue

        if bullet_match:
            saw_first_block = True
            indent = len(bullet_match.group("indent"))
            while stack and stack[-1].indent >= indent:
                stack.pop()
            parent = stack[-1] if stack else None
            node = _LogseqNode(
                indent=indent,
                line_start=line_number,
                line_end=line_number,
                raw_title=bullet_match.group("value").strip(),
                position=len(nodes),
                parent=parent,
            )
            nodes.append(node)
            stack.append(node)
            continue

        if stack and property_match:
            indent = len(property_match.group("indent"))
            current = stack[-1]
            if indent > current.indent:
                key = property_match.group("key").strip()
                value = property_match.group("value").strip()
                if key.lower() == "id":
                    current.block_id = value
                else:
                    current.properties[key] = value
                current.line_end = line_number
                continue

        if stack:
            indent = len(expanded) - len(expanded.lstrip(" "))
            current = stack[-1]
            if indent > current.indent:
                current.extra_lines.append(stripped)
                current.line_end = line_number
                continue

    for node in reversed(nodes):
        if node.parent is not None:
            node.parent.line_end = max(node.parent.line_end, node.line_end)

    chunks = [_logseq_node_to_chunk(relative_path, title, node) for node in nodes]
    if not chunks:
        chunks.append(
            ChunkRecord(
                chunk_id=_chunk_id(relative_path, "page_stub", 0, title, None),
                source_path=relative_path,
                kind="page_stub",
                block_id=None,
                parent_chunk_id=None,
                title=title,
                anchor=title,
                raw_text="",
                position=0,
                depth=0,
            )
        )
    return ParsedFile(
        vault_root=vault_root,
        absolute_path=absolute_path,
        relative_path=relative_path,
        title=title,
        kind="logseq",
        page_properties=page_properties,
        chunks=chunks,
    )


def _logseq_node_to_chunk(relative_path: str, page_title: str, node: _LogseqNode) -> ChunkRecord:
    breadcrumb_parts: list[str] = []
    cursor = node
    lineage: list[_LogseqNode] = []
    while cursor is not None:
        lineage.append(cursor)
        cursor = cursor.parent
    for item in reversed(lineage):
        cleaned = _clean_inline_markup(item.raw_title)
        if cleaned:
            breadcrumb_parts.append(cleaned)
    anchor = " > ".join(breadcrumb_parts) if breadcrumb_parts else page_title
    body_parts = [node.raw_title.strip(), *node.extra_lines]
    raw_text = "\n".join(part for part in body_parts if part).strip()
    refs: list[tuple[str, str]] = []
    for target in EMBED_RE.findall(raw_text):
        refs.append(("embed", target))
    for target in BLOCK_REF_RE.findall(raw_text):
        refs.append(("block_ref", target))
    depth = max(len(lineage) - 1, 0)
    parent_chunk_id = None
    if node.parent is not None:
        parent_chunk_id = _chunk_id(relative_path, "logseq_block", node.parent.position, node.parent.raw_title, node.parent.block_id)
    return ChunkRecord(
        chunk_id=_chunk_id(relative_path, "logseq_block", node.position, node.raw_title, node.block_id),
        source_path=relative_path,
        kind="logseq_block",
        block_id=node.block_id,
        parent_chunk_id=parent_chunk_id,
        title=page_title,
        anchor=anchor,
        raw_text=raw_text,
        properties=node.properties,
        refs=refs,
        position=node.position,
        depth=depth,
        line_start=node.line_start,
        line_end=node.line_end,
    )


def _parse_standard_markdown(vault_root: Path, absolute_path: Path, relative_path: str, text: str) -> ParsedFile:
    title = absolute_path.stem
    if not text.strip():
        return ParsedFile(
            vault_root=vault_root,
            absolute_path=absolute_path,
            relative_path=relative_path,
            title=title,
            kind="markdown",
            chunks=[
                ChunkRecord(
                    chunk_id=_chunk_id(relative_path, "page_stub", 0, title, None),
                    source_path=relative_path,
                    kind="page_stub",
                    block_id=None,
                    parent_chunk_id=None,
                    title=title,
                    anchor=title,
                    raw_text="",
                    position=0,
                    depth=0,
                )
            ],
        )

    lines = text.splitlines()
    sections: list[ChunkRecord] = []
    heading_stack: list[tuple[int, str]] = []
    body_lines: list[tuple[int, str]] = []
    section_line_start = 1
    section_heading = title
    section_index = 0
    fence_state: tuple[str, int] | None = None

    def flush(line_end: int) -> None:
        nonlocal body_lines, section_line_start, section_heading, section_index
        trimmed_lines = _trim_numbered_lines(body_lines)
        body = "\n".join(line for _, line in trimmed_lines)
        base_anchor = " > ".join([item for _, item in heading_stack]) if heading_stack else title
        if not body and not heading_stack and not sections:
            base_anchor = title
        if body or base_anchor:
            logical_index = section_index
            section_index += 1
            depth = max(len(heading_stack) - 1, 0)
            if len(body) <= LONG_MARKDOWN_SECTION_MAX_CHARS or not trimmed_lines:
                position = len(sections)
                sections.append(
                    ChunkRecord(
                        chunk_id=_chunk_id(relative_path, "md_section", logical_index, section_heading, None),
                        source_path=relative_path,
                        kind="md_section",
                        block_id=None,
                        parent_chunk_id=None,
                        title=title,
                        anchor=base_anchor,
                        raw_text=body,
                        refs=_extract_chunk_refs(body),
                        position=position,
                        depth=depth,
                        line_start=section_line_start,
                        line_end=max(section_line_start, line_end),
                    )
                )
            else:
                parts = _split_long_markdown_section(
                    trimmed_lines,
                    max_chars=LONG_MARKDOWN_SECTION_MAX_CHARS,
                    target_chars=LONG_MARKDOWN_CHUNK_TARGET_CHARS,
                )
                total_parts = len(parts)
                for idx, (part_text, part_start, part_end) in enumerate(parts, start=1):
                    position = len(sections)
                    anchor = base_anchor if total_parts == 1 else f"{base_anchor} ({idx}/{total_parts})"
                    seed = section_heading if total_parts == 1 else f"{section_heading}#part-{idx}"
                    effective_start = section_line_start if idx == 1 else part_start
                    sections.append(
                        ChunkRecord(
                            chunk_id=_chunk_id(relative_path, "md_section", logical_index, seed, None),
                            source_path=relative_path,
                            kind="md_section",
                            block_id=None,
                            parent_chunk_id=None,
                            title=title,
                            anchor=anchor,
                            raw_text=part_text,
                            refs=_extract_chunk_refs(part_text),
                            position=position,
                            depth=depth,
                            line_start=effective_start,
                            line_end=max(effective_start, part_end),
                        )
                    )
        body_lines = []

    for line_number, raw_line in enumerate(lines, start=1):
        fence_state, fence_toggled = _update_fence_state(raw_line, fence_state)
        if fence_toggled:
            body_lines.append((line_number, raw_line))
            continue
        heading_match = None if fence_state is not None else HEADING_RE.match(raw_line)
        if heading_match:
            flush(line_number - 1)
            level = len(heading_match.group("marks"))
            heading = heading_match.group("title").strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, heading))
            section_heading = heading
            section_line_start = line_number
            continue
        body_lines.append((line_number, raw_line))

    flush(max(1, len(lines)))
    if not sections:
        sections.append(
            ChunkRecord(
                chunk_id=_chunk_id(relative_path, "page_stub", 0, title, None),
                source_path=relative_path,
                kind="page_stub",
                block_id=None,
                parent_chunk_id=None,
                title=title,
                anchor=title,
                raw_text="",
                position=0,
                depth=0,
            )
        )
    return ParsedFile(
        vault_root=vault_root,
        absolute_path=absolute_path,
        relative_path=relative_path,
        title=title,
        kind="markdown",
        chunks=sections,
    )


def _extract_chunk_refs(text: str) -> list[tuple[str, str]]:
    refs: list[tuple[str, str]] = []
    for target in EMBED_RE.findall(text):
        refs.append(("embed", target))
    for target in BLOCK_REF_RE.findall(text):
        refs.append(("block_ref", target))
    return refs


def _trim_numbered_lines(numbered_lines: list[tuple[int, str]]) -> list[tuple[int, str]]:
    start = 0
    end = len(numbered_lines)
    while start < end and not numbered_lines[start][1].strip():
        start += 1
    while end > start and not numbered_lines[end - 1][1].strip():
        end -= 1
    return numbered_lines[start:end]


def _update_fence_state(
    raw_line: str,
    fence_state: tuple[str, int] | None,
) -> tuple[tuple[str, int] | None, bool]:
    """Track CommonMark code fences by marker character and minimum length."""
    if fence_state is None:
        match = _FENCE_OPEN_RE.match(raw_line)
        if not match:
            return None, False
        marker, info = match.group(1), match.group(2)
        if marker[0] == "`" and "`" in info:
            return None, False
        return (marker[0], len(marker)), True

    fence_char, fence_len = fence_state
    stripped = raw_line
    leading_spaces = len(stripped) - len(stripped.lstrip(" "))
    if leading_spaces <= 3:
        candidate = stripped.lstrip(" ").rstrip(" \t")
        if len(candidate) >= fence_len and set(candidate) == {fence_char}:
            return None, True
    return fence_state, False


def _group_markdown_blocks(numbered_lines: list[tuple[int, str]]) -> list[list[tuple[int, str]]]:
    blocks: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    fence_state: tuple[str, int] | None = None
    for line_no, raw_line in numbered_lines:
        fence_state, fence_toggled = _update_fence_state(raw_line, fence_state)
        if fence_toggled:
            current.append((line_no, raw_line))
            continue
        if fence_state is None and not raw_line.strip():
            if current:
                blocks.append(current)
                current = []
            continue
        current.append((line_no, raw_line))
    if current:
        blocks.append(current)
    return blocks


def _split_oversized_block(
    block: list[tuple[int, str]],
    *,
    max_chars: int,
    target_chars: int,
) -> list[tuple[str, int, int]]:
    block_text = "\n".join(line for _, line in block)
    if len(block_text) <= max_chars:
        return [(block_text, block[0][0], block[-1][0])]

    if len(block) > 1:
        pieces: list[tuple[str, int, int]] = []
        current_lines: list[tuple[int, str]] = []
        current_len = 0
        for line_no, raw_line in block:
            added_len = len(raw_line) + (1 if current_lines else 0)
            if current_lines and current_len + added_len > target_chars:
                pieces.append(("\n".join(line for _, line in current_lines), current_lines[0][0], current_lines[-1][0]))
                current_lines = []
                current_len = 0
            if len(raw_line) > max_chars:
                if current_lines:
                    pieces.append(("\n".join(line for _, line in current_lines), current_lines[0][0], current_lines[-1][0]))
                    current_lines = []
                    current_len = 0
                pieces.extend(_split_single_long_line(line_no, raw_line, target_chars=target_chars))
                continue
            current_lines.append((line_no, raw_line))
            current_len += len(raw_line) + (1 if len(current_lines) > 1 else 0)
        if current_lines:
            pieces.append(("\n".join(line for _, line in current_lines), current_lines[0][0], current_lines[-1][0]))
        return pieces

    line_no, raw_line = block[0]
    return _split_single_long_line(line_no, raw_line, target_chars=target_chars)


def _split_single_long_line(line_no: int, raw_line: str, *, target_chars: int) -> list[tuple[str, int, int]]:
    safe_target = max(target_chars, 1)
    spans: list[tuple[int, int]] = []
    cursor = 0
    for match in SENTENCE_BOUNDARY_RE.finditer(raw_line):
        end = match.end()
        if end > cursor:
            spans.append((cursor, end))
            cursor = end
    if cursor < len(raw_line):
        spans.append((cursor, len(raw_line)))
    if not spans:
        spans = [(0, len(raw_line))]

    pieces: list[tuple[str, int, int]] = []
    cur_start: int | None = None
    cur_end = 0

    def emit_span(start: int, end: int) -> None:
        chunk = raw_line[start:end].strip()
        if chunk:
            pieces.append((chunk, line_no, line_no))

    for seg_start, seg_end in spans:
        if seg_end - seg_start > safe_target:
            if cur_start is not None:
                emit_span(cur_start, cur_end)
                cur_start = None
            for offset in range(seg_start, seg_end, safe_target):
                emit_span(offset, min(offset + safe_target, seg_end))
            continue
        if cur_start is not None and seg_end - cur_start > safe_target:
            emit_span(cur_start, cur_end)
            cur_start = seg_start
            cur_end = seg_end
        else:
            if cur_start is None:
                cur_start = seg_start
            cur_end = seg_end

    if cur_start is not None:
        emit_span(cur_start, cur_end)
    return pieces


def _split_long_markdown_section(
    numbered_lines: list[tuple[int, str]],
    *,
    max_chars: int,
    target_chars: int,
) -> list[tuple[str, int, int]]:
    atomic_pieces: list[tuple[str, int, int]] = []
    for block in _group_markdown_blocks(numbered_lines):
        atomic_pieces.extend(_split_oversized_block(block, max_chars=max_chars, target_chars=target_chars))
    if not atomic_pieces:
        return []

    packed: list[tuple[str, int, int]] = []
    current_texts: list[str] = []
    current_start = atomic_pieces[0][1]
    current_end = atomic_pieces[0][2]
    current_len = 0
    for text_piece, line_start, line_end in atomic_pieces:
        projected = current_len + len(text_piece) + (2 if current_texts else 0)
        if current_texts and projected > target_chars:
            packed.append(("\n\n".join(current_texts), current_start, current_end))
            current_texts = [text_piece]
            current_start = line_start
            current_end = line_end
            current_len = len(text_piece)
        else:
            if not current_texts:
                current_start = line_start
            current_texts.append(text_piece)
            current_end = line_end
            current_len = projected
    if current_texts:
        packed.append(("\n\n".join(current_texts), current_start, current_end))
    return packed


def _chunk_id(source_path: str, kind: str, position: int, seed: str, block_id: str | None) -> str:
    if block_id:
        return f"logseq:{block_id}"
    digest = hashlib.sha1(f"{source_path}|{kind}|{position}|{seed}".encode("utf-8")).hexdigest()[:16]
    return f"{kind}:{digest}"


def _clean_inline_markup(text: str) -> str:
    cleaned = PAGE_REF_RE.sub(r"\1", text)
    cleaned = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()
