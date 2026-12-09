from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from typing import Any
from html.parser import HTMLParser

_BLOCK_TAGS = {'div', 'p', 'li', 'pre', 'blockquote', 'section', 'article'}
_HEADING_TAGS = {'h1', 'h2', 'h3', 'h4', 'h5', 'h6'}
_SKIP_TAGS = {'script', 'style', 'noscript', 'nav', 'header', 'footer', 'aside', 'svg', 'button', 'form'}
_WHITESPACE_RE = re.compile(r'\s+')
_PARAGRAPH_SPLIT_RE = re.compile(r'(?:\r?\n\s*){2,}')


WEB_FORMATS = frozenset({'html', 'htm', 'mhtml', 'mht'})
WEB_INDEX_VERSION = 'tika-web-v1'
WEB_CHUNK_CHARS = 1400
_DATA_IMAGE = re.compile(r'data:image/[^;,\s]+;base64,[A-Za-z0-9+/=]+', re.I)
_CSS_RULES = re.compile(
    r'(?<![\w])(?:[.#][\w-][^{}\n]{0,350}|@(?:font-face|page)\b)\s*'
    r'\{\s*(?:[-\w]+\s*:\s*[^{}]*?;?\s*)\}', re.I
)
_SENTENCE_END = re.compile(r'[。！？；]|[.!?;]\s+')


class _WebHTMLParser(HTMLParser):
    _boundaries = _BLOCK_TAGS | _HEADING_TAGS | {'title', 'br', 'td', 'tr', 'main'}
    _ignored = (_SKIP_TAGS - {'header'}) | {'template', 'iframe'}
    _void = {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'param', 'source', 'track', 'wbr'}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[dict[str, Any]] = []
        self._skip: list[str] = []
        self._parts: list[str] = []
        self._anchor = ''
        self._tag = 'text'

    def flush(self) -> None:
        raw = ''.join(self._parts)
        self._parts.clear()
        text = raw.strip() if self._tag == 'pre' else _normalize_text(raw)
        if not text:
            return
        if self._tag in _HEADING_TAGS or self._tag == 'title':
            self._anchor = text
        self.rows.append({'text': text, 'anchor': self._anchor, 'tag': self._tag})

    def handle_starttag(self, tag, attrs):
        if self._skip:
            if tag not in self._void:
                self._skip.append(tag)
            return
        if tag in self._ignored:
            if tag not in self._void:
                self._skip.append(tag)
            return
        if tag in self._boundaries and self._tag != 'pre':
            self.flush()
            self._tag = tag

    def handle_endtag(self, tag):
        if self._skip:
            if tag in self._skip:
                while self._skip.pop() != tag:
                    pass
            return
        if tag in self._boundaries and (self._tag != 'pre' or tag == 'pre'):
            self.flush()
            self._tag = 'text'

    def handle_data(self, data):
        if not self._skip:
            self._parts.append(data)


def normalize_web_content(content: str, *, content_type: str, metadata=None) -> list[dict[str, Any]]:
    if content_type == 'text/html':
        parser = _WebHTMLParser()
        parser.feed(content)
        parser.close()
        parser.flush()
        rows = parser.rows
    else:
        rows = normalize_tika_content(content, content_type=content_type, metadata=metadata, web=True)
    result = []
    for row in rows:
        text = str(row['text'])
        if row['tag'] not in {'pre', 'code'}:
            text = _DATA_IMAGE.sub('', text)
            # Java's compatibility response can expose detached CSS as text.
            if content_type != 'text/html':
                text = _CSS_RULES.sub('', text)
        while len(text) > WEB_CHUNK_CHARS:
            window = text[:WEB_CHUNK_CHARS]
            boundary = max((m.end() for m in _SENTENCE_END.finditer(window)), default=0)
            if boundary < WEB_CHUNK_CHARS // 2:
                boundary = max(window.rfind(' '), window.rfind('\n')) + 1
            if boundary < WEB_CHUNK_CHARS // 2:
                boundary = WEB_CHUNK_CHARS
            result.append({**row, 'text': text[:boundary].strip()})
            text = text[boundary:]
        if text.strip():
            result.append({**row, 'text': text.strip()})
    return result


def normalize_tika_content(
    content: str,
    *,
    content_type: str = '',
    metadata: object | None = None,
    web: bool = False,
) -> list[dict[str, Any]]:
    """Normalize compatibility-first Tika output into chunk-ready rows.

    Why: Tika 3.x may expose the same document as plain text, JSON metadata, or
    XHTML depending on parser support. The extension pipeline should accept any
    surface that still yields stable正文段落，而不是把成功条件绑死在单一
    返回格式上。
    """

    normalized_type = str(content_type or '').strip().lower()
    if 'json' in normalized_type:
        return _normalize_tika_rmeta(content, metadata=metadata)
    if 'xhtml' in normalized_type or normalized_type.endswith('/xml') or normalized_type.endswith('+xml'):
        return normalize_tika_xhtml(content, web=web)
    return _normalize_tika_plain_text(content)


def normalize_tika_xhtml(xml_content: str, *, web: bool = False) -> list[dict[str, Any]]:
    """Normalize Tika XHTML into chunk-ready paragraph rows.

    Why: Tika gives us one standardized XHTML surface across many formats, but
    the extension subsystem still needs a stable intermediate structure before
    chunking. This normalizer keeps only semantic block text, collapses noisy
    whitespace, and carries forward the latest heading so later stages can show
    explainable anchors without format-specific parsing code.
    """

    raw = str(xml_content or '').strip()
    if not raw:
        return []
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        if web:
            return []
        cleaned = _normalize_text(raw)
        return [{'text': cleaned, 'anchor': '', 'tag': 'text'}] if cleaned else []

    if web:
        for parent in root.iter():
            for child in list(parent):
                if _local_name(child.tag) in _SKIP_TAGS:
                    parent.remove(child)
    body = _find_body(root)
    if body is None:
        body = root
    results: list[dict[str, Any]] = []
    heading_stack: list[str] = []
    stack: list[ET.Element] = [body]
    while stack:
        element = stack.pop()
        tag = _local_name(element.tag)
        if tag in _SKIP_TAGS:
            # Skip entire navigation/header/footer/script/style subtrees, not just the outer tag.
            continue
        if tag in _HEADING_TAGS:
            heading_text = _normalize_text(' '.join(element.itertext()))
            if heading_text:
                heading_stack = [heading_text]
                if web:
                    results.append({'text': heading_text, 'anchor': heading_text, 'tag': tag})
            continue
        if tag in _BLOCK_TAGS and not _has_direct_block_children(element):
            text = ''.join(element.itertext()).strip() if web and tag == 'pre' else _normalize_text(' '.join(element.itertext()))
            if text:
                results.append(
                    {
                        'text': text,
                        'anchor': heading_stack[-1] if heading_stack else '',
                        'tag': tag,
                    }
                )
            continue
        children = list(element)
        if children:
            stack.extend(reversed(children))
    return results


def _normalize_tika_rmeta(content: str, *, metadata: object | None = None) -> list[dict[str, Any]]:
    records = metadata
    if records is None:
        try:
            records = json.loads(str(content or ''))
        except json.JSONDecodeError:
            records = None
    text_blocks = _extract_rmeta_blocks(records)
    if not text_blocks:
        return []
    return _normalize_tika_plain_text('\n\n'.join(text_blocks))


def _extract_rmeta_blocks(records: object) -> list[str]:
    items: list[str] = []
    iterable: list[object]
    if isinstance(records, dict):
        iterable = [records]
    elif isinstance(records, list):
        iterable = list(records)
    else:
        return items
    for record in iterable:
        if not isinstance(record, dict):
            continue
        for key in ('X-TIKA:content', 'content'):
            value = record.get(key)
            if isinstance(value, str):
                cleaned = value.strip()
                if cleaned:
                    items.append(cleaned)
                    break
    return items


def _normalize_tika_plain_text(text: str) -> list[dict[str, Any]]:
    raw = str(text or '').strip()
    if not raw:
        return []
    paragraphs = _PARAGRAPH_SPLIT_RE.split(raw)
    results: list[dict[str, Any]] = []
    for paragraph in paragraphs:
        cleaned = _normalize_text(paragraph.replace('\r', '\n'))
        if not cleaned:
            continue
        results.append({'text': cleaned, 'anchor': '', 'tag': 'text'})
    return results


def _find_body(root: ET.Element) -> ET.Element | None:
    for element in root.iter():
        if _local_name(element.tag) == 'body':
            return element
    return None


def _local_name(tag: object) -> str:
    text = str(tag or '')
    if '}' in text:
        return text.rsplit('}', 1)[-1].lower()
    return text.lower()


def _has_direct_block_children(element: ET.Element) -> bool:
    for child in list(element):
        child_tag = _local_name(child.tag)
        if child_tag in _BLOCK_TAGS or child_tag in _HEADING_TAGS:
            return True
    return False


def _normalize_text(text: str) -> str:
    clean = _WHITESPACE_RE.sub(' ', str(text or '')).strip()
    return clean
