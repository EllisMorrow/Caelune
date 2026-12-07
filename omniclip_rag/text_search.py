from __future__ import annotations

import re

_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_SEGMENT_RE = re.compile(r"[\u4e00-\u9fff]+|[^\u4e00-\u9fff]+")
_ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+(?:[-.%+/][A-Za-z0-9_]+)*")
_QUERY_PART_RE = re.compile(r"[\u4e00-\u9fff]+|[A-Za-z0-9_]+(?:[-.%+/][A-Za-z0-9_]+)*")
_WHITESPACE_RE = re.compile(r"\s+")

_CN_FILLER_SPLIT_RE = re.compile(
    r"(?:为什么|怎么样|是什么|有没有|能不能|是不是|要注意|会怎样|怎么办|怎么调|"
    r"如何|怎么|怎样|什么|哪些|哪个|多少|是否|可以|能否|应该|之前|之后|"
    r"以及|或者|并且|关于|对于|不会)"
)
_CN_EDGE_PARTICLE_RE = re.compile(r"^[的了吗呢啊吧和与及]+|[的了吗呢啊吧]+$")

_DISTINGUISHING_NUM_UNIT_RE = re.compile(
    r"\d+(?:\.\d+)?(?:%|gb|mb|kb|tb|gib|mib|ms|s|步|倍|次|个|条|字|行|页)?",
    re.IGNORECASE,
)
_DISTINGUISHING_TOGGLE_WORDS = (
    "开启",
    "关闭",
    "启用",
    "禁用",
    "打开",
    "取消",
    "允许",
    "禁止",
    "保留",
    "删除",
    "支持",
    "不支持",
    "无法",
    "不会",
    "不能",
    "不可",
    "不要",
    "建议开启",
    "建议关闭",
    "方案甲",
    "方案乙",
)
_DISTINGUISHING_ASCII_TOGGLES = frozenset({"true", "false", "on", "off", "enable", "enabled", "disable", "disabled"})
_MAX_FTS_OR_TERMS = 20


def contains_cjk(text: str) -> bool:
    return bool(_CJK_CHAR_RE.search(text or ""))


def cjk_bigrams(text: str) -> list[str]:
    runs = _CJK_RUN_RE.findall(text or "")
    grams: list[str] = []
    for run in runs:
        if len(run) <= 2:
            grams.append(run)
        else:
            for index in range(len(run) - 1):
                grams.append(run[index : index + 2])
    return grams


def prepare_fts_text(text: str) -> str:
    """Normalize text for SQLite FTS5 `unicode61` with CJK bigrams.

    ASCII tokens and identifiers stay intact so exact/code queries behave identically,
    while contiguous CJK runs of length >= 3 are expanded into space-separated bigrams
    and cleanly separated from adjacent ASCII/numeric tokens (e.g. `9000步` -> `9000 步`).
    """
    raw = str(text or "")
    if not raw.strip():
        return ""
    if not contains_cjk(raw):
        return _WHITESPACE_RE.sub(" ", raw).strip()

    parts: list[str] = []
    for match in _SEGMENT_RE.finditer(raw):
        segment = match.group(0)
        if _CJK_RUN_RE.fullmatch(segment):
            if len(segment) <= 2:
                parts.append(segment)
            else:
                parts.append(" ".join(segment[i : i + 2] for i in range(len(segment) - 1)))
        else:
            cleaned = _WHITESPACE_RE.sub(" ", segment).strip()
            if cleaned:
                parts.append(cleaned)
    return _WHITESPACE_RE.sub(" ", " ".join(parts)).strip()


def extract_query_units(query_text: str) -> list[str]:
    """Extract coarse semantic/lexical units from a query string.

    ASCII identifiers (e.g. `bge-m3`, `100%_test`, `cuda_oom_to_cpu`) stay whole,
    and Chinese natural-language questions are split around unambiguous interrogatives
    and conjunctions without breaking short concept terms like `思维模型`.
    """
    stripped = str(query_text or "").strip().lower()
    if not stripped:
        return []

    units: list[str] = []
    for raw_part in _QUERY_PART_RE.findall(stripped):
        if not raw_part:
            continue
        if _CJK_RUN_RE.fullmatch(raw_part):
            sub_chunks = _CN_FILLER_SPLIT_RE.split(raw_part)
            for chunk in sub_chunks:
                cleaned = _CN_EDGE_PARTICLE_RE.sub("", chunk).strip()
                if cleaned:
                    units.append(cleaned)
        else:
            cleaned = raw_part.strip("-.")
            if cleaned:
                units.append(cleaned)

    if not units:
        fallback = [part.lower() for part in _QUERY_PART_RE.findall(stripped) if part]
        return fallback or [stripped]
    return list(dict.fromkeys(units))


def _escape_fts_literal(term: str) -> str:
    return term.replace('"', "").strip()


def build_fts_queries(query_text: str) -> list[str]:
    """Build precision-first tiered FTS5 MATCH queries.

    Tier 1 requires all extracted query units (AND), encoding >=3-char CJK units as
    contiguous bigram phrases.
    Tier 2 (used only as fallback when Tier 1 returns fewer than `limit` rows) builds
    a bounded OR query over deduplicated content bigrams and ASCII tokens.
    """
    stripped = str(query_text or "").strip()
    if not stripped:
        return []

    if len(stripped) == 1:
        escaped = _escape_fts_literal(stripped)
        if not escaped:
            return []
        return [f'"{escaped}"*']

    units = extract_query_units(stripped)
    if not units:
        return []

    tier1_clauses: list[str] = []
    tier2_terms: list[str] = []

    for unit in units:
        escaped = _escape_fts_literal(unit)
        if not escaped:
            continue
        if _CJK_RUN_RE.fullmatch(escaped):
            if len(escaped) == 1:
                clause = f'"{escaped}"*'
                tier1_clauses.append(clause)
                tier2_terms.append(clause)
            elif len(escaped) == 2:
                clause = f'"{escaped}"'
                tier1_clauses.append(clause)
                tier2_terms.append(clause)
            else:
                grams = [escaped[i : i + 2] for i in range(len(escaped) - 1)]
                tier1_clauses.append('"' + " ".join(grams) + '"')
                for gram in grams:
                    tier2_terms.append(f'"{gram}"')
        else:
            clause = f'"{escaped}"'
            tier1_clauses.append(clause)
            tier2_terms.append(clause)

    queries: list[str] = []
    if tier1_clauses:
        queries.append(" AND ".join(dict.fromkeys(tier1_clauses)))

    # Keep short (<= 4 char) single CJK concepts precise: splitting e.g. '新内容' into
    # '"新内" OR "内容"' matches unrelated '旧内容' on half a word.
    single_short_cjk = (
        len(units) == 1
        and bool(_CJK_RUN_RE.fullmatch(units[0]))
        and len(units[0]) <= 4
    )
    unique_tier2 = list(dict.fromkeys(tier2_terms))[:_MAX_FTS_OR_TERMS]
    if not single_short_cjk and len(unique_tier2) >= 2:
        tier2_query = " OR ".join(unique_tier2)
        if tier2_query not in queries:
            queries.append(tier2_query)

    return queries


def extract_scoring_signals(query_text: str) -> dict[str, object]:
    """Return structured units, expanded CJK bigrams, and CJK content chars for scoring."""
    units = extract_query_units(query_text)
    ascii_units: list[str] = []
    short_cjk_units: list[str] = []
    long_cjk_units: list[str] = []
    expanded_bigrams: list[str] = []
    cjk_chars: list[str] = []

    for unit in units:
        if _CJK_RUN_RE.fullmatch(unit):
            cjk_chars.extend(list(unit))
            if len(unit) <= 2:
                short_cjk_units.append(unit)
            else:
                long_cjk_units.append(unit)
                for index in range(len(unit) - 1):
                    expanded_bigrams.append(unit[index : index + 2])
        else:
            ascii_units.append(unit)

    return {
        "units": units,
        "ascii_units": ascii_units,
        "short_cjk_units": short_cjk_units,
        "long_cjk_units": long_cjk_units,
        "expanded_bigrams": list(dict.fromkeys(expanded_bigrams)),
        "cjk_chars": list(dict.fromkeys(cjk_chars)),
    }


def extract_dedupe_tokens(text: str) -> set[str]:
    """Tokenize text for conservative near-duplicate detection in query_runtime."""
    lowered = str(text or "").lower()
    tokens: set[str] = set()
    for part in _QUERY_PART_RE.findall(lowered):
        if _CJK_RUN_RE.fullmatch(part):
            if len(part) <= 2:
                tokens.add(part)
            else:
                for index in range(len(part) - 1):
                    tokens.add(part[index : index + 2])
        else:
            cleaned = part.strip("-.")
            if cleaned:
                tokens.add(cleaned)
    return tokens


def extract_distinguishing_markers(text: str) -> set[str]:
    """Extract numeric/parameter/polarity markers that indicate distinct conclusions."""
    lowered = str(text or "").lower()
    markers: set[str] = set()
    for match in _DISTINGUISHING_NUM_UNIT_RE.findall(lowered):
        if match and any(ch.isdigit() for ch in match):
            markers.add(f"num:{match}")
    for word in _DISTINGUISHING_TOGGLE_WORDS:
        if word in lowered:
            markers.add(f"pol:{word}")
    for token in _ASCII_TOKEN_RE.findall(lowered):
        if token in _DISTINGUISHING_ASCII_TOGGLES:
            markers.add(f"pol:{token}")
    return markers


def has_conflicting_distinguishing_markers(left: str, right: str) -> bool:
    left_markers = extract_distinguishing_markers(left)
    right_markers = extract_distinguishing_markers(right)
    return bool(left_markers and right_markers and left_markers != right_markers)
