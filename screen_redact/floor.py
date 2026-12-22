"""High-precision deterministic safety floor + local user blocklist/allowlist."""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

from .types import OcrLine, TextSpan

_SECRET_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    r"sk-(?:proj-|live-|test-|ant-[A-Za-z0-9_-]{2,}-)?[A-Za-z0-9_-]{16,}"
    r"|(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}"
    r"|whsec_[A-Za-z0-9]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{24,}"
    r"|glpat-[A-Za-z0-9_-]{16,}|(?:AKIA|ASIA)[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,}"
    r"|xox[baprs]-[0-9A-Za-z-]{16,}|(?:hf|npm)_[A-Za-z0-9]{20,}|pypi-[A-Za-z0-9_-]{24,}"
    r"|SG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}"
    r"|eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,})"
)
_PEM_HEADER_RE = re.compile(r"-----BEGIN\s+[A-Z0-9 ]*PRIVATE KEY-----", re.IGNORECASE)
_PEM_END_RE = re.compile(r"-----END\s+[A-Z0-9 ]*PRIVATE KEY-----", re.IGNORECASE)
_URI_CRED_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]{1,15}://[^/\s:@]{1,64}:([^/\s@]{3,128})@")
_AUTH_HEADER_RE = re.compile(r"\b(?:Authorization\s*:\s*)?(?:Bearer|Basic)\s+([A-Za-z0-9._~+/=-]{8,})", re.IGNORECASE)
_EMAIL_RE = re.compile(r"(?<![A-Za-z0-9._%+-])([A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24})(?![A-Za-z0-9._%+-])")
_HOME_PATH_USER_RE = re.compile(r"(?:(?:/Users|/home)/|[A-Za-z]:\\Users\\)([A-Za-z0-9._-]{2,32})(?=[/\\]|$)")
_PASSWORD_INLINE_RE = re.compile(
    r"(?:^|[\s\"'({,\[])(?:[A-Za-z0-9_]*_)?(?:password|passwd|passphrase|secret_key|api_secret|client_secret|auth_token|access_token)\"?\s*[:=]\s*['\"]?([^\s'\",;}\]]{4,})",
    re.IGNORECASE,
)
_ENV_VAR_REF_RE = re.compile(r"^\$(?:\{[A-Za-z_][A-Za-z0-9_]*\}?|[A-Z_][A-Z0-9_]*)$")
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_SAFE_HOME_USERS = frozenset({"shared", "public", "default", "all users", "runner", "root", "ubuntu", "admin", "user"})
_CODE_PLACEHOLDERS = frozenset({"none", "null", "true", "false", "undefined", "str", "string"})
_CODE_PREFIXES = ("os.", "env.", "process.env", "config.", "settings.", "self.")


def luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit() or len(set(digits)) == 1:
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        d = ord(ch) - 48
        if idx & 1:
            d = d * 2 - (9 if d > 4 else 0)
        total += d
    return total % 10 == 0


def load_blocklist(path: str | Path | None, *, required: bool = False) -> tuple[str, ...]:
    """Load local user list terms (one per line, # comments ignored). Never echoes entries."""
    if not path:
        return ()
    p = Path(path)
    if not p.is_file():
        if required:
            raise FileNotFoundError(f"Configured list file not found: {p}")
        return ()
    return tuple(
        dict.fromkeys(
            term.casefold()
            for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines()
            if (term := raw.strip()) and not term.startswith("#") and len(term) >= 3
        )
    )


load_allowlist = load_blocklist


@lru_cache(maxsize=4096)
def _scan_line_floor_cached(
    text: str,
    blocklist: tuple[str, ...],
    redact_home_paths: bool,
) -> tuple[tuple[int, int, str], ...]:
    hits: list[tuple[int, int, str]] = []
    if _PEM_HEADER_RE.search(text):
        hits.append((0, len(text), "floor:pem_header"))
    hits.extend((m.start(), m.end(), "floor:secret_prefix") for m in _SECRET_PREFIX_RE.finditer(text))
    hits.extend((m.start(1), m.end(1), "floor:uri_secret") for m in _URI_CRED_RE.finditer(text))
    hits.extend((m.start(1), m.end(1), "floor:auth_header") for m in _AUTH_HEADER_RE.finditer(text))
    for m in _PASSWORD_INLINE_RE.finditer(text):
        val = m.group(1)
        low = val.lower()
        if low not in _CODE_PLACEHOLDERS and not low.startswith(_CODE_PREFIXES) and not _ENV_VAR_REF_RE.fullmatch(val):
            hits.append((m.start(1), m.end(1), "floor:password"))
    hits.extend((m.start(1), m.end(1), "floor:email") for m in _EMAIL_RE.finditer(text))
    if redact_home_paths:
        hits.extend(
            (m.start(1), m.end(1), "floor:home_user")
            for m in _HOME_PATH_USER_RE.finditer(text)
            if m.group(1).casefold() not in _SAFE_HOME_USERS
        )
    for m in _CARD_CANDIDATE_RE.finditer(text):
        raw = m.group(0).strip(" -")
        if luhn_valid("".join(ch for ch in raw if ch.isdigit())):
            s = m.start() + m.group(0).find(raw)
            hits.append((s, s + len(raw), "floor:card"))
    if blocklist:
        folded = text.casefold()
        for term in blocklist:
            pos = 0
            while (idx := folded.find(term, pos)) != -1:
                hits.append((idx, idx + len(term), "blocklist"))
                pos = idx + len(term)
    return tuple(hits)


def scan_line_floor(
    line_index: int,
    text: str,
    *,
    blocklist: Sequence[str] = (),
    redact_home_paths: bool = False,
) -> list[TextSpan]:
    if not text:
        return []
    bl = blocklist if type(blocklist) is tuple else tuple(blocklist)
    return [TextSpan(line_index, s, e, src, 1.0) for s, e, src in _scan_line_floor_cached(text, bl, redact_home_paths)]


def scan_screen_floor(
    lines: Sequence[OcrLine],
    *,
    blocklist: Sequence[str] = (),
    redact_home_paths: bool = False,
) -> list[TextSpan]:
    spans: list[TextSpan] = []
    in_pem = False
    bl = blocklist if type(blocklist) is tuple else tuple(blocklist)
    for i, line in enumerate(lines):
        text = line.text
        if not text:
            continue
        if _PEM_HEADER_RE.search(text):
            in_pem = True
            spans.append(TextSpan(i, 0, len(text), "floor:pem_block", 1.0))
        elif in_pem:
            spans.append(TextSpan(i, 0, len(text), "floor:pem_block", 1.0))
            if _PEM_END_RE.search(text):
                in_pem = False
        else:
            spans.extend(scan_line_floor(i, text, blocklist=bl, redact_home_paths=redact_home_paths))
    return spans
