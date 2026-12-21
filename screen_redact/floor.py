"""High-precision deterministic safety floor + local user personal blocklist.

Design rule:
    This module is NOT a sprawling regex PII engine. Ettin-32M + 2D handles
    context-dependent PII (names, addresses, unlabeled tokens, partial forms,
    Maccy previews). This module ONLY catches unambiguous high-entropy secret
    prefixes, private key headers, URI credentials, emails, home-directory user
    paths, Luhn-valid payment cards, and exact user-configured personal strings
    so zero known secret formats can ever slip past the neural classifier.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

from .types import OcrLine, TextSpan

# Unambiguous vendor secret prefixes & bearer/JWT tokens.
_SECRET_PREFIX_RE = re.compile(
    r"""
    (?<![A-Za-z0-9_])
    (?:
        sk-(?:proj-|live-|test-|ant-[A-Za-z0-9_-]{2,}-)?[A-Za-z0-9_-]{16,}
        | sk_(?:live|test)_[A-Za-z0-9]{16,}
        | pk_(?:live|test)_[A-Za-z0-9]{16,}
        | rk_(?:live|test)_[A-Za-z0-9]{16,}
        | whsec_[A-Za-z0-9]{16,}
        | gh[pousr]_[A-Za-z0-9]{20,}
        | github_pat_[A-Za-z0-9_]{24,}
        | glpat-[A-Za-z0-9_-]{16,}
        | (?:AKIA|ASIA)[0-9A-Z]{16}
        | AIza[0-9A-Za-z_-]{30,}
        | xox[baprs]-[0-9A-Za-z-]{16,}
        | hf_[A-Za-z0-9]{20,}
        | npm_[A-Za-z0-9]{20,}
        | pypi-[A-Za-z0-9_-]{24,}
        | SG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}
        | eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}
    )
    """,
    re.VERBOSE,
)

_PEM_HEADER_RE = re.compile(
    r"-----BEGIN\s+[A-Z0-9 ]*PRIVATE KEY-----",
    re.IGNORECASE,
)

_PEM_END_RE = re.compile(
    r"-----END\s+[A-Z0-9 ]*PRIVATE KEY-----",
    re.IGNORECASE,
)

# Embedded credentials in URLs: scheme://user:password@host
_URI_CRED_RE = re.compile(
    r"[a-zA-Z][a-zA-Z0-9+.-]{1,15}://[^/\s:@]{1,64}:([^/\s@]{3,128})@"
)

# Explicit Authorization Bearer / Basic headers
_AUTH_HEADER_RE = re.compile(
    r"\b(?:Authorization\s*:\s*)?(?:Bearer|Basic)\s+([A-Za-z0-9._~+/=-]{8,})",
    re.IGNORECASE,
)

# Standard email addresses (excluding obvious placeholder/type syntax)
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])([A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24})(?![A-Za-z0-9._%+-])"
)

# OS home directory usernames: /Users/<name>/, /home/<name>/, C:\Users\<name>\
_HOME_PATH_USER_RE = re.compile(
    r"(?:(?:/Users|/home)/|[A-Za-z]:\\Users\\)([A-Za-z0-9._-]{2,32})(?=[/\\]|$)"
)

# Explicit Password: / Passphrase: value on same line
_PASSWORD_INLINE_RE = re.compile(
    r"\b(?:password|passwd|passphrase|secret_key|api_secret|client_secret)\s*[:=]\s*['\"]?([^\s'\",;]{4,})",
    re.IGNORECASE,
)

# Candidate 13-19 digit sequences separated by optional spaces or dashes for Luhn check.
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")

# Safe OS home-dir names that aren't personal usernames.
_SAFE_HOME_USERS = frozenset({"shared", "public", "default", "all users", "runner", "root", "ubuntu", "admin", "user"})


def luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    if len(set(digits)) == 1:
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        d = ord(ch) - 48
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def load_blocklist(path: str | Path | None) -> tuple[str, ...]:
    """Load local user personal blocklist terms (one per line, # comments ignored).

    Never logs or echoes the loaded entries.
    """
    if not path:
        return ()
    p = Path(path)
    if not p.is_file():
        return ()
    terms: list[str] = []
    for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        term = raw.strip()
        if not term or term.startswith("#") or len(term) < 3:
            continue
        terms.append(term.casefold())
    return tuple(dict.fromkeys(terms))


def load_allowlist(path: str | Path | None) -> tuple[str, ...]:
    """Load local user allowlist terms that should never be redacted (unless also in blocklist)."""
    return load_blocklist(path)


@lru_cache(maxsize=4096)
def _scan_line_floor_cached(
    text: str,
    blocklist: tuple[str, ...],
    redact_home_paths: bool,
) -> tuple[tuple[int, int, str], ...]:
    """Cached pure-regex deterministic floor scan for a single line of text."""
    hits: list[tuple[int, int, str]] = []

    if _PEM_HEADER_RE.search(text):
        hits.append((0, len(text), "floor:pem_header"))

    for m in _SECRET_PREFIX_RE.finditer(text):
        hits.append((m.start(), m.end(), "floor:secret_prefix"))

    for m in _URI_CRED_RE.finditer(text):
        hits.append((m.start(1), m.end(1), "floor:uri_secret"))

    for m in _AUTH_HEADER_RE.finditer(text):
        hits.append((m.start(1), m.end(1), "floor:auth_header"))

    for m in _PASSWORD_INLINE_RE.finditer(text):
        val = m.group(1)
        # Skip obvious code placeholders like `""`, `None`, `os.environ[...]`, `process.env...`
        low = val.lower()
        if low in {"none", "null", "true", "false", "undefined", "str", "string"}:
            continue
        if low.startswith(("os.", "env.", "process.env", "config.", "settings.", "self.", "$")):
            continue
        hits.append((m.start(1), m.end(1), "floor:password"))

    for m in _EMAIL_RE.finditer(text):
        hits.append((m.start(1), m.end(1), "floor:email"))

    if redact_home_paths:
        for m in _HOME_PATH_USER_RE.finditer(text):
            user = m.group(1)
            if user.casefold() not in _SAFE_HOME_USERS:
                hits.append((m.start(1), m.end(1), "floor:home_user"))

    for m in _CARD_CANDIDATE_RE.finditer(text):
        raw = m.group(0).strip(" -")
        digits = "".join(ch for ch in raw if ch.isdigit())
        if luhn_valid(digits):
            start = m.start() + m.group(0).find(raw)
            hits.append((start, start + len(raw), "floor:card"))

    if blocklist:
        folded = text.casefold()
        for term in blocklist:
            pos = 0
            while True:
                idx = folded.find(term, pos)
                if idx == -1:
                    break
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
    """Return unambiguous deterministic PII/secret spans on a single OCR line."""
    if not text:
        return []
    bl = blocklist if type(blocklist) is tuple else tuple(blocklist)
    cached = _scan_line_floor_cached(text, bl, redact_home_paths)
    if not cached:
        return []
    return [TextSpan(line_index, s, e, src, 1.0) for s, e, src in cached]


def scan_screen_floor(
    lines: Sequence[OcrLine],
    *,
    blocklist: Sequence[str] = (),
    redact_home_paths: bool = False,
) -> list[TextSpan]:
    """Run deterministic floor across XY-cut ordered screen lines (including multi-line PEM blocks)."""
    spans: list[TextSpan] = []
    in_pem_block = False

    for i, line in enumerate(lines):
        text = line.text
        if not text:
            continue

        if _PEM_HEADER_RE.search(text):
            in_pem_block = True
            spans.append(TextSpan(i, 0, len(text), "floor:pem_block", 1.0))
            continue

        if in_pem_block:
            spans.append(TextSpan(i, 0, len(text), "floor:pem_block", 1.0))
            if _PEM_END_RE.search(text):
                in_pem_block = False
            continue

        spans.extend(
            scan_line_floor(
                i,
                text,
                blocklist=blocklist,
                redact_home_paths=redact_home_paths,
            )
        )

    return spans
