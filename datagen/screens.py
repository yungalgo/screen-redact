"""Programmatic 2560x1440 & 1920x1080 desktop screen layout generator for Dataset v2.

Covers the 6 core real-world programming livestream surfaces:
  1. split_ide_terminal   — dual-pane editor + terminal (.env, ssh, curl, wrapped secrets, PEM keys)
  2. maccy_clipboard      — dark/blue-selected clipboard popup + floating side preview popover
  3. web_form_partial     — browser billing/profile/auth forms (full, empty placeholders, AND WebPII mid-typing partial fills!)
  4. chat_notification    — Slack/email/macOS 2FA toast overlay on top of clean IDE
  5. secrets_dashboard    — SaaS API keys / team members / billing cards
  6. clean_coding         — 100% hard-negative screens (ZERO PII) to crush false positives
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .hard_negatives import (
    CLI_AGENT_HEADERS,
    EDITOR_TABS,
    MACCY_CLEAN_ENTRIES,
    MACOS_MENU_LEFT,
    NAV_ITEMS,
    TEST_MODULES,
    WORKSPACE_NAMES,
    pick_code_lines,
    pick_terminal_lines,
    random_build_tag,
    random_git_diffstat_lines,
    random_git_sha,
    random_test_pass_lines,
    random_uuid,
)
from .identities import IdentityFactory
from .noise import jitter_bbox, perturb_line_and_spans


@dataclass(slots=True)
class LabeledSpan:
    start: int
    end: int
    category: str

    def to_dict(self) -> dict:
        return {"start": self.start, "end": self.end, "category": self.category}


@dataclass(slots=True)
class SyntheticLine:
    x: int
    y: int
    w: int
    h: int
    text: str
    spans: list[LabeledSpan] = field(default_factory=list)
    fg: tuple[int, int, int] = (230, 232, 236)
    bg: tuple[int, int, int] | None = None
    font_size: int = 16
    monospace: bool = True

    def to_dict(self) -> dict:
        return {
            "bbox": [self.x, self.y, self.w, self.h],
            "text": self.text,
            "spans": [s.to_dict() for s in self.spans],
        }


@dataclass(slots=True)
class DecorativePanel:
    """Visual chrome / popup / colorful image panel used when rendering PNGs."""

    x: int
    y: int
    w: int
    h: int
    fill: tuple[int, int, int]
    border: tuple[int, int, int] | None = None
    kind: str = "panel"  # "panel" | "highlight" | "photo_distractor"


@dataclass(slots=True)
class SyntheticScreen:
    screen_id: str
    split: str
    layout: str
    width: int
    height: int
    theme: str
    bg_color: tuple[int, int, int]
    panels: list[DecorativePanel]
    lines: list[SyntheticLine]

    def to_record(self) -> dict:
        return {
            "id": self.screen_id,
            "split": self.split,
            "layout": self.layout,
            "width": self.width,
            "height": self.height,
            "theme": self.theme,
            "lines": [ln.to_dict() for ln in self.lines],
        }


def _estimate_width(text: str, font_size: int, monospace: bool, max_w: int) -> int:
    char_w = font_size * (0.61 if monospace else 0.54)
    return max(12, min(max_w, round(len(text) * char_w) + 6))


def _line_with_match(
    x: int,
    y: int,
    text: str,
    targets: list[tuple[str, str]],
    *,
    max_w: int,
    font_size: int = 16,
    monospace: bool = True,
    fg: tuple[int, int, int] = (225, 228, 234),
    bg: tuple[int, int, int] | None = None,
) -> SyntheticLine:
    # Ensure text never overflows its pane/container horizontally.
    char_w = font_size * (0.62 if monospace else 0.56)
    max_chars = max(8, int((max_w - 8) / max(1.0, char_w)))
    if len(text) > max_chars:
        text = text[:max_chars]

    spans: list[LabeledSpan] = []
    for needle, cat in targets:
        if not needle:
            continue
        # Match full needle, or truncated prefix if the secret itself was clipped at the right pane edge
        search_needle = needle
        idx = text.find(search_needle)
        if idx == -1 and len(needle) >= 8:
            # Check if a prefix of needle sits at the clipped end of `text`
            for k in range(min(len(needle), len(text)), 5, -1):
                if text.endswith(needle[:k]):
                    spans.append(LabeledSpan(len(text) - k, len(text), cat))
                    break
            continue
        pos = 0
        while True:
            idx = text.find(search_needle, pos)
            if idx == -1:
                break
            spans.append(LabeledSpan(idx, idx + len(search_needle), cat))
            pos = idx + len(search_needle)
    # Deduplicate overlapping spans cleanly
    spans.sort(key=lambda s: (s.start, -s.end))
    merged: list[LabeledSpan] = []
    for sp in spans:
        if merged and sp.start < merged[-1].end:
            if sp.end > merged[-1].end:
                merged[-1] = LabeledSpan(merged[-1].start, sp.end, merged[-1].category)
        else:
            merged.append(sp)
    w = _estimate_width(text, font_size, monospace, max_w)
    h = max(14, round(font_size * 1.32))
    return SyntheticLine(x, y, w, h, text, merged, fg=fg, bg=bg, font_size=font_size, monospace=monospace)


def _add_macos_menubar(
    lines: list[SyntheticLine],
    panels: list[DecorativePanel],
    width: int,
    theme: str,
    rng: random.Random,
):
    bar_bg = (28, 30, 34) if theme == "dark" else (238, 240, 244)
    fg = (220, 224, 230) if theme == "dark" else (30, 34, 40)
    panels.append(DecorativePanel(0, 0, width, 32, bar_bg, border=None))

    x = 24
    app_name = rng.choice(("Cursor", "Ghostty", "cmux", "Xcode", "Chrome", "Arc", "Terminal"))
    for item in (app_name, *MACOS_MENU_LEFT[:6]):
        ln = _line_with_match(x, 6, item, [], max_w=160, font_size=14, monospace=False, fg=fg)
        lines.append(ln)
        x += ln.w + 18

    rx = width - 290
    date_tok = rng.choice(("Sat Dec 19", "Mon Jan 12", "Thu Oct 08", "Wed Mar 04"))
    time_tok = rng.choice(("4:15 PM", "11:42 AM", "9:05 PM", "2:38 PM"))
    for item in (f"{rng.randint(62, 100)}%", date_tok, time_tok):
        ln = _line_with_match(rx, 6, item, [], max_w=140, font_size=14, monospace=False, fg=fg)
        lines.append(ln)
        rx += ln.w + 16


def _add_split_ide_base(
    lines: list[SyntheticLine],
    panels: list[DecorativePanel],
    width: int,
    height: int,
    theme: str,
    rng: random.Random,
    *,
    left_extra: list[tuple[str, list[tuple[str, str]]]] | None = None,
    right_extra: list[tuple[str, list[tuple[str, str]]]] | None = None,
):
    fg = (214, 220, 228) if theme == "dark" else (28, 32, 38)
    dim = (130, 138, 150) if theme == "dark" else (110, 118, 128)
    pane_bg = (16, 18, 22) if theme == "dark" else (250, 251, 252)
    tab_bg = (24, 27, 33) if theme == "dark" else (234, 236, 240)
    border = (48, 52, 62) if theme == "dark" else (208, 212, 218)

    gutter = max(84, int(width * 0.045))
    pane_w = (width - gutter - 48) // 2
    left_x = 24
    right_x = left_x + pane_w + gutter
    top_y = 48
    pane_h = height - top_y - 24

    panels.append(DecorativePanel(left_x, top_y, pane_w, pane_h, pane_bg, border=border))
    panels.append(DecorativePanel(right_x, top_y, pane_w, pane_h, pane_bg, border=border))
    panels.append(DecorativePanel(left_x, top_y, pane_w, 34, tab_bg, border=border))
    panels.append(DecorativePanel(right_x, top_y, pane_w, 34, tab_bg, border=border))

    # Tabs
    tx = left_x + 14
    for tab in rng.sample(EDITOR_TABS, 3):
        ln = _line_with_match(tx, top_y + 7, tab, [], max_w=200, font_size=14, monospace=False, fg=fg)
        lines.append(ln)
        tx += ln.w + 22
    lines.append(_line_with_match(right_x + 14, top_y + 7, "zsh — main", [], max_w=220, font_size=14, monospace=True, fg=fg))

    # Left pane lines
    font_sz = 16 if width >= 2200 else 14
    line_step = round(font_sz * 1.75)
    max_rows = min(38, (pane_h - 60) // line_step)

    code = pick_code_lines(rng, max_rows)
    left_rows: list[tuple[str, list[tuple[str, str]]]] = [(c, []) for c in code]
    if left_extra:
        insert_at = rng.randint(2, max(2, len(left_rows) - len(left_extra) - 1))
        left_rows[insert_at : insert_at + len(left_extra)] = left_extra

    y = top_y + 48
    for text, targets in left_rows[:max_rows]:
        if text.strip():
            lines.append(_line_with_match(left_x + 20, y, text, targets, max_w=pane_w - 40, font_size=font_sz, monospace=True, fg=fg))
        y += line_step

    # Right pane lines
    term = pick_terminal_lines(rng, max_rows)
    right_rows: list[tuple[str, list[tuple[str, str]]]] = [(t, []) for t in term]
    if right_extra:
        insert_at = rng.randint(1, max(1, len(right_rows) - len(right_extra) - 1))
        right_rows[insert_at : insert_at + len(right_extra)] = right_extra

    y = top_y + 48
    for text, targets in right_rows[:max_rows]:
        if text.strip():
            lines.append(_line_with_match(right_x + 20, y, text, targets, max_w=pane_w - 40, font_size=font_sz, monospace=True, fg=fg))
        y += line_step

    # Bottom status bar text
    lines.append(_line_with_match(left_x + 20, height - 46, "UTF-8   LF   Python 3.12   Ln 42, Col 18", [], max_w=460, font_size=13, monospace=True, fg=dim))
    lines.append(_line_with_match(right_x + 20, height - 46, "auto • 30 fps • RTX 3090", [], max_w=360, font_size=13, monospace=True, fg=dim))


def _gen_split_ide_terminal(
    factory: IdentityFactory,
    rng: random.Random,
    width: int,
    height: int,
    theme: str,
) -> tuple[list[DecorativePanel], list[SyntheticLine]]:
    panels: list[DecorativePanel] = []
    lines: list[SyntheticLine] = []
    _add_macos_menubar(lines, panels, width, theme, rng)

    person = factory.person()
    left_extra: list[tuple[str, list[tuple[str, str]]]] = []
    right_extra: list[tuple[str, list[tuple[str, str]]]] = []

    scenario = rng.choice(("env_and_ssh", "wrapped_secret", "pem_block", "curl_and_home"))
    if scenario == "env_and_ssh":
        k1, c1 = factory.secret(rng.choice(("openai", "anthropic", "stripe", "github")))
        k2, c2 = factory.secret(rng.choice(("random_hyphen", "hex32", "password")))
        k3, c3 = factory.secret("db_uri")
        var1 = rng.choice(("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "STRIPE_SECRET_KEY", "GITHUB_TOKEN"))
        var2 = rng.choice(("APP_SIGNING_TOKEN", "LOCAL_CHANNEL_ID", "WEBHOOK_SECRET", "ADMIN_PASS"))
        left_extra = [
            ("# .env.production (DO NOT COMMIT)", []),
            (f"{var1}={k1}", [(k1, c1)]),
            (f"{var2}={k2}", [(k2, c2)]),
            (f"DATABASE_URL={k3}", [(k3, c3)]),
            (f"OWNER_EMAIL={person.email}", [(person.email, "email")]),
        ]
        right_extra = [
            (f"$ ssh -i /Users/{person.username}/.ssh/id_ed25519 {person.username}@{person.public_ip}", [
                (person.username, "username"),
                (person.public_ip, "public_ip"),
            ]),
            (f"Connected to {person.public_ip} as {person.username}", [
                (person.public_ip, "public_ip"),
                (person.username, "username"),
            ]),
        ]
    elif scenario == "wrapped_secret":
        # Long secret wrapped across 2 consecutive terminal lines!
        sec, cat = factory.secret(rng.choice(("openai", "jwt", "aws_secret")))
        split_at = len(sec) // 2
        part1, part2 = sec[:split_at], sec[split_at:]
        right_extra = [
            ("$ cat .env | grep TOKEN", []),
            (f"SERVICE_AUTH_TOKEN={part1}", [(part1, cat)]),
            (f"{part2}", [(part2, cat)]),
            (f"ADMIN_CONTACT={person.full_name} <{person.email}>", [
                (person.full_name, "person_name"),
                (person.email, "email"),
            ]),
        ]
    elif scenario == "pem_block":
        pem = factory.pem_block(n_body_lines=rng.randint(4, 7))
        right_extra = [("$ cat ~/.ssh/id_ed25519", [])] + [(ln, [(ln, "private_key")]) for ln in pem]
    else:
        tok, cat = factory.secret(rng.choice(("jwt", "random_hyphen", "slack")))
        right_extra = [
            (f"$ curl -H 'Authorization: Bearer {tok}' https://api.service.dev/v1/me", [(tok, cat)]),
            (f'{{"name": "{person.full_name}", "email": "{person.email}", "phone": "{person.phone}"}}', [
                (person.full_name, "person_name"),
                (person.email, "email"),
                (person.phone, "phone"),
            ]),
            (f"Saved receipt to /Users/{person.username}/Desktop/invoice.pdf", [(person.username, "username")]),
        ]

    _add_split_ide_base(
        lines, panels, width, height, theme, rng,
        left_extra=left_extra, right_extra=right_extra,
    )
    return panels, lines


def _gen_maccy_clipboard(
    factory: IdentityFactory,
    rng: random.Random,
    width: int,
    height: int,
    theme: str,
) -> tuple[list[DecorativePanel], list[SyntheticLine]]:
    """Generate split background + Maccy-style clipboard manager popup + side preview popover."""
    panels: list[DecorativePanel] = []
    lines: list[SyntheticLine] = []
    _add_macos_menubar(lines, panels, width, theme, rng)

    # Background: clean split code/terminal + optional colorful distractor image behind popup
    _add_split_ide_base(lines, panels, width, height, theme, rng)

    # Put a colorful photo distractor tile behind the popup just like the real screenshot
    panels.append(DecorativePanel(int(width * 0.36), int(height * 0.24), 420, 320, (44, 118, 178), kind="photo_distractor"))

    person = factory.person()
    hex_sec, _ = factory.secret("hex32")
    rand_tok, _ = factory.secret("random_hyphen")
    api_key, _ = factory.secret(rng.choice(("openai", "github", "stripe")))
    pw, _ = factory.secret("password")

    # Keep explicit unit labels ("Suite"/"Apt"/"Unit") paired adjacent to the street row in Maccy
    # so standalone "#12" never conflicts with GitHub issue numbers like "#14".
    explicit_unit = person.unit if not person.unit.startswith("#") else f"Suite {rng.randint(100, 999)}"
    sensitive_pool: list[tuple[str, list[tuple[str, str]], list[tuple[str, list[tuple[str, str]]]]]] = [
        (rand_tok, [(rand_tok, "secret_token")], [(rand_tok, [(rand_tok, "secret_token")])]),
        (f"Local Channel ID: {hex_sec}", [(hex_sec, "hex_secret")], [(hex_sec, [(hex_sec, "hex_secret")])]),
        (person.email, [(person.email, "email")], [(person.email, [(person.email, "email")])]),
        (api_key, [(api_key, "api_key")], [(api_key[:28], [(api_key[:28], "api_key")]), (api_key[28:], [(api_key[28:], "api_key")])]),
        (f"Password: {pw}", [(pw, "password")], [(f"Password: {pw}", [(pw, "password")])]),
        (person.phone, [(person.phone, "phone")], [(person.phone, [(person.phone, "phone")])]),
        (f"ping -n 1 {person.public_ip}", [(person.public_ip, "public_ip")], [(f"ping -n 1 {person.public_ip}", [(person.public_ip, "public_ip")])]),
    ]
    include_addr_pair = rng.random() < 0.65
    n_other_sens = rng.randint(2, 4) if include_addr_pair else rng.randint(4, 6)
    chosen_sens = rng.sample(sensitive_pool, n_other_sens)
    total_sens = len(chosen_sens) + (2 if include_addr_pair else 0)
    clean_items = rng.sample(MACCY_CLEAN_ENTRIES, 12 - total_sens)

    rows: list[tuple[str, list[tuple[str, str]], list[tuple[str, list[tuple[str, str]]]]]] = []
    for c in clean_items:
        rows.append((c, [], [(c, [])]))
    rows.extend(chosen_sens)
    rng.shuffle(rows)
    if include_addr_pair:
        insert_pos = rng.randint(0, len(rows))
        addr_rows = [
            (explicit_unit, [(explicit_unit, "address_unit")], [(explicit_unit, [(explicit_unit, "address_unit")])]),
            (person.street, [(person.street, "street_address")], [
                (person.street, [(person.street, "street_address")]),
                (person.city_state_zip, [(person.city_state_zip, "city_address")]),
            ]),
        ]
        rows[insert_pos:insert_pos] = addr_rows

    # Popup geometry (right-ish side, matching Maccy)
    pop_w = min(1320, int(width * 0.56))
    pop_h = min(840, int(height * 0.64))
    pop_x = width - pop_w - 36
    pop_y = int(height * 0.22)
    pop_bg = (30, 34, 42) if theme == "dark" else (245, 246, 249)
    pop_border = (78, 84, 96) if theme == "dark" else (190, 195, 204)
    fg = (232, 236, 242) if theme == "dark" else (24, 28, 34)
    blue_hl = (10, 108, 228)

    # Remove background lines occluded by the popup so labels match visible screen text!
    lines = [
        ln for ln in lines
        if not (ln.x + ln.w > pop_x and ln.x < pop_x + pop_w and ln.y + ln.h > pop_y and ln.y < pop_y + pop_h)
    ]

    panels.append(DecorativePanel(pop_x, pop_y, pop_w, pop_h, pop_bg, border=pop_border))
    lines.append(_line_with_match(pop_x + 18, pop_y + 14, "Maccy   Search clipboard history...", [], max_w=pop_w - 40, font_size=16, monospace=False, fg=(150, 158, 170)))

    selected_idx = rng.randrange(len(rows))
    row_y = pop_y + 54
    row_step = max(36, (pop_h - 140) // len(rows))
    for i, (txt, targets, _) in enumerate(rows):
        is_sel = i == selected_idx
        if is_sel:
            panels.append(DecorativePanel(pop_x + 8, row_y - 4, pop_w - 16, row_step - 2, blue_hl, kind="highlight"))
        row_fg = (255, 255, 255) if is_sel else fg
        row_bg = blue_hl if is_sel else None
        lines.append(_line_with_match(pop_x + 22, row_y + 4, txt, targets, max_w=pop_w - 110, font_size=15, monospace=False, fg=row_fg, bg=row_bg))
        if i < 9:
            lines.append(_line_with_match(pop_x + pop_w - 64, row_y + 4, f"⌘ {i + 1}", [], max_w=54, font_size=14, monospace=False, fg=row_fg, bg=row_bg))
        row_y += row_step

    # Footer items
    for j, foot in enumerate(("Clear all", "Preferences...", "Quit")):
        lines.append(_line_with_match(pop_x + 22, pop_y + pop_h - 86 + j * 26, foot, [], max_w=200, font_size=14, monospace=False, fg=fg))

    # Floating side preview popover (to the left of the popup, showing the selected item!)
    prev_w = min(480, int(width * 0.22))
    prev_h = 260
    prev_x = max(24, pop_x - prev_w - 18)
    prev_y = max(60, pop_y + 60 + min(selected_idx * row_step, pop_h - prev_h - 40))

    lines = [
        ln for ln in lines
        if not (ln.x + ln.w > prev_x and ln.x < prev_x + prev_w and ln.y + ln.h > prev_y and ln.y < prev_y + prev_h)
    ]
    panels.append(DecorativePanel(prev_x, prev_y, prev_w, prev_h, pop_bg, border=pop_border))

    _, _, preview_lines = rows[selected_idx]
    py = prev_y + 20
    for ptxt, ptargets in preview_lines:
        lines.append(_line_with_match(prev_x + 20, py, ptxt, ptargets, max_w=prev_w - 40, font_size=15, monospace=True, fg=fg))
        py += 28
    meta_lines = (
        "Application: cmux",
        "First copy time: December 19, 2026 3:16 PM",
        "Number of copies: 2",
        "Press Alt+P to pin.",
    )
    py = prev_y + 130
    for mtxt in meta_lines:
        lines.append(_line_with_match(prev_x + 20, py, mtxt, [], max_w=prev_w - 40, font_size=13, monospace=False, fg=(155, 162, 174)))
        py += 24

    return panels, lines


def _gen_web_form(
    factory: IdentityFactory,
    rng: random.Random,
    width: int,
    height: int,
    theme: str,
) -> tuple[list[DecorativePanel], list[SyntheticLine]]:
    """Generate browser form with full values, WebPII partial-fill typing states, and empty placeholders."""
    panels: list[DecorativePanel] = []
    lines: list[SyntheticLine] = []
    _add_macos_menubar(lines, panels, width, theme, rng)

    card_bg = (28, 31, 38) if theme == "dark" else (255, 255, 255)
    input_bg = (18, 20, 26) if theme == "dark" else (244, 246, 250)
    border = (62, 68, 82) if theme == "dark" else (206, 212, 222)
    fg = (232, 236, 242) if theme == "dark" else (26, 30, 38)
    muted = (140, 148, 162) if theme == "dark" else (120, 128, 140)

    # Browser address bar
    panels.append(DecorativePanel(0, 32, width, 48, card_bg, border=border))
    url = rng.choice((
        "https://dashboard.cloudapp.dev/settings/billing",
        "https://console.payments.io/account/profile",
        "https://app.workspace.dev/onboarding/payment",
        "https://portal.hosting.io/security/tokens",
    ))
    lines.append(_line_with_match(180, 46, url, [], max_w=820, font_size=15, monospace=False, fg=muted))

    # Form card centered
    card_w = min(980, int(width * 0.48))
    card_h = min(1080, height - 160)
    card_x = (width - card_w) // 2
    card_y = 112
    panels.append(DecorativePanel(card_x, card_y, card_w, card_h, card_bg, border=border))

    # Optional colorful sidebar illustration (distractor)
    if card_x > 260:
        panels.append(DecorativePanel(48, 140, card_x - 96, 340, (66, 98, 168), kind="photo_distractor"))

    person = factory.person()
    api_key, _ = factory.secret(rng.choice(("openai", "stripe", "random_hyphen")))
    pw, _ = factory.secret("password")

    # Decide form mode: 35% WebPII partial-fill mid-typing, 45% full filled, 20% empty placeholders (hard negative!)
    mode = rng.choices(("partial", "full", "empty"), weights=(0.35, 0.45, 0.20), k=1)[0]

    heading = rng.choice(("Billing & Payment Details", "Account Profile", "Identity Verification", "API Credentials"))
    lines.append(_line_with_match(card_x + 42, card_y + 32, heading, [], max_w=card_w - 84, font_size=24, monospace=False, fg=fg))
    lines.append(_line_with_match(card_x + 42, card_y + 72, "Update your workspace billing information below.", [], max_w=card_w - 84, font_size=15, monospace=False, fg=muted))

    field_specs: list[tuple[str, str, str, str]] = [
        ("Full Name", person.full_name, "person_name", "Enter your full name"),
        ("Email Address", person.email, "email", "Enter your email address"),
        ("Phone Number", person.phone, "phone", "(000) 000-0000"),
        ("Street Address", person.street, "street_address", "Enter street address"),
        ("Apartment / Suite", person.unit, "address_unit", "Apt, Suite, Unit (optional)"),
        ("City, State, ZIP", person.city_state_zip, "city_address", "City, State, Postal code"),
        ("Card Number", person.card_number, "card_number", "0000 0000 0000 0000"),
        ("Expiry Date", person.card_exp, "card_exp", "MM / YY"),
        ("CVV", person.card_cvv, "card_cvv", "3 digits"),
        ("Date of Birth", person.dob, "dob", "MM/DD/YYYY"),
        ("SSN", person.ssn, "ssn", "XXX-XX-XXXX"),
        ("API Secret Key", api_key, "api_key", "Paste secret key"),
        ("Account Password", pw, "password", "Enter password"),
    ]
    chosen = rng.sample(field_specs, rng.randint(6, 9))

    y = card_y + 124
    # Support both stacked (label above input) and horizontal (label left of input) layouts!
    stacked = rng.random() < 0.72
    step = 104 if stacked else 72

    for idx, (label, val, cat, placeholder) in enumerate(chosen):
        if y + 80 > card_y + card_h - 60:
            break
        if stacked:
            lines.append(_line_with_match(card_x + 42, y, label, [], max_w=400, font_size=15, monospace=False, fg=fg))
            box_x, box_y, box_w, box_h = card_x + 42, y + 30, card_w - 84, 46
        else:
            lines.append(_line_with_match(card_x + 42, y + 12, label, [], max_w=240, font_size=15, monospace=False, fg=fg))
            box_x, box_y, box_w, box_h = card_x + 290, y, card_w - 332, 46

        panels.append(DecorativePanel(box_x, box_y, box_w, box_h, input_bg, border=border))

        if mode == "empty":
            # Empty placeholder — strictly NON-sensitive!
            if rng.random() < 0.85:
                lines.append(_line_with_match(box_x + 14, box_y + 12, placeholder, [], max_w=box_w - 28, font_size=16, monospace=False, fg=muted))
        elif mode == "partial":
            # Mix filled earlier fields, ONE active mid-typing partial field, and empty later fields!
            if idx < 2:
                lines.append(_line_with_match(box_x + 14, box_y + 12, val, [(val, cat)], max_w=box_w - 28, font_size=16, monospace=False, fg=fg))
            elif idx == 2 or rng.random() < 0.45:
                partial = factory.partial_prefix(val)
                # Include blinking cursor bar sometimes (`4242|` or `ali`)
                shown = partial + ("|" if rng.random() < 0.35 else "")
                lines.append(_line_with_match(box_x + 14, box_y + 12, shown, [(partial, f"partial_{cat}")], max_w=box_w - 28, font_size=16, monospace=False, fg=fg))
            else:
                lines.append(_line_with_match(box_x + 14, box_y + 12, placeholder, [], max_w=box_w - 28, font_size=16, monospace=False, fg=muted))
        else:
            lines.append(_line_with_match(box_x + 14, box_y + 12, val, [(val, cat)], max_w=box_w - 28, font_size=16, monospace=False, fg=fg))

        y += step

    # Non-sensitive Save / Cancel buttons
    panels.append(DecorativePanel(card_x + 42, card_y + card_h - 62, 160, 42, (36, 114, 232)))
    lines.append(_line_with_match(card_x + 76, card_y + card_h - 51, "Save Changes", [], max_w=130, font_size=15, monospace=False, fg=(255, 255, 255)))
    lines.append(_line_with_match(card_x + 228, card_y + card_h - 51, "Cancel", [], max_w=90, font_size=15, monospace=False, fg=muted))
    return panels, lines


def _gen_chat_notification(
    factory: IdentityFactory,
    rng: random.Random,
    width: int,
    height: int,
    theme: str,
) -> tuple[list[DecorativePanel], list[SyntheticLine]]:
    """Clean coding IDE with a sudden top-right macOS notification toast (2FA / email / DM)."""
    panels: list[DecorativePanel] = []
    lines: list[SyntheticLine] = []
    _add_macos_menubar(lines, panels, width, theme, rng)
    _add_split_ide_base(lines, panels, width, height, theme, rng)

    person = factory.person()
    otp, _ = factory.secret("otp")
    pw, _ = factory.secret("password")

    toast_w = 430
    toast_h = 112
    toast_x = width - toast_w - 28
    toast_y = 48
    toast_bg = (40, 44, 54) if theme == "dark" else (246, 248, 252)
    toast_border = (96, 104, 120) if theme == "dark" else (196, 202, 212)
    fg = (238, 240, 245) if theme == "dark" else (24, 28, 34)
    muted = (160, 168, 180) if theme == "dark" else (105, 112, 125)

    lines = [
        ln for ln in lines
        if not (ln.x + ln.w > toast_x and ln.x < toast_x + toast_w and ln.y + ln.h > toast_y and ln.y < toast_y + toast_h)
    ]
    panels.append(DecorativePanel(toast_x, toast_y, toast_w, toast_h, toast_bg, border=toast_border))

    kind = rng.choice(("otp", "mail", "dm_address", "dm_secret"))
    if kind == "otp":
        lines.append(_line_with_match(toast_x + 18, toast_y + 14, "Messages   now", [], max_w=toast_w - 36, font_size=14, monospace=False, fg=muted))
        lines.append(_line_with_match(toast_x + 18, toast_y + 42, f"Your security code is {otp}. Do not share.", [(otp, "otp")], max_w=toast_w - 36, font_size=15, monospace=False, fg=fg))
        lines.append(_line_with_match(toast_x + 18, toast_y + 72, f"Sent to {person.phone}", [(person.phone, "phone")], max_w=toast_w - 36, font_size=13, monospace=False, fg=muted))
    elif kind == "mail":
        lines.append(_line_with_match(toast_x + 18, toast_y + 14, f"Mail • {person.full_name}", [(person.full_name, "person_name")], max_w=toast_w - 36, font_size=14, monospace=False, fg=fg))
        lines.append(_line_with_match(toast_x + 18, toast_y + 42, f"From: {person.email}", [(person.email, "email")], max_w=toast_w - 36, font_size=14, monospace=False, fg=muted))
        lines.append(_line_with_match(toast_x + 18, toast_y + 72, f"Invoice for {person.street}", [(person.street, "street_address")], max_w=toast_w - 36, font_size=14, monospace=False, fg=fg))
    elif kind == "dm_address":
        lines.append(_line_with_match(toast_x + 18, toast_y + 14, f"Slack • {person.full_name}", [(person.full_name, "person_name")], max_w=toast_w - 36, font_size=14, monospace=False, fg=fg))
        lines.append(_line_with_match(toast_x + 18, toast_y + 44, f"Ship the monitor to {person.street}, {person.unit}", [
            (person.street, "street_address"),
            (person.unit, "address_unit"),
        ], max_w=toast_w - 36, font_size=14, monospace=False, fg=fg))
        lines.append(_line_with_match(toast_x + 18, toast_y + 74, person.city_state_zip, [(person.city_state_zip, "city_address")], max_w=toast_w - 36, font_size=14, monospace=False, fg=fg))
    else:
        lines.append(_line_with_match(toast_x + 18, toast_y + 14, f"Discord • {person.username}", [(person.username, "username")], max_w=toast_w - 36, font_size=14, monospace=False, fg=fg))
        lines.append(_line_with_match(toast_x + 18, toast_y + 44, f"Staging login password is {pw}", [(pw, "password")], max_w=toast_w - 36, font_size=14, monospace=False, fg=fg))
        lines.append(_line_with_match(toast_x + 18, toast_y + 74, f"Host: {person.public_ip}", [(person.public_ip, "public_ip")], max_w=toast_w - 36, font_size=14, monospace=False, fg=muted))

    return panels, lines


def _gen_secrets_dashboard(
    factory: IdentityFactory,
    rng: random.Random,
    width: int,
    height: int,
    theme: str,
) -> tuple[list[DecorativePanel], list[SyntheticLine]]:
    """SaaS cloud console showing API keys table, team member emails, and bank/billing summary."""
    panels: list[DecorativePanel] = []
    lines: list[SyntheticLine] = []
    _add_macos_menubar(lines, panels, width, theme, rng)

    side_bg = (22, 24, 30) if theme == "dark" else (240, 242, 246)
    card_bg = (30, 34, 42) if theme == "dark" else (255, 255, 255)
    border = (56, 62, 74) if theme == "dark" else (210, 214, 222)
    fg = (232, 236, 242) if theme == "dark" else (24, 28, 36)
    muted = (142, 150, 164) if theme == "dark" else (112, 120, 134)

    # Sidebar
    side_w = 240
    panels.append(DecorativePanel(0, 32, side_w, height - 32, side_bg, border=border))
    for i, nav in enumerate(("Overview", "Deployments", "API Keys", "Team Members", "Billing", "Audit Log", "Settings")):
        lines.append(_line_with_match(28, 72 + i * 44, nav, [], max_w=180, font_size=16, monospace=False, fg=fg if nav == "API Keys" else muted))

    main_x = side_w + 48
    main_w = width - main_x - 48
    panels.append(DecorativePanel(main_x, 72, main_w, 420, card_bg, border=border))
    lines.append(_line_with_match(main_x + 28, 96, "API Keys & Webhooks", [], max_w=400, font_size=22, monospace=False, fg=fg))
    lines.append(_line_with_match(main_x + 28, 142, "NAME", [], max_w=200, font_size=13, monospace=False, fg=muted))
    lines.append(_line_with_match(main_x + 340, 142, "SECRET VALUE", [], max_w=300, font_size=13, monospace=False, fg=muted))
    lines.append(_line_with_match(main_x + main_w - 220, 142, "LAST USED", [], max_w=180, font_size=13, monospace=False, fg=muted))

    key_names = ("Production Inference", "CI Deploy Runner", "Webhook Signing", "Local Dev Token", "Analytics Export")
    for i, kname in enumerate(key_names):
        ry = 186 + i * 52
        lines.append(_line_with_match(main_x + 28, ry, kname, [], max_w=280, font_size=15, monospace=False, fg=fg))
        if i % 3 == 0:
            # Redacted/masked token on screen (e.g. sk-proj-...a9f2) -> hard negative, already masked!
            masked = f"sk-proj-••••••••{random_git_sha(rng, 4)}"
            lines.append(_line_with_match(main_x + 340, ry, masked, [], max_w=540, font_size=15, monospace=True, fg=muted))
        else:
            sec, cat = factory.secret(rng.choice(("openai", "stripe", "webhook", "random_hyphen", "hex32")))
            lines.append(_line_with_match(main_x + 340, ry, sec, [(sec, cat)], max_w=max(420, main_w - 600), font_size=15, monospace=True, fg=fg))
        lines.append(_line_with_match(main_x + main_w - 220, ry, rng.choice(("2 mins ago", "Dec 19, 2026", "Never")), [], max_w=180, font_size=14, monospace=False, fg=muted))

    # Bottom card: Team & Payout Bank Info
    panels.append(DecorativePanel(main_x, 532, main_w, 420, card_bg, border=border))
    lines.append(_line_with_match(main_x + 28, 556, "Team & Payout Account", [], max_w=420, font_size=22, monospace=False, fg=fg))
    for i in range(3):
        p = factory.person()
        ry = 612 + i * 48
        lines.append(_line_with_match(main_x + 28, ry, p.full_name, [(p.full_name, "person_name")], max_w=260, font_size=15, monospace=False, fg=fg))
        lines.append(_line_with_match(main_x + 340, ry, p.email, [(p.email, "email")], max_w=420, font_size=15, monospace=False, fg=fg))
        lines.append(_line_with_match(main_x + main_w - 220, ry, rng.choice(("Owner", "Admin", "Developer")), [], max_w=160, font_size=14, monospace=False, fg=muted))

    owner = factory.person()
    lines.append(_line_with_match(main_x + 28, 792, f"Payout IBAN: {owner.iban}", [(owner.iban, "iban")], max_w=640, font_size=15, monospace=True, fg=fg))
    lines.append(_line_with_match(main_x + 28, 836, f"Routing: {owner.routing_num}   Account: {owner.account_num}", [
        (owner.routing_num, "bank_routing"),
        (owner.account_num, "bank_account"),
    ], max_w=680, font_size=15, monospace=True, fg=fg))
    lines.append(_line_with_match(main_x + 28, 880, f"Billing Address: {owner.street}, {owner.unit}, {owner.city_state_zip}", [
        (owner.street, "street_address"),
        (owner.unit, "address_unit"),
        (owner.city_state_zip, "city_address"),
    ], max_w=main_w - 56, font_size=15, monospace=False, fg=fg))
    return panels, lines


def _pick_labeled_secret(
    factory: IdentityFactory,
    rng: random.Random,
) -> tuple[str, str, str]:
    """Return (human_label, value, category) across all 12 core PII/secret categories."""
    person = factory.person()
    kind = rng.choice(
        (
            "email", "person_name", "phone", "street_address", "full_address",
            "password", "card", "bank", "ssn", "otp", "api_key",
            "access_token", "credential",
        )
    )
    if kind == "email":
        return rng.choice(("Email", "Email Address", "Contact Email")), person.email, "email"
    if kind == "person_name":
        return rng.choice(("Name", "Full Name", "Account Holder", "Customer")), person.full_name, "person_name"
    if kind == "phone":
        return rng.choice(("Phone", "Phone Number", "Mobile")), person.phone, "phone"
    if kind == "street_address":
        return rng.choice(("Address", "Street Address", "Billing Address")), f"{person.street}, {person.city_state_zip}", "street_address"
    if kind == "full_address":
        return rng.choice(("Shipping Address", "Address")), f"{person.street}, {person.unit}, {person.city_state_zip}", "street_address"
    if kind == "password":
        pw, _ = factory.secret("password")
        return rng.choice(("Password", "Admin Password", "Passphrase")), pw, "password"
    if kind == "card":
        return rng.choice(("Card", "Card Number", "Payment Card")), person.card_number, "card_number"
    if kind == "bank":
        if rng.random() < 0.5:
            return rng.choice(("Bank", "IBAN", "Payout IBAN")), person.iban, "iban"
        return rng.choice(("Bank", "Bank Account", "Routing / Account")), f"{person.routing_num} / {person.account_num}", "bank_account"
    if kind == "ssn":
        return rng.choice(("Government Id", "Government ID", "SSN", "Tax ID", "National ID")), person.ssn, "ssn"
    if kind == "otp":
        otp, _ = factory.secret("otp")
        return rng.choice(("OTP", "Verification Code", "2FA Code", "One-Time Code")), otp, "otp"
    if kind == "api_key":
        k, _ = factory.secret(rng.choice(("openai", "anthropic", "stripe", "google", "random_hyphen")))
        return rng.choice(("API Key", "Api Key", "Secret Key")), k, "api_key"
    if kind == "access_token":
        k, _ = factory.secret(rng.choice(("github", "slack", "jwt", "hex32")))
        return rng.choice(("Access Token", "Bearer Token", "Session Token")), k, "api_key"
    cred, _ = factory.secret("credential")
    return rng.choice(("Credential", "Service Credential", "Basic Auth")), cred, "credential"


def _gen_cli_agent_terminal(
    factory: IdentityFactory,
    rng: random.Random,
    width: int,
    height: int,
    theme: str,
) -> tuple[list[DecorativePanel], list[SyntheticLine]]:
    """Multi-pane CLI coding agent / multiplexer (sidebar + agent pane + right test pane).

    Covers stacked 2-line terminal labels (`Password\\n→ ...`, `Government Id\\n000-...`,
    `Card\\n→ 4242`), partial typing, fragmented values, AND clean agent control screens.
    """
    panels: list[DecorativePanel] = []
    lines: list[SyntheticLine] = []

    side_bg = (22, 24, 30) if theme == "dark" else (238, 240, 244)
    pane_bg = (16, 18, 22) if theme == "dark" else (252, 253, 255)
    tab_bg = (26, 29, 36) if theme == "dark" else (242, 244, 248)
    border = (48, 54, 66) if theme == "dark" else (210, 214, 222)
    fg = (224, 228, 236) if theme == "dark" else (28, 32, 40)
    muted = (138, 146, 160) if theme == "dark" else (112, 120, 134)

    side_w = rng.randint(230, 300)
    mid_w = int((width - side_w) * rng.uniform(0.45, 0.56))
    right_x = side_w + mid_w
    right_w = width - right_x

    panels.append(DecorativePanel(0, 0, side_w, height, side_bg, border=border))
    panels.append(DecorativePanel(side_w, 0, mid_w, height, pane_bg, border=border))
    panels.append(DecorativePanel(right_x, 0, right_w, height, pane_bg, border=border))
    panels.append(DecorativePanel(side_w, 0, width - side_w, 72, tab_bg, border=border))

    workspace = rng.choice(WORKSPACE_NAMES)
    agent = rng.choice(CLI_AGENT_HEADERS)
    mod = rng.choice(TEST_MODULES)
    tag = random_build_tag(rng)

    # Sidebar workspace list (clean single-word workspace names)
    lines.append(_line_with_match(18, 48, workspace, [], max_w=side_w - 36, font_size=16, monospace=False, fg=fg))
    lines.append(_line_with_match(18, 76, "/tmp", [], max_w=side_w - 36, font_size=14, monospace=True, fg=muted))
    for i, ws in enumerate(rng.sample(WORKSPACE_NAMES, 3)):
        lines.append(_line_with_match(18, 132 + i * 54, ws, [], max_w=side_w - 36, font_size=15, monospace=False, fg=muted))

    # Top tabs & agent header
    lines.append(_line_with_match(side_w + 20, 44, f"1  {rng.choice(('tmp', 'main', 'dev'))}", [], max_w=220, font_size=15, monospace=False, fg=fg))
    lines.append(_line_with_match(right_x + 20, 44, f"2  {mod}", [], max_w=240, font_size=15, monospace=False, fg=fg))
    lines.append(_line_with_match(side_w + 20, 96, f"{agent}   {workspace}   main", [], max_w=mid_w - 40, font_size=16, monospace=False, fg=fg))

    # Clean activity lines above the inspection block
    font_sz = rng.choice((15, 16, 18))
    step = round(font_sz * 1.9)
    y = 160 + rng.randint(0, 260)

    lines.append(_line_with_match(side_w + 24, y, f"• Inspecting {mod.replace('_', ' ')} sample", [], max_w=mid_w - 220, font_size=font_sz, monospace=True, fg=fg))
    lines.append(_line_with_match(side_w + mid_w - 210, y, tag, [], max_w=190, font_size=font_sz - 1, monospace=True, fg=muted))
    y += step + 12

    # 20% clean control, 80% labeled sensitive value (full, mid-typing partial, or fragmented!)
    is_clean = rng.random() < 0.20
    if is_clean:
        lines.append(_line_with_match(side_w + 28, y, f"Route: src/{mod}/routes.ts", [], max_w=mid_w - 60, font_size=font_sz, monospace=True, fg=fg))
        y += step
        lines.append(_line_with_match(side_w + 28, y, f"Tag: {random_build_tag(rng)}   {random_build_tag(rng)}", [], max_w=mid_w - 60, font_size=font_sz, monospace=True, fg=fg))
        y += step
    else:
        label, full_val, cat = _pick_labeled_secret(factory, rng)
        shown_label = f"{label} ↓" if rng.random() < 0.35 else label
        mode = rng.choices(("full", "partial", "fragment"), weights=(0.55, 0.30, 0.15), k=1)[0]
        prefix = rng.choice(("→ ", "", "  ", "> "))
        if mode == "full":
            shown = full_val
            lines.append(_line_with_match(side_w + 28, y, shown_label, [], max_w=mid_w - 60, font_size=font_sz, monospace=True, fg=muted))
            y += round(font_sz * 1.55)
            lines.append(_line_with_match(side_w + 28, y, f"{prefix}{shown}", [(shown, cat)], max_w=mid_w - 60, font_size=font_sz, monospace=True, fg=fg))
            y += step
        elif mode == "partial":
            # WebPII / live typing state: 1 to N-1 chars under sensitive label
            cut = rng.randint(1, max(1, min(len(full_val) - 1, 10)))
            part = full_val[:cut]
            lines.append(_line_with_match(side_w + 28, y, shown_label, [], max_w=mid_w - 60, font_size=font_sz, monospace=True, fg=muted))
            y += round(font_sz * 1.55)
            lines.append(_line_with_match(side_w + 28, y, f"{prefix}{part}", [(part, f"partial_{cat}")], max_w=mid_w - 60, font_size=font_sz, monospace=True, fg=fg))
            y += step
        else:
            # Fragmented across 2 lines (e.g. half on line 1, half on line 2)
            mid_pt = max(2, len(full_val) // 2)
            p1, p2 = full_val[:mid_pt], full_val[mid_pt:]
            lines.append(_line_with_match(side_w + 28, y, shown_label, [], max_w=mid_w - 60, font_size=font_sz, monospace=True, fg=muted))
            y += round(font_sz * 1.55)
            lines.append(_line_with_match(side_w + 28, y, f"{prefix}{p1}", [(p1, cat)], max_w=mid_w - 60, font_size=font_sz, monospace=True, fg=fg))
            y += round(font_sz * 1.55)
            lines.append(_line_with_match(side_w + 28, y, f"  {p2}", [(p2, cat)], max_w=mid_w - 60, font_size=font_sz, monospace=True, fg=fg))
            y += step

    lines.append(_line_with_match(side_w + 28, y + 6, "Source: fixtures/local.json", [], max_w=360, font_size=font_sz - 1, monospace=True, fg=muted))
    lines.append(_line_with_match(side_w + 420, y + 6, "read only", [], max_w=160, font_size=font_sz - 1, monospace=True, fg=muted))

    # Right pane: clean test suite output + git diff --stat bars + hash digests (heavy hard negatives!)
    lines.append(_line_with_match(right_x + 24, 96, f"$ pnpm test --filter {workspace.lower()}", [], max_w=right_w - 48, font_size=font_sz, monospace=True, fg=fg))
    ry = 148
    right_negatives = random_test_pass_lines(rng, 10) + random_git_diffstat_lines(rng, 5) + [
        f"sha256:{random_git_sha(rng, 10)}   {random_build_tag(rng)}",
        f"ok format {rng.randint(10, 60)} ms   {random_build_tag(rng)}",
    ]
    for tline in right_negatives[: min(24, (height - 200) // (step + 4))]:
        lines.append(_line_with_match(right_x + 24, ry, tline, [], max_w=right_w - 48, font_size=font_sz, monospace=True, fg=fg))
        ry += step + 4

    return panels, lines


def _gen_browser_workspace(
    factory: IdentityFactory,
    rng: random.Random,
    width: int,
    height: int,
    theme: str,
) -> tuple[list[DecorativePanel], list[SyntheticLine]]:
    """Browser dashboard / search / URL bar with large-font inputs (full, partial, or clean control)."""
    panels: list[DecorativePanel] = []
    lines: list[SyntheticLine] = []

    bar_bg = (30, 34, 42) if theme == "dark" else (242, 244, 248)
    side_bg = (22, 25, 32) if theme == "dark" else (246, 248, 251)
    card_bg = (26, 30, 38) if theme == "dark" else (255, 255, 255)
    input_bg = (16, 18, 24) if theme == "dark" else (248, 250, 253)
    border = (60, 66, 80) if theme == "dark" else (206, 212, 222)
    fg = (232, 236, 242) if theme == "dark" else (24, 28, 36)
    muted = (142, 150, 164) if theme == "dark" else (112, 120, 134)

    # Top browser address bar
    panels.append(DecorativePanel(0, 0, width, 64, bar_bg, border=border))
    side_w = rng.randint(240, 320)
    panels.append(DecorativePanel(0, 64, side_w, height - 64, side_bg, border=border))

    workspace = rng.choice(WORKSPACE_NAMES)
    lines.append(_line_with_match(40, 110, workspace, [], max_w=side_w - 60, font_size=24, monospace=False, fg=fg))
    for i, nav in enumerate(rng.sample(NAV_ITEMS, 5)):
        lines.append(_line_with_match(48, 190 + i * 76, nav, [], max_w=side_w - 60, font_size=22, monospace=False, fg=fg if i == 1 else muted))

    surface = rng.choices(("search", "url_bar", "single_form", "clean"), weights=(0.30, 0.25, 0.25, 0.20), k=1)[0]
    main_x = side_w + rng.randint(120, 380)
    main_w = min(1300, width - main_x - 80)
    main_y = rng.randint(220, 620)
    big_font = rng.choice((24, 28, 32, 36))

    if surface == "clean":
        url = f"http://127.0.0.1:{rng.choice((3000, 8042, 8080))}/{workspace.lower()}/overview"
        lines.append(_line_with_match(280, 18, url, [], max_w=1200, font_size=18, monospace=False, fg=muted))
        panels.append(DecorativePanel(main_x, main_y, main_w, 96, input_bg, border=border))
        clean_val = rng.choice((
            random_build_tag(rng),
            f"src/{rng.choice(TEST_MODULES)}/routes.ts",
            f"refund {random_build_tag(rng)}",
            f"{workspace} • {random_build_tag(rng)}",
        ))
        lines.append(_line_with_match(main_x + 24, main_y + 28, clean_val, [], max_w=main_w - 48, font_size=big_font, monospace=False, fg=fg))
        lines.append(_line_with_match(main_x, main_y - 44, "Filter releases or source paths", [], max_w=600, font_size=18, monospace=False, fg=muted))
        return panels, lines

    label, full_val, cat = _pick_labeled_secret(factory, rng)
    is_partial = rng.random() < 0.32
    shown = full_val[: rng.randint(2, max(2, min(len(full_val) - 1, 10)))] if is_partial else full_val
    eff_cat = f"partial_{cat}" if is_partial else cat

    if surface == "url_bar":
        # Sensitive value pasted/typed into browser URL query string (or centered URL preview box!)
        host = rng.choice(("https://example.org/?q=", "https://app.internal.dev/search?query=", "https://portal.cloud.io/lookup?v="))
        full_url = f"{host}{shown}"
        if rng.random() < 0.5:
            lines.append(_line_with_match(260, 16, full_url, [(shown, eff_cat)], max_w=width - 420, font_size=20, monospace=False, fg=fg))
        else:
            lines.append(_line_with_match(280, 18, "http://127.0.0.1:8080/workspace", [], max_w=800, font_size=18, monospace=False, fg=muted))
            panels.append(DecorativePanel(main_x, main_y, main_w, 96, input_bg, border=border))
            lines.append(_line_with_match(main_x + 20, main_y + 26, full_url, [(shown, eff_cat)], max_w=main_w - 40, font_size=big_font, monospace=False, fg=fg))
    elif surface == "search":
        lines.append(_line_with_match(280, 18, "http://127.0.0.1:8080/search", [], max_w=800, font_size=18, monospace=False, fg=muted))
        lines.append(_line_with_match(main_x, main_y - 46, rng.choice(("Search", "Quick Lookup", f"Search {label}")), [], max_w=460, font_size=20, monospace=False, fg=muted))
        panels.append(DecorativePanel(main_x, main_y, main_w, 96, input_bg, border=border))
        lines.append(_line_with_match(main_x + 24, main_y + 26, shown, [(shown, eff_cat)], max_w=main_w - 48, font_size=big_font, monospace=False, fg=fg))
        lines.append(_line_with_match(main_x, main_y + 124, f"Active release: {random_build_tag(rng)}   File: src/routes.ts", [], max_w=800, font_size=16, monospace=True, fg=muted))
    else:
        lines.append(_line_with_match(280, 18, "http://127.0.0.1:8080/access", [], max_w=800, font_size=18, monospace=False, fg=muted))
        panels.append(DecorativePanel(main_x - 32, main_y - 96, main_w + 64, 290, card_bg, border=border))
        lines.append(_line_with_match(main_x, main_y - 54, label, [], max_w=520, font_size=22, monospace=False, fg=fg))
        panels.append(DecorativePanel(main_x, main_y, main_w, 92, input_bg, border=border))
        lines.append(_line_with_match(main_x + 24, main_y + 24, shown, [(shown, eff_cat)], max_w=main_w - 48, font_size=big_font, monospace=False, fg=fg))
        lines.append(_line_with_match(main_x, main_y + 118, f"Workspace: {workspace}   Build: {random_build_tag(rng)}", [], max_w=680, font_size=16, monospace=False, fg=muted))

    return panels, lines


def _gen_tab_sidebar_leak(
    factory: IdentityFactory,
    rng: random.Random,
    width: int,
    height: int,
    theme: str,
) -> tuple[list[DecorativePanel], list[SyntheticLine]]:
    """Clean coding workspace where PII (human name, 6-digit OTP, email, etc.) appears in a tab or sidebar."""
    panels: list[DecorativePanel] = []
    lines: list[SyntheticLine] = []

    side_bg = (22, 24, 30) if theme == "dark" else (238, 240, 244)
    pane_bg = (16, 18, 22) if theme == "dark" else (252, 253, 255)
    tab_bg = (26, 29, 36) if theme == "dark" else (242, 244, 248)
    border = (48, 54, 66) if theme == "dark" else (210, 214, 222)
    fg = (224, 228, 236) if theme == "dark" else (28, 32, 40)
    muted = (138, 146, 160) if theme == "dark" else (112, 120, 134)

    side_w = 270
    mid_w = (width - side_w) // 2
    right_x = side_w + mid_w
    panels.append(DecorativePanel(0, 0, side_w, height, side_bg, border=border))
    panels.append(DecorativePanel(side_w, 0, mid_w, height, pane_bg, border=border))
    panels.append(DecorativePanel(right_x, 0, width - right_x, height, pane_bg, border=border))
    panels.append(DecorativePanel(side_w, 0, width - side_w, 72, tab_bg, border=border))

    person = factory.person()
    otp, _ = factory.secret("otp")
    api_key, _ = factory.secret(rng.choice(("openai", "github", "random_hyphen")))

    leak_kind = rng.choices(
        ("sidebar_name", "tab_name", "tab_otp", "tab_email", "sidebar_phone", "tab_secret"),
        weights=(0.35, 0.15, 0.15, 0.12, 0.12, 0.11),
        k=1,
    )[0]
    ws = rng.choice(WORKSPACE_NAMES)

    if leak_kind == "sidebar_name":
        lines.append(_line_with_match(18, 48, person.full_name, [(person.full_name, "person_name")], max_w=side_w - 30, font_size=16, monospace=False, fg=fg))
        lines.append(_line_with_match(side_w + 24, 46, "1  tmp", [], max_w=160, font_size=15, monospace=False, fg=fg))
    elif leak_kind == "tab_name":
        lines.append(_line_with_match(18, 48, ws, [], max_w=side_w - 30, font_size=16, monospace=False, fg=fg))
        lines.append(_line_with_match(side_w + 24, 46, person.full_name, [(person.full_name, "person_name")], max_w=260, font_size=15, monospace=False, fg=fg))
    elif leak_kind == "tab_otp":
        lines.append(_line_with_match(18, 48, ws, [], max_w=side_w - 30, font_size=16, monospace=False, fg=fg))
        lines.append(_line_with_match(side_w + 24, 46, otp, [(otp, "otp")], max_w=180, font_size=15, monospace=False, fg=fg))
    elif leak_kind == "tab_email":
        lines.append(_line_with_match(18, 48, ws, [], max_w=side_w - 30, font_size=16, monospace=False, fg=fg))
        lines.append(_line_with_match(side_w + 24, 46, person.email, [(person.email, "email")], max_w=360, font_size=15, monospace=False, fg=fg))
    elif leak_kind == "sidebar_phone":
        lines.append(_line_with_match(18, 48, person.phone, [(person.phone, "phone")], max_w=side_w - 30, font_size=15, monospace=False, fg=fg))
        lines.append(_line_with_match(side_w + 24, 46, "1  main", [], max_w=160, font_size=15, monospace=False, fg=fg))
    else:
        lines.append(_line_with_match(18, 48, ws, [], max_w=side_w - 30, font_size=16, monospace=False, fg=fg))
        lines.append(_line_with_match(side_w + 24, 46, api_key, [(api_key, "api_key")], max_w=420, font_size=15, monospace=True, fg=fg))

    lines.append(_line_with_match(18, 76, "/tmp", [], max_w=side_w - 30, font_size=14, monospace=True, fg=muted))
    lines.append(_line_with_match(side_w + 24, 96, f"{rng.choice(CLI_AGENT_HEADERS)}   {ws}   main", [], max_w=mid_w - 48, font_size=16, monospace=False, fg=fg))

    # Clean code & tests fill the rest of both panes
    y = 148
    for ln in pick_code_lines(rng, 22):
        if ln.strip():
            lines.append(_line_with_match(side_w + 24, y, ln, [], max_w=mid_w - 48, font_size=15, monospace=True, fg=fg))
        y += 30
    ry = 148
    for ln in random_test_pass_lines(rng, 22):
        lines.append(_line_with_match(right_x + 24, ry, ln, [], max_w=width - right_x - 48, font_size=15, monospace=True, fg=fg))
        ry += 30

    return panels, lines


def _gen_clean_coding(
    rng: random.Random,
    width: int,
    height: int,
    theme: str,
) -> tuple[list[DecorativePanel], list[SyntheticLine]]:
    """100% hard-negative coding & dashboard screen with ZERO sensitive spans."""
    panels: list[DecorativePanel] = []
    lines: list[SyntheticLine] = []
    _add_macos_menubar(lines, panels, width, theme, rng)

    extra_right = [
        (f"$ git rev-parse HEAD -> {random_git_sha(rng, 40)}", []),
        (f"request_id={random_uuid(rng)} status=200 latency=11.2ms", []),
        (f"{random_build_tag(rng)}   {random_build_tag(rng)}   sha256:{random_git_sha(rng, 10)}", []),
        *[(d, []) for d in random_git_diffstat_lines(rng, 3)],
        ("Source: fixtures/local.json   read only   src/routes.ts", []),
        ("CaptureCoordinator -> AppModel -> ScreenRedactor (2560x1440 @ 30fps)", []),
        ("Placeholder config: OPENAI_API_KEY=${OPENAI_API_KEY} DB_PASS=<set-in-env>", []),
    ]
    _add_split_ide_base(lines, panels, width, height, theme, rng, right_extra=extra_right)

    # Optionally overlay a colorful photo/diagram card on bottom-right as visual distractor
    if rng.random() < 0.5:
        panels.append(DecorativePanel(width - 420, height - 340, 360, 260, (148, 72, 162), kind="photo_distractor"))
        # Drop any text occluded by the image panel
        px0, py0, px1, py1 = width - 420, height - 340, width - 60, height - 80
        lines = [ln for ln in lines if not (ln.x + ln.w > px0 and ln.x < px1 and ln.y + ln.h > py0 and ln.y < py1)]
    return panels, lines


LAYOUT_WEIGHTS = (
    ("cli_agent_terminal", 0.20),
    ("browser_workspace", 0.20),
    ("split_ide_terminal", 0.12),
    ("maccy_clipboard", 0.12),
    ("web_form", 0.10),
    ("tab_sidebar_leak", 0.12),
    ("chat_notification", 0.04),
    ("secrets_dashboard", 0.04),
    ("clean_coding", 0.06),
)


def generate_screen(
    screen_id: str,
    split: str,
    factory: IdentityFactory,
    rng: random.Random,
    *,
    layout: str | None = None,
    apply_ocr_noise: bool = True,
) -> SyntheticScreen:
    """Generate one complete labeled synthetic desktop screen."""
    width, height = rng.choices(((2560, 1440), (1920, 1080)), weights=(0.75, 0.25), k=1)[0]
    theme = rng.choices(("dark", "light"), weights=(0.55, 0.45), k=1)[0]
    bg_color = (12, 14, 18) if theme == "dark" else (244, 245, 248)

    if layout is None:
        names, weights = zip(*LAYOUT_WEIGHTS, strict=True)
        layout = rng.choices(names, weights=weights, k=1)[0]

    if layout == "cli_agent_terminal":
        panels, lines = _gen_cli_agent_terminal(factory, rng, width, height, theme)
    elif layout == "browser_workspace":
        panels, lines = _gen_browser_workspace(factory, rng, width, height, theme)
    elif layout == "tab_sidebar_leak":
        panels, lines = _gen_tab_sidebar_leak(factory, rng, width, height, theme)
    elif layout == "split_ide_terminal":
        panels, lines = _gen_split_ide_terminal(factory, rng, width, height, theme)
    elif layout == "maccy_clipboard":
        panels, lines = _gen_maccy_clipboard(factory, rng, width, height, theme)
    elif layout == "web_form":
        panels, lines = _gen_web_form(factory, rng, width, height, theme)
    elif layout == "chat_notification":
        panels, lines = _gen_chat_notification(factory, rng, width, height, theme)
    elif layout == "secrets_dashboard":
        panels, lines = _gen_secrets_dashboard(factory, rng, width, height, theme)
    elif layout == "clean_coding":
        panels, lines = _gen_clean_coding(rng, width, height, theme)
    else:
        raise ValueError(f"Unknown layout: {layout}")

    if apply_ocr_noise:
        noisy_lines: list[SyntheticLine] = []
        for ln in lines:
            raw_spans = [(s.start, s.end, s.category) for s in ln.spans]
            ntxt, nspans = perturb_line_and_spans(ln.text, raw_spans, rng)
            nx, ny, nw, nh = jitter_bbox(ln.x, ln.y, ln.w, ln.h, width, height, rng)
            noisy_lines.append(
                SyntheticLine(
                    nx, ny, nw, nh, ntxt,
                    [LabeledSpan(s, e, c) for s, e, c in nspans],
                    fg=ln.fg, bg=ln.bg, font_size=ln.font_size, monospace=ln.monospace,
                )
            )
        lines = noisy_lines

    # Keep only valid in-bounds non-empty lines
    lines = [ln for ln in lines if ln.text.strip() and ln.w >= 4 and ln.h >= 6]
    return SyntheticScreen(
        screen_id=screen_id,
        split=split,
        layout=layout,
        width=width,
        height=height,
        theme=theme,
        bg_color=bg_color,
        panels=panels,
        lines=lines,
    )
