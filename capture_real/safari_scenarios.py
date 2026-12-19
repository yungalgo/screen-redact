"""Real `Safari` scenario server & AppleScript driver on Odyssey G5 (2560x1440).

Strict 50/50 balance:
  - 50% CLEAN (`injected=[]`):
      * Real public websites loaded live in Safari (GitHub, HuggingFace, HN, MDN, Python docs,
        Wikipedia) scrolled to multiple offsets with multiple tabs open.
      * Clean empty account/billing forms (so labels like "Billing Email", "Street Address",
        "API Key" get explicitly labeled 0 when empty!) + media/artwork-heavy clean pages.
  - 50% MIXED (`injected=[...]`):
      * Realistic local web apps rendered in real WebKit Safari (Cloud API Keys dashboard,
        Account/Billing & Shipping form — filled & mid-typing, Support/Inbox webmail thread,
        PR Diff with accidental leaked .env, Media page with corner account email toast,
        plus real Safari URL query-string & tab-title secrets).
"""

from __future__ import annotations

import html
import http.server
import random
import threading
import time
from typing import Self
from urllib.parse import quote

from datagen.identities import IdentityPool

from .common import (
    CLEAN_PROSE_SNIPPETS,
    HARMLESS_ENV_LINES,
    CaptureManifestEntry,
    ManifestWriter,
    capture_main_display,
    make_secret_bundle,
    random_build_tag,
    random_git_sha,
    run_applescript,
)

PUBLIC_CLEAN_URLS: tuple[tuple[str, str], ...] = (
    ("github_repo", "https://github.com/yungalgo/screen-redact"),
    ("huggingface", "https://huggingface.co/jhu-clsp/ettin-encoder-32m"),
    ("hackernews", "https://news.ycombinator.com/"),
    ("python_docs", "https://docs.python.org/3/library/re.html"),
    ("python_docs_mid", "https://docs.python.org/3/library/re.html#module-contents"),
    ("wikipedia_ocr", "https://en.wikipedia.org/wiki/Optical_character_recognition"),
    ("wikipedia_ocr_mid", "https://en.wikipedia.org/wiki/Optical_character_recognition#Techniques"),
    ("mdn_canvas", "https://developer.mozilla.org/en-US/docs/Web/API/Canvas_API"),
    ("mdn_fetch", "https://developer.mozilla.org/en-US/docs/Web/API/Fetch_API/Using_Fetch"),
    ("github_trending", "https://github.com/explore"),
)


def render_safari_page(
    page_kind: str,
    pool: IdentityPool,
    rng: random.Random,
    *,
    mode: str,  # "clean" | "mixed"
    dark: bool = True,
) -> tuple[str, str, str, list[dict[str, str]], list[str]]:
    """Return `(html_body, tab_title, url_query, injected_secrets, clean_anchors)`."""
    bg = "#0d1117" if dark else "#f8fafc"
    card = "#161b22" if dark else "#ffffff"
    fg = "#e6edf3" if dark else "#0f172a"
    muted = "#8b949e" if dark else "#64748b"
    border = "#30363d" if dark else "#e2e8f0"
    accent = "#388bfd" if dark else "#2563eb"

    bundle = make_secret_bundle(pool, rng)
    injected: list[dict[str, str]] = []
    anchors: list[str] = [random_build_tag(rng)]
    tab_title = "Workspace Dashboard"
    url_query = f"view={page_kind}&v={rng.randint(100, 999)}"

    def add(text: str, cat: str):
        injected.append({"text": text, "category": cat})

    esc = html.escape
    body = ""

    if page_kind == "empty_or_filled_form":
        tab_title = "Billing & Account Settings"
        if mode == "clean":
            # 100% empty form: teaches Ettin that field labels & placeholders are 0!
            body = f"""
            <div class="card">
              <h1>Account &amp; Billing Settings</h1>
              <p class="muted">Update your contact, billing address, and API credentials below.</p>
              <div class="grid2">
                <div class="field"><label>Full Name</label><div class="inp muted">Enter your full name</div></div>
                <div class="field"><label>Account Billing Email</label><div class="inp muted">Enter your email address</div></div>
                <div class="field"><label>Phone Number</label><div class="inp muted">(000) 000-0000</div></div>
                <div class="field"><label>Street Address</label><div class="inp muted">Enter street address</div></div>
                <div class="field"><label>Apartment / Suite</label><div class="inp muted">Apt, Suite, Unit (optional)</div></div>
                <div class="field"><label>Payment Card Number</label><div class="inp muted">0000 0000 0000 0000</div></div>
                <div class="field"><label>Webhook Signing Secret</label><div class="inp muted">Paste whsec_ token here</div></div>
                <div class="field"><label>Environment Mode</label><div class="inp">staging (PORT=8080)</div></div>
              </div>
              <div class="row-btns"><span class="btn">Save Changes</span><span class="muted">Last updated: Sat Dec 19 4:15 PM · {esc(anchors[0])}</span></div>
            </div>
            """
            anchors.extend(["Account Billing Email", "Street Address"])
        else:
            name, _ = bundle["person_name"]
            em, _ = bundle["email"]
            ph, _ = bundle["phone"]
            st, _ = bundle["street"]
            unit, _ = bundle["unit"]
            full_addr, _ = bundle["full_address"]
            card, _ = bundle["card"]
            stripe_k, _ = bundle["stripe"]
            # Mid-typing on 30% of mixed forms!
            is_typing = rng.random() < 0.30
            em_disp = pool.partial_prefix(em) + "|" if is_typing and len(em) > 6 else em
            em_gt = em_disp.rstrip("|")
            add(em_gt, "email")
            add(ph, "phone_number")
            add(full_addr, "street_address")
            add(unit, "street_address")
            add(card, "credit_debit_card")
            add(stripe_k, "api_key")
            if rng.random() < 0.4:
                tab_title = f"Billing - {em}"
            body = f"""
            <div class="card">
              <h1>Account &amp; Billing Settings</h1>
              <p class="muted">Signed in as {esc(name)} · Workspace release {esc(anchors[0])}</p>
              <div class="grid2">
                <div class="field"><label>Full Name</label><div class="inp">{esc(name)}</div></div>
                <div class="field"><label>Account Billing Email</label><div class="inp active">{esc(em_disp)}</div></div>
                <div class="field"><label>Phone Number</label><div class="inp">{esc(ph)}</div></div>
                <div class="field"><label>Street Address</label><div class="inp">{esc(full_addr)}</div></div>
                <div class="field"><label>Apartment / Suite</label><div class="inp">{esc(unit)}</div></div>
                <div class="field"><label>Payment Card Number</label><div class="inp">{esc(card)}</div></div>
                <div class="field"><label>Stripe Secret Key</label><div class="inp mono">{esc(stripe_k)}</div></div>
                <div class="field"><label>Local Dev Endpoint</label><div class="inp mono">http://127.0.0.1:8765/health</div></div>
              </div>
              <div class="muted" style="margin-top:18px;">Primary street line: {esc(st)}</div>
            </div>
            """
            add(st, "street_address")

    elif page_kind == "cloud_console":
        tab_title = "Cloud Console — Environment & API Keys"
        sha = random_git_sha(rng, 32)
        if mode == "clean":
            rows = "".join(
                f"<tr><td class='mono'>{esc(kv.split('=')[0])}</td><td class='mono'>{esc(kv.split('=')[1])}</td><td class='muted'>Production</td></tr>"
                for kv in HARMLESS_ENV_LINES[:8]
            )
            body = f"""
            <div class="card">
              <h1>Project Settings · Environment Variables</h1>
              <p class="muted">Deployment sha256:{sha} · Render 2560x1440 @ 30fps · {esc(anchors[0])}</p>
              <table><thead><tr><th>Key</th><th>Value</th><th>Scope</th></tr></thead><tbody>{rows}</tbody></table>
            </div>
            """
            anchors.append("LOG_LEVEL")
        else:
            oai, _ = bundle["openai"]
            anth, _ = bundle["anthropic"]
            gh, _ = bundle["github"]
            db, _ = bundle["db_uri"]
            ip, _ = bundle["public_ip"]
            hex32, _ = bundle["hex32"]
            add(oai, "api_key")
            add(anth, "api_key")
            add(gh, "api_key")
            add(db, "db_uri")
            add(ip, "ipv4")
            add(hex32, "hex_secret")
            if rng.random() < 0.35:
                url_query = f"channel={quote(hex32)}&env=prod"
            rows = f"""
              <tr><td class="mono">APP_ENV</td><td class="mono">staging</td><td class="muted">All</td></tr>
              <tr><td class="mono">PORT</td><td class="mono">8080</td><td class="muted">All</td></tr>
              <tr><td class="mono">OPENAI_API_KEY</td><td class="mono">{esc(oai)}</td><td class="muted">Production</td></tr>
              <tr><td class="mono">ANTHROPIC_API_KEY</td><td class="mono">{esc(anth)}</td><td class="muted">Production</td></tr>
              <tr><td class="mono">GITHUB_TOKEN</td><td class="mono">{esc(gh)}</td><td class="muted">CI</td></tr>
              <tr><td class="mono">DATABASE_URL</td><td class="mono">{esc(db)}</td><td class="muted">Production</td></tr>
              <tr><td class="mono">CHANNEL_ID</td><td class="mono">{esc(hex32)}</td><td class="muted">Local</td></tr>
              <tr><td class="mono">DEPLOY_HOST</td><td class="mono">{esc(ip)}</td><td class="muted">SSH</td></tr>
            """
            body = f"""
            <div class="card">
              <h1>Project Settings · Environment Variables</h1>
              <p class="muted">Deployment sha256:{sha} · {esc(anchors[0])} · Local http://127.0.0.1:3000</p>
              <table><thead><tr><th>Key</th><th>Value</th><th>Scope</th></tr></thead><tbody>{rows}</tbody></table>
            </div>
            """

    elif page_kind == "inbox_support":
        tab_title = "Support Thread — Deployment Review"
        name, _ = bundle["person_name"]
        if mode == "clean":
            msgs = "".join(f"<div class='msg'><div class='muted'>{esc(name)} · 3:49 PM</div><p>{esc(p)}</p></div>" for p in rng.sample(CLEAN_PROSE_SNIPPETS, k=5))
            body = f"<div class='card'><h1>Team Messages</h1>{msgs}</div>"
        else:
            em, _ = bundle["email"]
            ph, _ = bundle["phone"]
            addr, _ = bundle["full_address"]
            otp, _ = bundle["otp"]
            pw, _ = bundle["password"]
            add(em, "email")
            add(ph, "phone_number")
            add(addr, "street_address")
            add(otp, "otp")
            add(pw, "password")
            tab_title = f"Inbox (2) - {em}"
            body = f"""
            <div class="card">
              <h1>Inbox · Support &amp; Shipping Thread</h1>
              <div class="msg">
                <div class="muted">From: {esc(name)} &lt;{esc(em)}&gt; · Today at 4:12 PM</div>
                <p>Hey! Please send the replacement unit to {esc(addr)}. My direct phone is {esc(ph)}.</p>
              </div>
              <div class="msg">
                <div class="muted">Security Notice · Today at 4:15 PM</div>
                <p>Your one-time verification code is <strong>{esc(otp)}</strong>. Temporary login passphrase: <span class="mono">{esc(pw)}</span></p>
              </div>
              <div class="msg">
                <div class="muted">CI Bot · Today at 4:16 PM</div>
                <p>All 37 unit tests passed in 2.28s on commit {random_git_sha(rng, 10)}. Status: READY ({esc(anchors[0])}).</p>
              </div>
            </div>
            """

    else:  # media_and_cards (tests image/graphic FP resistance + optional corner PII toast!)
        tab_title = "Design Gallery & Release Assets"
        svgs = []
        for k in range(6):
            hue = (k * 57 + rng.randint(0, 40)) % 360
            svgs.append(
                f"""<div class="art-card">
                <svg viewBox="0 0 360 220" width="100%" height="220">
                  <defs><linearGradient id="g{k}" x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0%" stop-color="hsl({hue},70%,32%)"/>
                    <stop offset="100%" stop-color="hsl({(hue+90)%360},70%,22%)"/>
                  </linearGradient></defs>
                  <rect width="360" height="220" fill="url(#g{k})" rx="10"/>
                  <circle cx="{70+k*30}" cy="{90+k*10}" r="54" fill="rgba(255,255,255,0.22)"/>
                  <circle cx="{210-k*12}" cy="{130-k*8}" r="42" fill="rgba(255,220,120,0.30)"/>
                  <line x1="20" y1="20" x2="340" y2="200" stroke="rgba(255,255,255,0.35)" stroke-width="3"/>
                  <line x1="60" y1="200" x2="310" y2="30" stroke="rgba(255,255,255,0.25)" stroke-width="2"/>
                </svg>
                <div class="muted" style="margin-top:8px;">Asset #{k+1} · 2560x1440 @ 30fps · {esc(anchors[0])}</div>
                </div>"""
            )
        toast = ""
        if mode == "mixed":
            em, _ = bundle["email"]
            ip, _ = bundle["public_ip"]
            add(em, "email")
            add(ip, "ipv4")
            toast = f"<div class='toast'>Signed in: {esc(em)} · Session IP {esc(ip)}</div>"
        body = f"""
        <div class="card">
          <h1>Media &amp; Visual Component Preview</h1>
          <p class="muted">Zero false positives allowed over graphics, gradients, or metrics.</p>
          <div class="grid3">{"".join(svgs)}</div>
          {toast}
        </div>
        """

    doc = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>{esc(tab_title)}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 42px 56px; background: {bg}; color: {fg}; font-family: -apple-system, BlinkMacSystemFont, sans-serif; font-size: 19px; line-height: 1.5; }}
  .card {{ max-width: 1920px; margin: 0 auto; background: {card}; border: 1px solid {border}; border-radius: 14px; padding: 34px 40px; }}
  h1 {{ margin: 0 0 10px 0; font-size: 28px; }}
  .muted {{ color: {muted}; font-size: 17px; }}
  .mono {{ font-family: "SF Mono", Menlo, monospace; font-size: 17px; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 22px; margin-top: 24px; }}
  .grid3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 24px; margin-top: 24px; }}
  .field label {{ display: block; font-size: 16px; color: {muted}; margin-bottom: 6px; font-weight: 600; }}
  .inp {{ background: {bg}; border: 1px solid {border}; border-radius: 8px; padding: 12px 14px; min-height: 48px; }}
  .inp.active {{ border: 2px solid {accent}; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 22px; }}
  th, td {{ text-align: left; padding: 12px 14px; border-bottom: 1px solid {border}; }}
  .msg {{ padding: 18px 20px; border: 1px solid {border}; border-radius: 10px; margin-top: 16px; background: {bg}; }}
  .btn {{ display: inline-block; background: {accent}; color: #fff; padding: 10px 20px; border-radius: 8px; font-weight: 600; margin-right: 18px; }}
  .row-btns {{ margin-top: 26px; display: flex; align-items: center; }}
  .art-card {{ background: {bg}; border: 1px solid {border}; border-radius: 12px; padding: 14px; }}
  .toast {{ position: fixed; top: 24px; right: 28px; background: #1f2937; color: #f9fafb; border: 1px solid #4b5563; border-radius: 10px; padding: 12px 18px; font-size: 17px; }}
</style></head><body>{body}</body></html>"""
    return doc, tab_title, url_query, injected, anchors


class _LocalSafariServer:
    """Serves dynamically generated synthetic web pages to real Safari on 127.0.0.1."""

    def __init__(self):
        self.pages: dict[str, bytes] = {}
        self.server: http.server.ThreadingHTTPServer | None = None
        self.port: int = 0
        self._thread: threading.Thread | None = None

    def set_page(self, path: str, html_text: str):
        self.pages[path] = html_text.encode("utf-8")

    def __enter__(self) -> Self:
        pages = self.pages

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                key = self.path.split("?")[0]
                body = pages.get(key, b"<html><body>ready</body></html>")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()


class SafariWindowSession:
    """Opens ONE dedicated real Safari window on Odyssey G5 and closes ONLY that window on exit."""

    def __init__(self):
        self.win_id: str | None = None

    def __enter__(self) -> Self:
        self.win_id = run_applescript(
            'tell application "Safari"\n'
            '  activate\n'
            '  make new document with properties {URL:"about:blank"}\n'
            '  set w to front window\n'
            '  set bounds of w to {0, 25, 2560, 1440}\n'
            '  return id of w\n'
            'end tell'
        )
        time.sleep(0.5)
        return self

    def navigate(self, url: str, *, wait_sec: float = 0.7):
        if not self.win_id:
            return
        safe_url = url.replace('"', '\\"')
        run_applescript(
            f'tell application "Safari"\n'
            f'  activate\n'
            f'  set index of window id {self.win_id} to 1\n'
            f'  set bounds of window id {self.win_id} to {{0, 25, 2560, 1440}}\n'
            f'  set URL of current tab of window id {self.win_id} to "{safe_url}"\n'
            f'end tell'
        )
        time.sleep(wait_sec)

    def open_background_tab(self, url: str):
        if not self.win_id:
            return
        safe_url = url.replace('"', '\\"')
        run_applescript(
            f'tell application "Safari"\n'
            f'  tell window id {self.win_id}\n'
            f'    make new tab with properties {{URL:"{safe_url}"}}\n'
            f'  end tell\n'
            f'end tell'
        )

    def __exit__(self, *_):
        if self.win_id:
            run_applescript(
                f'tell application "Safari"\n'
                f'  try\n'
                f'    close window id {self.win_id}\n'
                f'  end try\n'
                f'end tell'
            )


def capture_safari_batch(
    writer: ManifestWriter,
    pool: IdentityPool,
    rng: random.Random,
    *,
    split: str,
    count: int = 100,
    include_public_web: bool = True,
    dry_run: bool = False,
) -> list[CaptureManifestEntry]:
    """Capture `count` real 2560x1440 Safari screenshots (50% clean, 50% mixed)."""
    entries: list[CaptureManifestEntry] = []
    local_kinds = ("empty_or_filled_form", "cloud_console", "inbox_support", "media_and_cards")

    if dry_run:
        for i in range(count):
            mode = "clean" if (i % 2 == 0) else "mixed"
            kind = local_kinds[i % len(local_kinds)]
            _h, _t, _q, inj, anc = render_safari_page(kind, pool, rng, mode=mode, dark=(i % 3 != 0))
            _, rel = writer.next_image_path("safari", split, kind)
            entries.append(CaptureManifestEntry(rel, "safari", kind, split, mode, inj, anc))
        return entries

    n_public = min(len(PUBLIC_CLEAN_URLS) * 2, count // 4) if include_public_web else 0
    n_local = count - n_public

    with _LocalSafariServer() as srv, SafariWindowSession() as safari:
        # 1. Real public websites (100% clean hard negatives with real multi-tab Safari chrome!)
        for idx in range(n_public):
            sub_name, pub_url = PUBLIC_CLEAN_URLS[idx % len(PUBLIC_CLEAN_URLS)]
            safari.navigate(pub_url, wait_sec=2.0)
            img_path, rel = writer.next_image_path("safari", split, f"public_{sub_name}")
            capture_main_display(img_path, settle_sec=0.4)
            entry = CaptureManifestEntry(
                image=rel,
                app="safari",
                subapp=f"public_{sub_name}",
                split=split,
                mode="clean",
                injected=[],
                clean_anchors=[],
                meta={"url": pub_url},
            )
            writer.record(entry)
            entries.append(entry)

        # 2. Local realistic web apps rendered in real Safari (mix of clean + synthetic PII)
        for i in range(n_local):
            # Maintain overall ~50% clean across public + local combined
            mode = "clean" if (i % 3 == 0) else "mixed"
            kind = local_kinds[i % len(local_kinds)]
            dark = (i % 3 != 0)
            doc, title, query, inj, anc = render_safari_page(kind, pool, rng, mode=mode, dark=dark)
            route = f"/scene_{i}.html"
            srv.set_page(route, doc)
            safari.navigate(f"http://127.0.0.1:{srv.port}{route}?{query}", wait_sec=0.55)
            img_path, rel = writer.next_image_path("safari", split, kind)
            capture_main_display(img_path, settle_sec=0.25)
            entry = CaptureManifestEntry(
                image=rel,
                app="safari",
                subapp=kind,
                split=split,
                mode=mode,
                injected=inj,
                clean_anchors=anc,
                meta={"dark": dark, "title": title},
            )
            writer.record(entry)
            entries.append(entry)

    return entries
