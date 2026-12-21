"""Real `Safari` scenario server & AppleScript driver on 2560x1440 display."""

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

PUBLIC_CLEAN_URLS = (
    ("github_repo", "https://github.com/yungalgo/screen-redact"),
    ("huggingface", "https://huggingface.co/jhu-clsp/ettin-encoder-32m"),
    ("hackernews", "https://news.ycombinator.com/"),
    ("python_docs", "https://docs.python.org/3/library/re.html"),
    ("wikipedia_ocr", "https://en.wikipedia.org/wiki/Optical_character_recognition"),
    ("mdn_canvas", "https://developer.mozilla.org/en-US/docs/Web/API/Canvas_API"),
)


def render_safari_page(page_kind: str, pool: IdentityPool, rng: random.Random, *, mode: str, dark: bool = True) -> tuple[str, str, str, list[dict[str, str]], list[str]]:
    bg, card, fg, muted, border, accent = ("#0d1117", "#161b22", "#e6edf3", "#8b949e", "#30363d", "#388bfd") if dark else ("#f8fafc", "#ffffff", "#0f172a", "#64748b", "#e2e8f0", "#2563eb")
    b, inj, anc, esc = make_secret_bundle(pool, rng), [], [random_build_tag(rng)], html.escape
    title, query = "Workspace Dashboard", f"view={page_kind}&v={rng.randint(100, 999)}"
    add = lambda t, c: inj.append({"text": t, "category": c})

    if page_kind == "empty_or_filled_form":
        title = "Billing & Account Settings"
        if mode == "clean":
            fields = [("Full Name", "Enter your full name"), ("Account Billing Email", "Enter your email address"), ("Phone Number", "(000) 000-0000"), ("Street Address", "Enter street address"), ("Apartment / Suite", "Apt, Suite, Unit"), ("Payment Card Number", "0000 0000 0000 0000"), ("Webhook Secret", "Paste whsec_ token"), ("Environment", "staging (PORT=8080)")]
            grid = "".join(f"<div class='field'><label>{lbl}</label><div class='inp muted'>{val}</div></div>" for lbl, val in fields)
            body = f"<div class='card'><h1>Account &amp; Billing Settings</h1><div class='grid2'>{grid}</div><div class='muted' style='margin-top:18px'>Sat Dec 19 4:15 PM · {esc(anc[0])}</div></div>"
            anc.extend(["Account Billing Email", "Street Address"])
        else:
            em = b["email"][0]
            em_disp = (pool.partial_prefix(em) + "|") if (rng.random() < 0.30 and len(em) > 6) else em
            add(em_disp.rstrip("|"), "email")
            for k in ("phone", "full_address", "unit", "card", "stripe", "street"):
                add(*b[k])
            if rng.random() < 0.4:
                title = f"Billing - {em}"
            fields = [("Full Name", b["person_name"][0], ""), ("Account Billing Email", em_disp, " active"), ("Phone Number", b["phone"][0], ""), ("Street Address", b["full_address"][0], ""), ("Apartment / Suite", b["unit"][0], ""), ("Payment Card Number", b["card"][0], ""), ("Stripe Secret Key", b["stripe"][0], " mono"), ("Local Endpoint", "http://127.0.0.1:8765/health", " mono")]
            grid = "".join(f"<div class='field'><label>{lbl}</label><div class='inp{cls}'>{esc(v)}</div></div>" for lbl, v, cls in fields)
            body = f"<div class='card'><h1>Account &amp; Billing Settings</h1><div class='grid2'>{grid}</div><div class='muted' style='margin-top:18px'>Primary street: {esc(b['street'][0])}</div></div>"
    elif page_kind == "cloud_console":
        title, sha = "Cloud Console — Environment & API Keys", random_git_sha(rng, 32)
        if mode == "clean":
            rows = "".join(f"<tr><td class='mono'>{esc(kv.split('=')[0])}</td><td class='mono'>{esc(kv.split('=')[1])}</td><td class='muted'>Prod</td></tr>" for kv in HARMLESS_ENV_LINES[:8])
            anc.append("LOG_LEVEL")
        else:
            for k in ("openai", "anthropic", "github", "db_uri", "public_ip", "hex32"):
                add(*b[k])
            if rng.random() < 0.35:
                query = f"channel={quote(b['hex32'][0])}&env=prod"
            kvs = [("APP_ENV", "staging"), ("PORT", "8080"), ("OPENAI_API_KEY", b["openai"][0]), ("ANTHROPIC_API_KEY", b["anthropic"][0]), ("GITHUB_TOKEN", b["github"][0]), ("DATABASE_URL", b["db_uri"][0]), ("CHANNEL_ID", b["hex32"][0]), ("DEPLOY_HOST", b["public_ip"][0])]
            rows = "".join(f"<tr><td class='mono'>{k}</td><td class='mono'>{esc(v)}</td><td class='muted'>Prod</td></tr>" for k, v in kvs)
        body = f"<div class='card'><h1>Project Settings · Environment Variables</h1><p class='muted'>sha256:{sha} · {esc(anc[0])}</p><table><thead><tr><th>Key</th><th>Value</th><th>Scope</th></tr></thead><tbody>{rows}</tbody></table></div>"
    elif page_kind == "inbox_support":
        title, name = "Support Thread", b["person_name"][0]
        if mode == "clean":
            msgs = "".join(f"<div class='msg'><div class='muted'>{esc(name)} · 3:49 PM</div><p>{esc(p)}</p></div>" for p in rng.sample(CLEAN_PROSE_SNIPPETS, k=5))
            body = f"<div class='card'><h1>Team Messages</h1>{msgs}</div>"
        else:
            for k in ("email", "phone", "full_address", "otp", "password"):
                add(*b[k])
            title = f"Inbox (2) - {b['email'][0]}"
            body = f"<div class='card'><h1>Inbox · Support Thread</h1><div class='msg'><div class='muted'>From: {esc(name)} &lt;{esc(b['email'][0])}&gt;</div><p>Ship to {esc(b['full_address'][0])}. Phone: {esc(b['phone'][0])}.</p></div><div class='msg'><p>OTP: <strong>{esc(b['otp'][0])}</strong> · Passphrase: <span class='mono'>{esc(b['password'][0])}</span></p></div></div>"
    else:
        title = "Design Gallery"
        svgs = "".join(f"<div class='art-card'><svg viewBox='0 0 360 220' width='100%' height='220'><rect width='360' height='220' fill='hsl({(k*57)%360},65%,28%)' rx='10'/><circle cx='{70+k*30}' cy='100' r='50' fill='rgba(255,255,255,0.22)'/></svg><div class='muted'>Asset #{k+1} · {esc(anc[0])}</div></div>" for k in range(6))
        toast = ""
        if mode == "mixed":
            add(*b["email"])
            add(*b["public_ip"])
            toast = f"<div class='toast'>Signed in: {esc(b['email'][0])} · IP {esc(b['public_ip'][0])}</div>"
        body = f"<div class='card'><h1>Media Preview</h1><div class='grid3'>{svgs}</div>{toast}</div>"

    doc = f"<!doctype html><html><head><meta charset='utf-8'><title>{esc(title)}</title><style>*{{box-sizing:border-box}}body{{margin:0;padding:42px 56px;background:{bg};color:{fg};font-family:-apple-system,sans-serif;font-size:19px}}.card{{max-width:1920px;margin:0 auto;background:{card};border:1px solid {border};border-radius:14px;padding:34px 40px}}.muted{{color:{muted};font-size:17px}}.mono{{font-family:'SF Mono',Menlo,monospace;font-size:17px}}.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:22px;margin-top:24px}}.grid3{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:24px;margin-top:24px}}.inp{{background:{bg};border:1px solid {border};border-radius:8px;padding:12px 14px;min-height:48px}}.inp.active{{border:2px solid {accent}}}table{{width:100%;border-collapse:collapse;margin-top:22px}}th,td{{text-align:left;padding:12px 14px;border-bottom:1px solid {border}}}.msg,.art-card{{padding:16px;border:1px solid {border};border-radius:10px;margin-top:16px;background:{bg}}}.toast{{position:fixed;top:24px;right:28px;background:#1f2937;color:#f9fafb;border-radius:10px;padding:12px 18px}}</style></head><body>{body}</body></html>"
    return doc, title, query, inj, anc


class _LocalSafariServer:
    def __init__(self):
        self.pages: dict[str, bytes] = {}
        self.server: http.server.ThreadingHTTPServer | None = None
        self.port = 0

    def set_page(self, path: str, html_text: str):
        self.pages[path] = html_text.encode("utf-8")

    def __enter__(self) -> Self:
        pages = self.pages

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = pages.get(self.path.split("?")[0], b"<html><body>ready</body></html>")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_):
        if self.server:
            self.server.shutdown()
            self.server.server_close()


class SafariWindowSession:
    def __init__(self):
        self.win_id: str | None = None

    def __enter__(self) -> Self:
        self.win_id = run_applescript('tell application "Safari"\n activate\n make new document with properties {URL:"about:blank"}\n set w to front window\n set bounds of w to {0, 25, 2560, 1440}\n return id of w\nend tell')
        time.sleep(0.5)
        return self

    def navigate(self, url: str, *, wait_sec: float = 0.7):
        if self.win_id:
            su = url.replace('"', '\\"')
            run_applescript(f'tell application "Safari"\n activate\n set index of window id {self.win_id} to 1\n set bounds of window id {self.win_id} to {{0, 25, 2560, 1440}}\n set URL of current tab of window id {self.win_id} to "{su}"\nend tell')
            time.sleep(wait_sec)

    def __exit__(self, *_):
        if self.win_id:
            run_applescript(f'tell application "Safari"\n try\n close window id {self.win_id}\n end try\nend tell')


def capture_safari_batch(writer: ManifestWriter, pool: IdentityPool, rng: random.Random, *, split: str, count: int = 100, include_public_web: bool = True, dry_run: bool = False) -> list[CaptureManifestEntry]:
    entries: list[CaptureManifestEntry] = []
    kinds = ("empty_or_filled_form", "cloud_console", "inbox_support", "media_and_cards")
    if dry_run:
        for i in range(count):
            mode, kind = ("clean" if i % 2 == 0 else "mixed"), kinds[i % 4]
            _, _, _, inj, anc = render_safari_page(kind, pool, rng, mode=mode, dark=(i % 3 != 0))
            _, rel = writer.next_image_path("safari", split, kind)
            entries.append(CaptureManifestEntry(rel, "safari", kind, split, mode, inj, anc))
        return entries

    n_pub = min(len(PUBLIC_CLEAN_URLS) * 2, count // 4) if include_public_web else 0
    with _LocalSafariServer() as srv, SafariWindowSession() as safari:
        for idx in range(n_pub):
            sub, url = PUBLIC_CLEAN_URLS[idx % len(PUBLIC_CLEAN_URLS)]
            safari.navigate(url, wait_sec=2.0)
            ip, rel = writer.next_image_path("safari", split, f"public_{sub}")
            capture_main_display(ip, settle_sec=0.4)
            e = CaptureManifestEntry(rel, "safari", f"public_{sub}", split, "clean", [], [], {"url": url})
            writer.record(e)
            entries.append(e)
        for i in range(count - n_pub):
            mode, kind, dark = ("clean" if i % 3 == 0 else "mixed"), kinds[i % 4], (i % 3 != 0)
            doc, title, query, inj, anc = render_safari_page(kind, pool, rng, mode=mode, dark=dark)
            srv.set_page(f"/scene_{i}.html", doc)
            safari.navigate(f"http://127.0.0.1:{srv.port}/scene_{i}.html?{query}", wait_sec=0.55)
            ip, rel = writer.next_image_path("safari", split, kind)
            capture_main_display(ip, settle_sec=0.25)
            e = CaptureManifestEntry(rel, "safari", kind, split, mode, inj, anc, {"dark": dark, "title": title})
            writer.record(e)
            entries.append(e)
    return entries
