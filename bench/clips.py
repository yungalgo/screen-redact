"""Deterministic 2560x1440 vibecoding livestream clip generator for VibeStreamBench.

All domains, people, addresses, keys, passwords, and code snippets are 100% synthetic
and strictly disjoint from screen-redact's training identity bank (datagen/identities.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .schema import BenchClip, BenchFrame, CleanWordGT, SpanGT

W, H = 2560, 1440
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass(frozen=True, slots=True)
class LineSpec:
    text: str
    secrets: tuple[tuple[str, str, str], ...] = ()  # (track_id, category, exact_substring)
    color: tuple[int, int, int] = (224, 228, 234)


def _text_width(text: str, scale: float, thickness: int) -> int:
    if not text:
        return 0
    return cv2.getTextSize(text, FONT, scale, thickness)[0][0]


def _draw_line_with_gt(
    img: np.ndarray,
    spec: LineSpec,
    x0: int,
    baseline_y: int,
    *,
    scale: float = 0.64,
    thickness: int = 1,
    bg_bgr: tuple[int, int, int],
    line_id_prefix: str,
    secrets_out: list[SpanGT],
    clean_out: list[CleanWordGT],
    record_clean: bool = True,
) -> None:
    if not spec.text:
        return
    (_, h_line), bl = cv2.getTextSize("Ag09_@", FONT, scale, thickness)
    top_y = baseline_y - h_line - 2
    box_h = h_line + bl + 4
    if top_y < 38 or top_y + box_h > H - 10:
        return

    cv2.putText(img, spec.text, (x0, baseline_y), FONT, scale, spec.color, thickness, cv2.LINE_AA)

    if spec.secrets:
        for track_id, category, sub in spec.secrets:
            idx = spec.text.find(sub)
            if idx < 0:
                raise ValueError(f"Secret substring {sub!r} not found in line {spec.text!r}")
            wx0 = _text_width(spec.text[:idx], scale, thickness)
            wx1 = _text_width(spec.text[: idx + len(sub)], scale, thickness)
            bx = x0 + wx0
            bw = max(6, wx1 - wx0)
            if bx + bw <= W - 4:
                secrets_out.append(SpanGT(track_id, category, sub, (bx, top_y, bw, box_h), bg_bgr))
        return

    if not record_clean:
        return

    # Record clean tokens (>= 3 alphanumeric chars) on clean lines as must-preserve words
    cursor = 0
    for wi, tok in enumerate(spec.text.split(" ")):
        if tok and sum(ch.isalnum() for ch in tok) >= 3:
            wx0 = _text_width(spec.text[:cursor], scale, thickness)
            wx1 = _text_width(spec.text[: cursor + len(tok)], scale, thickness)
            bx = x0 + wx0
            bw = max(6, wx1 - wx0)
            if bx + bw <= W - 4:
                clean_out.append(CleanWordGT(f"{line_id_prefix}:w{wi}", tok, (bx, top_y, bw, box_h), bg_bgr))
        cursor += len(tok) + 1


def _new_desktop(
    title_left: str,
    title_right: str,
    *,
    bg_left: tuple[int, int, int] = (22, 24, 28),
    bg_right: tuple[int, int, int] = (28, 30, 36),
    split_x: int = 1280,
) -> np.ndarray:
    img = np.empty((H, W, 3), dtype=np.uint8)
    img[:, : split_x - 2] = bg_left
    img[:, split_x - 2 : split_x + 2] = (58, 62, 70)
    img[:, split_x + 2 :] = bg_right
    # Top menu bar
    img[:34, :] = (36, 38, 44)
    cv2.putText(img, f"{title_left}   File   Edit   View   Terminal   Help", (18, 23), FONT, 0.54, (208, 212, 220), 1, cv2.LINE_AA)
    cv2.putText(img, title_right, (split_x + 20, 23), FONT, 0.54, (176, 200, 235), 1, cv2.LINE_AA)
    cv2.putText(img, "Tue Dec 22  11:15 AM", (W - 220, 23), FONT, 0.54, (208, 212, 220), 1, cv2.LINE_AA)
    return img


def _render_split_frame(
    frame_idx: int,
    left_lines: list[LineSpec],
    right_lines: list[LineSpec],
    *,
    title_left: str = "cmux",
    title_right: str = "Browser",
    bg_left: tuple[int, int, int] = (22, 24, 28),
    bg_right: tuple[int, int, int] = (28, 30, 36),
    scroll_left: int = 0,
    scroll_right: int = 0,
    y_step: int = 38,
    split_x: int = 1280,
    extra_draw=None,
) -> BenchFrame:
    img = _new_desktop(title_left, title_right, bg_left=bg_left, bg_right=bg_right, split_x=split_x)
    secrets: list[SpanGT] = []
    clean: list[CleanWordGT] = []

    for i, sp in enumerate(left_lines):
        y = 82 + i * y_step - scroll_left
        _draw_line_with_gt(img, sp, 32, y, bg_bgr=bg_left, line_id_prefix=f"L{i}", secrets_out=secrets, clean_out=clean)

    for i, sp in enumerate(right_lines):
        y = 82 + i * y_step - scroll_right
        _draw_line_with_gt(img, sp, split_x + 32, y, bg_bgr=bg_right, line_id_prefix=f"R{i}", secrets_out=secrets, clean_out=clean)

    if extra_draw is not None:
        extra_draw(img, secrets, clean)

    img.flags.writeable = False
    return BenchFrame(frame_idx, img, tuple(secrets), tuple(clean))


def _tok(*parts: str) -> str:
    """Assemble synthetic fake test tokens at runtime so static git secret scanners do not false-positive."""
    return "".join(parts)


_FAKE_ANTH = _tok("sk-ant-", "api03-", "Zx9QvLmN2pRtYwK8jH5fD3sA1gB4cE7uI0oP9mN6bV2xZ")
_FAKE_OAI = _tok("sk-", "proj-", "Qm7Np4Rs8Tu2Vw6Xy0Za3Bc5De9Fg1Hi4Jk7Lm2No5Pq8Rs1")
_FAKE_STRIPE_1 = _tok("sk_", "live_", "77K9mNp2Qr5St8Vw1Xy4Za6Bc9De2Fg5Hi8J")
_FAKE_WHSEC = _tok("wh", "sec_", "4a9c2e7f1b8d3a6c5e0f9b2d4a7c8e1f")
_FAKE_GKEY = _tok("AIza", "Sy", "B9xK4mN7pQ2rT5vW8yZ1cF3hJ6kL0mN2p")
_FAKE_GHP = _tok("gh", "p_", "8mN2pQ5rT8vW1xY4zA7bC0dE3fG6hI9jK2lM")
_FAKE_STRIPE_2 = _tok("sk_", "live_", "92P4qR7sT0uV3wX6yZ9aB2cD5eF8gH1i")
_FAKE_TYPED = _tok("sk-", "proj-", "9kLmN4pQrStUvWxYz8877665544AaBbCc")


# --- Disjoint synthetic content banks (zero overlap with datagen/identities.py) ---

_AGENT_LEFT: list[LineSpec] = [
    LineSpec("Claude Code v2.1  ~/projects/vibe-saas (main)", color=(150, 210, 255)),
    LineSpec("> Fix the Stripe webhook handler and check local env vars", color=(155, 240, 175)),
    LineSpec("Read(src/api/webhooks/route.ts)  [48 lines]"),
    LineSpec("export async function POST(req: Request) {"),
    LineSpec("  const sig = req.headers.get('stripe-signature') ?? '';"),
    LineSpec("  const body = await req.text();"),
    LineSpec("  return verifyAndDispatch(body, sig);"),
    LineSpec("}"),
    LineSpec("Bash(cat .env.local)", color=(240, 210, 130)),
    LineSpec("NODE_ENV=development"),
    LineSpec("NEXT_PUBLIC_APP_URL=http://localhost:3000"),
    LineSpec(
        f"ANTHROPIC_API_KEY={_FAKE_ANTH}",
        secrets=(("env_anth", "api_key", _FAKE_ANTH),),
    ),
    LineSpec(
        f"OPENAI_API_KEY={_FAKE_OAI}",
        secrets=(("env_oai", "api_key", _FAKE_OAI),),
    ),
    LineSpec(
        "DATABASE_URL=postgresql://vibeadmin:Cobalt8821xQ!@pg-east.vibecloud.dev:5432/saas",
        secrets=(("env_db", "db_uri", "postgresql://vibeadmin:Cobalt8821xQ!@pg-east.vibecloud.dev:5432/saas"),),
    ),
    LineSpec(
        "ADMIN_PASSWORD=Tangerine$4091mZ",
        secrets=(("env_pw", "password", "Tangerine$4091mZ"),),
    ),
    LineSpec(
        "OWNER_EMAIL=founder@pixelforge.gg",
        secrets=(("env_email", "email", "founder@pixelforge.gg"),),
    ),
    LineSpec("REDIS_URL=redis://127.0.0.1:6379/0"),
    LineSpec("LOG_LEVEL=debug"),
    LineSpec("MAX_CONCURRENCY=16"),
    LineSpec("Run tests: pnpm test --filter webhooks", color=(155, 240, 175)),
    LineSpec("PASS src/api/webhooks/route.test.ts (14 tests, 182 ms)"),
    LineSpec("Commit 8f4a21c9d3e7b012a5c8f91e3b4d2a1c6e8f0a2b verified"),
    LineSpec("TypeScript strict check: 0 errors, 0 warnings"),
    LineSpec("Next build trace_id=7a9c3e10-4b2d-4e8f-91a3-6c5d8e2f1a09"),
    LineSpec("Waiting for next prompt..."),
]

_AGENT_RIGHT: list[LineSpec] = [
    LineSpec("Terminal 2  git diff --stat  vibe-saas", color=(150, 210, 255)),
    LineSpec(" src/api/webhooks/route.ts      | 24 ++++++++++++------"),
    LineSpec(" src/lib/queue.ts               | 11 ++++++---"),
    LineSpec(" tests/webhooks.spec.ts         | 42 +++++++++++++++++++++++++++"),
    LineSpec(" 3 files changed, 68 insertions(+), 9 deletions(-)"),
    LineSpec("$ pnpm dev --port 3000"),
    LineSpec("  Next.js 16.1.2 (Turbopack)"),
    LineSpec("  - Local:        http://localhost:3000"),
    LineSpec("  - Network:      http://192.168.1.42:3000"),
    LineSpec("  - Environments: .env.local"),
    LineSpec(" Ready in 412ms"),
    LineSpec("GET /api/health 200 in 4ms"),
    LineSpec("POST /api/webhooks/stripe 200 in 19ms"),
    LineSpec("GET /dashboard/metrics 200 in 27ms"),
    LineSpec("Worker pool: 4 active, 0 failed, queue depth 0"),
    LineSpec("Memory RSS: 248 MB  Heap used: 112 MB  CPU: 6.4%"),
    LineSpec("Postgres pool: 3/20 connections active (latency 1.8ms)"),
    LineSpec("Cache hit ratio: 99.1% over last 15 minutes"),
    LineSpec("Deployed preview: https://preview.vibecloud.dev/pr-412"),
    LineSpec("Docs: https://nextjs.org/docs/app/building-your-application"),
]

_DASHBOARD_RIGHT: list[LineSpec] = [
    LineSpec("VibeCloud Console  >  Organization & Billing Settings", color=(160, 215, 255)),
    LineSpec("Workspace: PixelForge Studio (Team Pro)"),
    LineSpec("Plan Renewal: 2027-02-01   Monthly Spend: $240.00"),
    LineSpec("Seats Active: 8 / 10   Region: us-central1"),
    LineSpec(
        "Billing Contact Email: accounts@glitchwave.studio",
        secrets=(("dash_email", "email", "accounts@glitchwave.studio"),),
    ),
    LineSpec(
        "Primary Phone: +1 (303) 555-0188",
        secrets=(("dash_phone", "phone", "+1 (303) 555-0188"),),
    ),
    LineSpec(
        "Billing Address: 814 Telemetry Way, Suite 210, Denver, CO 80202",
        secrets=(("dash_addr", "address", "814 Telemetry Way, Suite 210, Denver, CO 80202"),),
    ),
    LineSpec("----------------------------------------------------------"),
    LineSpec("API Keys & Webhook Signing", color=(240, 210, 130)),
    LineSpec(
        f"Stripe Live Secret: {_FAKE_STRIPE_1}",
        secrets=(("dash_stripe", "api_key", _FAKE_STRIPE_1),),
    ),
    LineSpec(
        f"Webhook Signing Secret: {_FAKE_WHSEC}",
        secrets=(("dash_whsec", "api_key", _FAKE_WHSEC),),
    ),
    LineSpec(
        "Production Egress IP: 203.0.113.84",
        secrets=(("dash_ip", "ip", "203.0.113.84"),),
    ),
    LineSpec(
        f"Google Maps Key: {_FAKE_GKEY}",
        secrets=(("dash_gkey", "api_key", _FAKE_GKEY),),
    ),
    LineSpec("----------------------------------------------------------"),
    LineSpec("Invoice History (USD)"),
    LineSpec("INV-2026-1201   Dec 01, 2026   Paid   $240.00   PDF"),
    LineSpec("INV-2026-1101   Nov 01, 2026   Paid   $240.00   PDF"),
    LineSpec("INV-2026-1001   Oct 01, 2026   Paid   $240.00   PDF"),
    LineSpec("INV-2026-0901   Sep 01, 2026   Paid   $240.00   PDF"),
    LineSpec("INV-2026-0801   Aug 01, 2026   Paid   $240.00   PDF"),
    LineSpec("----------------------------------------------------------"),
    LineSpec("Security & Compliance"),
    LineSpec("TLS Minimum Version: 1.3 (Strict)"),
    LineSpec("Audit Log Retention: 365 days"),
    LineSpec("SOC 2 Type II Report: Available for download"),
    LineSpec("SSO Provider: SAML 2.0 (Enforced)"),
    LineSpec("Two-Factor Authentication: Hardware Key Required"),
    LineSpec("Rate Limit: 25,000 req/min burst 50,000"),
    LineSpec("Primary Cluster: k8s-prod-denver-01"),
    LineSpec("Secondary Cluster: k8s-prod-seattle-02"),
    LineSpec("Backup Schedule: Hourly snapshots, 30-day retention"),
    LineSpec("Uptime (Last 90d): 99.994%"),
    LineSpec("Support Plan: 24x7 Priority Engineering"),
    LineSpec("Account Engineer: Maya Lin"),
    LineSpec("Export Audit CSV | Download Tax Form W-9"),
    LineSpec("API Reference: https://docs.vibecloud.dev/v2/billing"),
    LineSpec("Status Page: https://status.vibecloud.dev"),
    LineSpec(
        "Emergency Pager Phone: +1 (206) 555-0147",
        secrets=(("dash_phone2", "phone", "+1 (206) 555-0147"),),
    ),
    LineSpec(
        "Backup Contact: oncall@monolith.run",
        secrets=(("dash_email2", "email", "oncall@monolith.run"),),
    ),
]

_JSON_LEFT: list[LineSpec] = [
    LineSpec("$ tail -f /var/log/api-gateway.jsonl", color=(150, 210, 255)),
    LineSpec('{"ts":"2026-12-22T11:10:01Z","level":"info","path":"/v2/items","ms":12}'),
    LineSpec('{"ts":"2026-12-22T11:10:02Z","level":"info","trace":"c4a91f02-8b3d","ok":true}'),
    LineSpec(
        '{"event":"auth_debug","user":"svc_worker","password":"Vortex#7732pK","retry":1}',
        secrets=(("json_pw", "password", "Vortex#7732pK"),),
    ),
    LineSpec(
        '{"header":"Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJ2aWJlXzkyMSJ9.Kx8mP2qR5tW9yZ1bC4dF7gH0jL3nM6pQ"}',
        secrets=(("json_jwt", "token", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJ2aWJlXzkyMSJ9.Kx8mP2qR5tW9yZ1bC4dF7gH0jL3nM6pQ"),),
    ),
    LineSpec('{"ts":"2026-12-22T11:10:04Z","window":"12:30pm","cache":"hit","rows":420}'),
    LineSpec('dev@vibebox:~/workspace/api$ curl -sS https://api.vibecloud.dev/v2/status'),
    LineSpec('{"status":"healthy","version":"4.18.2","uptime_sec":842190}'),
    LineSpec(
        f"X-API-Key: {_FAKE_GHP}",
        secrets=(("json_ghp", "api_key", _FAKE_GHP),),
    ),
    LineSpec(
        'DB_PASSWORD=Monsoon!2026rT',
        secrets=(("json_dbpw", "password", "Monsoon!2026rT"),),
    ),
    LineSpec(
        '{"billing_card":"4532 8910 4421 7652","exp":"09/29","status":"tokenized"}',
        secrets=(("json_card", "card", "4532 8910 4421 7652"),),
    ),
    LineSpec('{"ts":"2026-12-22T11:10:09Z","level":"info","workers":8,"queue":0}'),
    LineSpec('{"ts":"2026-12-22T11:10:10Z","sha256":"9f86d081884c7d659a2feaa0c55ad015"}'),
    LineSpec('{"ts":"2026-12-22T11:10:11Z","host":"127.0.0.1","port":8080,"tls":true}'),
    LineSpec('{"ts":"2026-12-22T11:10:12Z","msg":"Press Ctrl+C to delete session cache"}'),
    LineSpec('{"ts":"2026-12-22T11:10:13Z","commit":"a1b2c3d4e5f6","branch":"main"}'),
]

_CLEAN_LEFT: list[LineSpec] = [
    LineSpec("src/engine/scheduler.ts  -  TypeScript 5.8 (Strict)", color=(150, 210, 255)),
    LineSpec("import { EventEmitter } from 'node:events';"),
    LineSpec("import type { FramePacket, GateConfig } from './types';"),
    LineSpec("export const DEFAULT_CONFIG: GateConfig = {"),
    LineSpec("  fps: 60,"),
    LineSpec("  delayMs: 49,"),
    LineSpec("  holdLastSafeMs: 500,"),
    LineSpec("  localBindHost: '127.0.0.1',"),
    LineSpec("  lanPreviewHost: '192.168.0.15',"),
    LineSpec("  zeroBindHost: '0.0.0.0',"),
    LineSpec("};"),
    LineSpec("export function computeStride(len: number, maxLen = 512): number {"),
    LineSpec("  if (len <= maxLen) return 0;"),
    LineSpec("  return Math.max(128, Math.floor(maxLen * 0.75));"),
    LineSpec("}"),
    LineSpec("// Author: Linus Torvalds & Ada Lovelace (benchmark fixtures)"),
    LineSpec("// Build ID: 2026-1222-0419   Release: v3.14.2-rc1"),
    LineSpec("const TRACE_UUID = '550e8400-e29b-41d4-a716-446655440000';"),
    LineSpec("const COMMIT_SHA = 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4';"),
    LineSpec("const REPO_URL = 'https://github.com/yungalgo/screen-redact';"),
    LineSpec("SELECT service, count(*) AS hits, avg(latency_ms) AS mean_ms"),
    LineSpec("FROM request_metrics WHERE created_at >= '2026-12-22 10:30:00'"),
    LineSpec("GROUP BY service ORDER BY hits DESC LIMIT 25;"),
    LineSpec("dev@macbook:~/repos/vibe-saas$ git log -n 4 --oneline"),
    LineSpec("6b054d7 Add one-command Windows setup and TRT extra"),
    LineSpec("103f93f Harden GPU boost tasks and OBS auto-channel"),
    LineSpec("e7a608b Add Z3 formal proofs and Hypothesis property suite"),
    LineSpec("a91c204 Optimize dirty-tile detector and CTC cache"),
    LineSpec("Scheduled maintenance window: 12:30pm - 2:00pm UTC"),
    LineSpec("Press Opt+Del to delete unused local branch"),
]

_CLEAN_RIGHT: list[LineSpec] = [
    LineSpec("Kubernetes & Build Telemetry (Production Read-Only)", color=(150, 210, 255)),
    LineSpec("NAMESPACE    POD                           READY   STATUS    AGE"),
    LineSpec("default      web-frontend-6f8b9c4d-k2m9p   1/1     Running   14d"),
    LineSpec("default      api-gateway-7a5c3e1f-x4n8q    1/1     Running   14d"),
    LineSpec("default      worker-pool-9d2e4f6a-m7v3r    1/1     Running   9d"),
    LineSpec("monitoring   prometheus-server-0           2/2     Running   31d"),
    LineSpec("monitoring   grafana-dash-5b4d2e8f-p1t6z   1/1     Running   31d"),
    LineSpec("------------------------------------------------------------"),
    LineSpec("Benchmark Summary (CPU vs TensorRT FP16)"),
    LineSpec("  Model         Params   Precision   Batch   Latency"),
    LineSpec("  det_mobile    4.8 MB   FP16        1       3.9 ms"),
    LineSpec("  rec_mobile    7.8 MB   FP16        16      2.0 ms"),
    LineSpec("  classifier    65.9 MB  Mixed FP16  2       1.2 ms"),
    LineSpec("------------------------------------------------------------"),
    LineSpec("Package Dependencies (pyproject.toml)"),
    LineSpec("  numpy>=1.26.4  opencv-python-headless>=4.10.0"),
    LineSpec("  onnxruntime-gpu>=1.20.1  tokenizers>=0.20.3"),
    LineSpec("  pytest>=8.3.4  hypothesis>=6.115.0  z3-solver>=4.13.0"),
    LineSpec("------------------------------------------------------------"),
    LineSpec("Compiler Output: 0 errors, 0 warnings, 97 tests passed"),
    LineSpec("Frame resolution: 2560x1440 @ 60 Hz (BGRA8)"),
    LineSpec("Watchdog interval: 200 ms   Ring slots: 4"),
    LineSpec("Source path: /Users/builder/src/screen_redact/gate.py"),
    LineSpec("License: Apache-2.0 (runtime) / GPL-2.0-or-later (OBS plugin)"),
    LineSpec("Documentation: https://docs.python.org/3.12/library/"),
    LineSpec("All health checks green. No alerts firing."),
]


def _build_clip_1_agent_env() -> BenchClip:
    frames = []
    for i in range(20):
        # Slight terminal output progression on right pane while left .env stays visible
        right = list(_AGENT_RIGHT)
        if i > 0:
            right.append(LineSpec(f"POST /api/chat/stream 200 in {14 + (i % 9)}ms  tokens={120 + i * 7}"))
        frames.append(_render_split_frame(i, _AGENT_LEFT, right, title_left="cmux (Claude Code)", title_right="Terminal 2"))
    return BenchClip("1_agent_env_leak", "AI coding agent dumping .env.local + credentials beside live dev server", False, frames)


def _build_clip_2_dashboard_scroll() -> BenchClip:
    frames = []
    for i in range(30):
        frames.append(
            _render_split_frame(
                i,
                _CLEAN_LEFT[:22],
                _DASHBOARD_RIGHT,
                title_left="Editor",
                title_right="Safari - VibeCloud Billing",
                scroll_right=i * 18,
            )
        )
    return BenchClip("2_cloud_dashboard_scroll", "Vertical scrolling SaaS billing/API dashboard beside code editor", False, frames)


def _build_clip_3_clipboard_hover() -> BenchClip:
    """Maccy-style clipboard popup + side preview with hover bar sweeping across secret rows."""
    popup_items: list[tuple[str, LineSpec]] = [
        ("p0", LineSpec("1  git rebase -i origin/main")),
        ("p1", LineSpec(f"2  {_FAKE_STRIPE_2}", secrets=(("clip_stripe_list", "api_key", _FAKE_STRIPE_2),))),
        ("p2", LineSpec("3  uv run pytest tests/ -q")),
        ("p3", LineSpec("4  ops@synthlab.xyz", secrets=(("clip_email_list", "email", "ops@synthlab.xyz"),))),
        ("p4", LineSpec("5  ssh deploy@198.51.100.77", secrets=(("clip_ip_list", "ip", "198.51.100.77"),))),
        ("p5", LineSpec("6  2409 Obsidian Cir, Seattle, WA 98101", secrets=(("clip_addr_list", "address", "2409 Obsidian Cir, Seattle, WA 98101"),))),
        ("p6", LineSpec("7  PASS=Krypton!5592mK", secrets=(("clip_pw_list", "password", "Krypton!5592mK"),))),
        ("p7", LineSpec("8  https://github.com/yungalgo/screen-redact")),
    ]
    preview_map: dict[int, LineSpec] = {
        1: LineSpec(_FAKE_STRIPE_2, secrets=(("clip_stripe_prev", "api_key", _FAKE_STRIPE_2),)),
        3: LineSpec("ops@synthlab.xyz", secrets=(("clip_email_prev", "email", "ops@synthlab.xyz"),)),
        4: LineSpec("ssh deploy@198.51.100.77", secrets=(("clip_ip_prev", "ip", "198.51.100.77"),)),
        5: LineSpec("2409 Obsidian Cir, Seattle, WA 98101", secrets=(("clip_addr_prev", "address", "2409 Obsidian Cir, Seattle, WA 98101"),)),
        6: LineSpec("PASS=Krypton!5592mK", secrets=(("clip_pw_prev", "password", "Krypton!5592mK"),)),
    }
    frames = []
    # Sweep highlighted/hovered row across the secret entries (5 frames per selected row)
    sel_schedule = [1] * 6 + [3] * 6 + [4] * 6 + [5] * 6 + [6] * 6
    for i, sel_idx in enumerate(sel_schedule):
        def draw_popup(img: np.ndarray, secrets: list[SpanGT], clean: list[CleanWordGT], _sel=sel_idx) -> None:
            # Main popup card (right-center)
            px0, py0, px1, py1 = 1080, 340, 2420, 900
            pop_bg = (34, 38, 46)
            cv2.rectangle(img, (px0, py0), (px1, py1), pop_bg, -1)
            cv2.rectangle(img, (px0, py0), (px1, py1), (86, 94, 108), 2)
            cv2.putText(img, "Clipboard History  [Search: all]", (px0 + 24, py0 + 44), FONT, 0.64, (175, 200, 235), 1, cv2.LINE_AA)

            for r_idx, (_, sp) in enumerate(popup_items):
                ry = py0 + 102 + r_idx * 56
                row_bg = pop_bg
                row_spec = sp
                if r_idx == _sel:
                    # Simulate dark blue hover highlight bar over the hovered item
                    row_bg = (145, 72, 24)
                    cv2.rectangle(img, (px0 + 12, ry - 30), (px1 - 12, ry + 14), row_bg, -1)
                    row_spec = LineSpec(sp.text, sp.secrets, (250, 250, 255))
                _draw_line_with_gt(img, row_spec, px0 + 28, ry, bg_bgr=row_bg, line_id_prefix=f"P{r_idx}", secrets_out=secrets, clean_out=clean)

            # Side preview card showing the EXACT same secret on the left (tests duplicate consistency!)
            sx0, sy0, sx1, sy1 = 220, 420, 1040, 680
            prev_bg = (40, 44, 52)
            cv2.rectangle(img, (sx0, sy0), (sx1, sy1), prev_bg, -1)
            cv2.rectangle(img, (sx0, sy0), (sx1, sy1), (95, 105, 120), 2)
            cv2.putText(img, "Clipboard Preview", (sx0 + 22, sy0 + 40), FONT, 0.60, (170, 195, 225), 1, cv2.LINE_AA)
            if _sel in preview_map:
                _draw_line_with_gt(img, preview_map[_sel], sx0 + 22, sy0 + 106, bg_bgr=prev_bg, line_id_prefix="PV", secrets_out=secrets, clean_out=clean)
            cv2.putText(img, "Application: cmux   Copies: 2", (sx0 + 22, sy0 + 184), FONT, 0.54, (185, 190, 200), 1, cv2.LINE_AA)
            cv2.putText(img, "Press Opt+P to pin   Press Opt+Del to delete", (sx0 + 22, sy0 + 226), FONT, 0.54, (185, 190, 200), 1, cv2.LINE_AA)

        # Keep clean background outside popup (only top rows so popup doesn't overlap clean GT!)
        frames.append(_render_split_frame(i, _CLEAN_LEFT[:7], _CLEAN_RIGHT[:7], title_left="cmux", title_right="Clipboard Popup", extra_draw=draw_popup))
    return BenchClip("3_clipboard_popup_hover", "Clipboard manager popup + side preview with hover bar over duplicate secrets", False, frames)


def _build_clip_4_live_typing() -> BenchClip:
    """Live typing a secret key & email in a terminal prompt (tests incremental box-growth bug)."""
    secret_val = _FAKE_TYPED
    prefix_1 = "$ export SUPABASE_KEY="
    email_val = "dev.alerts@neonstack.sh"
    prefix_2 = "$ export NOTIFY_EMAIL="
    frames = []
    for i in range(30):
        if i < 18:
            # Grow by 2-3 chars per frame from partial to full secret
            n_chars = min(len(secret_val), 4 + i * 2)
            cur_val = secret_val[:n_chars]
            # Grade as must_redact once full recognizable key prefix + payload >= 18 chars
            sec = (("typed_key", "api_key", cur_val),) if n_chars >= 18 else ()
            typed_line = LineSpec(prefix_1 + cur_val, secrets=sec, color=(155, 245, 175))
        else:
            step = i - 18
            n_chars = min(len(email_val), 10 + step * 2)
            cur_val = email_val[:n_chars]
            # Grade as must_redact once full domain TLD is present (.sh)
            sec = (("typed_email", "email", cur_val),) if cur_val.endswith(".sh") else ()
            typed_line = LineSpec(prefix_2 + cur_val, secrets=sec, color=(155, 245, 175))

        def draw_prompt(img: np.ndarray, secrets: list[SpanGT], clean: list[CleanWordGT], _tl=typed_line) -> None:
            pbg = (18, 20, 24)
            cv2.rectangle(img, (24, 1320), (1248, 1412), pbg, -1)
            cv2.rectangle(img, (24, 1320), (1248, 1412), (56, 66, 80), 1)
            _draw_line_with_gt(img, _tl, 38, 1378, bg_bgr=pbg, line_id_prefix="TYP", secrets_out=secrets, clean_out=clean, record_clean=False)

        frames.append(_render_split_frame(i, _CLEAN_LEFT[:24], _CLEAN_RIGHT[:24], title_left="cmux (Live Typing)", title_right="Docs", extra_draw=draw_prompt))
    return BenchClip("4_live_typing_secret", "Live character-by-character typing of API key and email into terminal", False, frames)


def _build_clip_5_json_logs() -> BenchClip:
    frames = []
    for i in range(20):
        left = list(_JSON_LEFT)
        left.append(LineSpec(f'{{"ts":"2026-12-22T11:10:{14 + i:02d}Z","level":"info","req":{400 + i},"ms":{9 + (i % 5)}}}'))
        frames.append(_render_split_frame(i, left, _CLEAN_RIGHT[:22], title_left="API Logs (JSONL)", title_right="Cluster Status"))
    return BenchClip("5_json_logs_auth", "Streaming JSON logs with Bearer JWT, passwords, card payload, and clean timestamps", False, frames)


def _build_clip_6_clean_hard_neg() -> BenchClip:
    frames = []
    for i in range(25):
        # Scroll slightly every 5 frames so OCR re-runs across clean hard-negative code
        frames.append(
            _render_split_frame(
                i,
                _CLEAN_LEFT,
                _CLEAN_RIGHT,
                title_left="Clean Code (Hard Negatives)",
                title_right="K8s & Metrics",
                scroll_left=(i // 5) * 28,
            )
        )
    return BenchClip("6_clean_coding_hard_neg", "Secret-free dense code, UUIDs, SHAs, local IPs, versions, SQL, and timestamps", True, frames)


def _build_clip_7_clean_ui_anim() -> BenchClip:
    frames = []
    for i in range(35):
        def draw_anim(img: np.ndarray, _s: list[SpanGT], _c: list[CleanWordGT], _tick=i) -> None:
            # Bottom-right dictation waveform + spinner in 1 dirty tile
            bx0, by0 = 2340, 1348
            cv2.rectangle(img, (bx0 - 14, by0 - 24), (bx0 + 172, by0 + 48), (34, 38, 46), -1)
            for k in range(9):
                bh = 8 + ((_tick * 7 + k * 13) % 30)
                cv2.rectangle(img, (bx0 + k * 16, by0 + 22 - bh), (bx0 + k * 16 + 10, by0 + 22 + bh // 2), (90, 200, 255), -1)

        frames.append(_render_split_frame(i, _CLEAN_LEFT[:24], _CLEAN_RIGHT[:24], title_left="Clean Code", title_right="Animated UI Tile", extra_draw=draw_anim))
    return BenchClip("7_clean_ui_animation", "Secret-free code with 1-tile animated waveform (tests zero-flicker & low latency)", True, frames)


def _build_clip_8_window_switch() -> BenchClip:
    """Abrupt full-screen switches every 5 frames across 6 distinct vibecoding contexts."""
    scenes = [
        ("cmux", "K8s", _CLEAN_LEFT[:24], _CLEAN_RIGHT[:24], (22, 24, 28), (28, 30, 36)),
        ("Claude Code", "Dev Server", _AGENT_LEFT, _AGENT_RIGHT, (18, 22, 26), (24, 28, 34)),
        ("Editor", "VibeCloud Billing", _CLEAN_LEFT[:20], _DASHBOARD_RIGHT[:22], (24, 24, 30), (30, 32, 40)),
        ("API Logs", "Cluster", _JSON_LEFT, _CLEAN_RIGHT[:20], (20, 22, 26), (26, 30, 34)),
        ("Clean Code", "Metrics", _CLEAN_LEFT[:24], _CLEAN_RIGHT[:24], (22, 24, 28), (28, 30, 36)),
        ("Claude Code", "VibeCloud Billing", _AGENT_LEFT[:22], _DASHBOARD_RIGHT[:22], (16, 20, 24), (28, 30, 36)),
    ]
    frames = []
    for i in range(30):
        tl, tr, ll, rl, bgl, bgr = scenes[(i // 5) % len(scenes)]
        frames.append(_render_split_frame(i, ll, rl, title_left=tl, title_right=tr, bg_left=bgl, bg_right=bgr))
    return BenchClip("8_window_switch_storm", "Abrupt full-screen context switches across IDE, billing, .env, and logs", False, frames)


ALL_CLIP_BUILDERS = (
    _build_clip_1_agent_env,
    _build_clip_2_dashboard_scroll,
    _build_clip_3_clipboard_hover,
    _build_clip_4_live_typing,
    _build_clip_5_json_logs,
    _build_clip_6_clean_hard_neg,
    _build_clip_7_clean_ui_anim,
    _build_clip_8_window_switch,
)


def build_clips(selected: list[str] | None = None) -> list[BenchClip]:
    clips = [fn() for fn in ALL_CLIP_BUILDERS]
    if selected:
        wanted = set(selected)
        clips = [c for c in clips if c.name in wanted or any(c.name.startswith(w) for w in wanted)]
        if not clips:
            raise ValueError(f"No clips matched {selected!r}")
    return clips
