"""Realistic programming, terminal, browser, and macOS UI hard negatives (ZERO PII).

These snippets intentionally contain every pattern that breaks naive regex redactors:
- PascalCase & camelCase identifiers (`AppModel`, `CaptureCoordinator`, `HeroSection`)
- Git commit SHAs, SHA-256 checksums, UUIDs, build hashes
- Dates, weekday/month labels, clocks, durations, resolutions, FPS, prices
- Localhost / loopback / RFC1918 addresses, ports, CLI flags
- Code placeholders (`os.environ["API_KEY"]`, `process.env.STRIPE_SECRET`, `<your-token>`)
"""

from __future__ import annotations

import random

CODE_SNIPPETS: tuple[tuple[str, ...], ...] = (
    # TypeScript / React
    (
        "import { useState, useEffect, useMemo } from 'react';",
        "import { CaptureCoordinator, StreamSessionConfig } from '@/lib/capture';",
        "",
        "export interface HeroSectionProps {",
        "  title: string;",
        "  frameRate: number;",
        "  canvasWidth: number;",
        "  onSessionReady: (sessionId: string) => void;",
        "}",
        "",
        "export function HeroSection({ title, frameRate, canvasWidth }: HeroSectionProps) {",
        "  const [isStreaming, setIsStreaming] = useState(false);",
        "  const [latencyMs, setLatencyMs] = useState<number>(11.4);",
        "  const apiEndpoint = process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:3000/api';",
        "  const cacheKey = useMemo(() => `frame-${canvasWidth}-${frameRate}`, [canvasWidth, frameRate]);",
        "  return <section className=\"flex flex-col gap-4 px-6 py-8\">{title}</section>;",
        "}",
    ),
    # Python / ML runtime
    (
        "from dataclasses import dataclass, field",
        "from pathlib import Path",
        "import numpy as np",
        "import onnxruntime as ort",
        "",
        "@dataclass(frozen=True, slots=True)",
        "class TileDetectorConfig:",
        "    tile_width: int = 704",
        "    tile_height: int = 416",
        "    box_threshold: float = 0.45",
        "    noise_tolerance: int = 8",
        "    provider: str = 'CUDAExecutionProvider'",
        "",
        "def load_session(model_path: Path, config: TileDetectorConfig) -> ort.InferenceSession:",
        "    options = ort.SessionOptions()",
        "    options.intra_op_num_threads = 1",
        "    api_key = os.environ.get('OPENAI_API_KEY', '')",
        "    return ort.InferenceSession(str(model_path), options, providers=[config.provider])",
    ),
    # Swift / macOS
    (
        "import Foundation",
        "import Combine",
        "import ScreenCaptureKit",
        "",
        "@MainActor",
        "final class AppModel: ObservableObject {",
        "    @Published var activeDisplayID: CGDirectDisplayID = 0",
        "    @Published var captureState: CaptureState = .idle",
        "    private let coordinator = CaptureCoordinator()",
        "    private let audioMixer = AudioMonitorEngine(sampleRate: 48_000)",
        "",
        "    func startSession(width: Int = 2560, height: Int = 1440) async throws {",
        "        let config = SCStreamConfiguration()",
        "        config.width = width",
        "        config.height = height",
        "        config.minimumFrameInterval = CMTime(value: 1, timescale: 30)",
        "        try await coordinator.attach(configuration: config)",
        "    }",
        "}",
    ),
    # Rust / systems
    (
        "use std::collections::VecDeque;",
        "use std::time::{Duration, Instant};",
        "",
        "pub struct RingBuffer<T> {",
        "    slots: VecDeque<T>,",
        "    capacity: usize,",
        "    deadline: Duration,",
        "}",
        "",
        "impl<T> RingBuffer<T> {",
        "    pub fn new(capacity: usize, delay_ms: u64) -> Self {",
        "        Self {",
        "            slots: VecDeque::with_capacity(capacity),",
        "            capacity,",
        "            deadline: Duration::from_millis(delay_ms),",
        "        }",
        "    }",
        "}",
    ),
    # SQL / Config / YAML
    (
        "CREATE TABLE IF NOT EXISTS telemetry_events (",
        "    event_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),",
        "    session_hash VARCHAR(64) NOT NULL,",
        "    frame_width INTEGER NOT NULL DEFAULT 2560,",
        "    frame_height INTEGER NOT NULL DEFAULT 1440,",
        "    latency_p95_ms DOUBLE PRECISION NOT NULL,",
        "    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()",
        ");",
        "CREATE INDEX idx_telemetry_created ON telemetry_events (created_at DESC);",
    ),
)

TERMINAL_SNIPPETS: tuple[tuple[str, ...], ...] = (
    (
        "$ git log --oneline -n 5",
        "369cd09 Harden camera fail-closed hysteresis and stale watchdog",
        "8b56541 Add AudioMonitorEngine 48kHz lock and DisplayLink sync",
        "c41f0a2 Refactor CaptureCoordinator window enumeration",
        "7e91d4b Fix MenuBarStatusView dark-mode icon contrast",
        "0a2bc98 Initial commit for StreamWorkspace",
    ),
    (
        "$ uv run --extra dev pytest -v",
        "tests/test_gate.py::BufferTests::test_immutable_source PASSED      [ 25%]",
        "tests/test_ordering.py::test_split_pane_xy_cut PASSED              [ 50%]",
        "tests/test_ctc.py::test_wide_line_stitch_spans PASSED              [ 75%]",
        "tests/test_floor.py::test_no_pascalcase_false_positives PASSED     [100%]",
        "========================= 43 passed in 0.84s =========================",
    ),
    (
        "$ sha256sum models/*.onnx",
        "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae  ch_PP-OCRv5_det_mobile.onnx",
        "c3461add59bb4323ecba96a492ab75e06dda42467c9e3d0c18db5d1d21924be8  en_PP-OCRv5_rec_mobile.onnx",
        "$ nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv",
        "NVIDIA GeForce RTX 3090, 14 %, 1842 MiB",
    ),
    (
        "$ bun run dev",
        "  ▲ Next.js 15.2.1 (Turbopack)",
        "  - Local:        http://localhost:3000",
        "  - Network:      http://127.0.0.1:3000",
        "  ✓ Ready in 412ms",
        "  GET /api/health 200 in 14ms (trace_id=f47ac10b-58cc-4372-a567-0e02b2c3d479)",
    ),
    (
        "$ cmake --build build --config Release",
        "[ 33%] Building CXX object CMakeFiles/privacy-buffer.dir/source.cpp.obj",
        "[ 66%] Linking CXX shared module Release/privacy-buffer.dll",
        "[100%] Built target privacy-buffer",
        "Worked for 2m 56s • 3:57 PM • Sat Dec 19",
    ),
    (
        "$ docker compose ps",
        "NAME              IMAGE                  STATUS          PORTS",
        "app-postgres-1    postgres:16-alpine     Up 4 hours      127.0.0.1:5432->5432/tcp",
        "app-redis-1       redis:7-alpine         Up 4 hours      127.0.0.1:6379->6379/tcp",
        "app-worker-1      ghcr.io/org/worker     Up 4 hours      0.0.0.0:8080->8080/tcp",
    ),
)

MACCY_CLEAN_ENTRIES: tuple[str, ...] = (
    "git status --short",
    "uv run pytest -q",
    "cmake --build build --config Release",
    "npm run build && npm run lint",
    "docker compose up -d postgres redis",
    "curl -s http://localhost:3000/api/health | jq .",
    "Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass",
    "Get-PnpDevice | Where-Object { $_.FriendlyName -match 'Live Gamer' }",
    "SELECT event_id, latency_p95_ms FROM telemetry_events LIMIT 20;",
    "export CUDA_VISIBLE_DEVICES=0",
    "Still the angles are a little weird, let's keep the flat layout.",
    "Worked for 2m 56s • 3:57 PM",
    "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae",
    "f47ac10b-58cc-4372-a567-0e02b2c3d479",
    "ping -n 1 127.0.0.1",
    "https://github.com/yungalgo/screen-redact/issues/14",
    "python -m screen_redact.live --check",
)

MACOS_MENU_LEFT = ("File", "Edit", "Selection", "View", "Go", "Run", "Terminal", "Window", "Help")
MACOS_MENU_RIGHT = (
    "Wi-Fi", "94%", "Sat Dec 19", "4:15 PM",
    "Mon Jan 12", "11:42 AM", "Thu Oct 08", "9:05 PM",
)

EDITOR_TABS = (
    "AppModel.swift", "HeroSection.tsx", "pipeline.py", "det.py",
    "source.cpp", "CMakeLists.txt", "pyproject.toml", "README.md",
)

EMPTY_FORM_PLACEHOLDERS: tuple[tuple[str, str], ...] = (
    ("Full Name", "Enter your full name"),
    ("Email Address", "Enter your email address"),
    ("Phone Number", "(000) 000-0000"),
    ("Street Address", "Enter street address"),
    ("Apartment / Suite", "Apt, Suite, Unit (optional)"),
    ("Card Number", "0000 0000 0000 0000"),
    ("Expiry Date", "MM / YY"),
    ("CVC", "3 digits"),
    ("API Key", "Paste your API key here"),
    ("Password", "Enter password"),
)

# Hard-negative UI/build/config identifiers that look superficially token-like but are NOT PII.
WORKSPACE_NAMES = (
    "Harbor", "Cobalt", "Maple", "Prairie", "Orchard", "Summit", "Beacon", "Vertex",
    "Canopy", "Quarry", "Ledger", "Anchor", "Drift", "Signal", "Studio", "Foundry",
)

NAV_ITEMS = (
    "Overview", "Search", "Workspace", "Access", "Deployments", "Logs",
    "Metrics", "Settings", "Docs", "Queues", "Billing", "Audit",
)

CLI_AGENT_HEADERS = (
    "OpenAI Codex", "Claude Code", "oh-my-pi", "Antigravity CLI", "Cursor Agent",
)

TEST_MODULES = (
    "refund_queue", "billing_sync", "auth_router", "capture_gate", "tile_cache",
    "session_store", "webhook_relay", "audit_stream", "search_index", "onboarding",
)


def random_build_tag(rng: random.Random) -> str:
    kind = rng.randrange(9)
    if kind == 0:
        return f"build-{rng.randint(100000, 999999)}"
    if kind == 1:
        return f"release-v{rng.randint(1, 9)}.{rng.randint(0, 29)}"
    if kind == 2:
        return f"v{rng.randint(1, 5)}.{rng.randint(0, 19)}.{rng.randint(0, 9)}-rc{rng.randint(1, 5)}"
    if kind == 3:
        return f"retry_after={rng.choice((30, 60, 120, 300, 600))}"
    if kind == 4:
        return f"localhost:{rng.choice((3000, 5173, 8000, 8042, 8080, 9000))}"
    if kind == 5:
        return f"pr-{rng.randint(100, 9999)}"
    if kind == 6:
        # Digest / hash prefixes that must NEVER be confused with user:secret credentials!
        alg = rng.choice(("sha256", "sha1", "md5", "digest", "etag", "blob", "commit"))
        return f"{alg}:{random_git_sha(rng, rng.choice((10, 12, 16, 32)))}"
    if kind == 7:
        return rng.choice(("python:3.12-slim", "node:20-alpine", "postgres:16-alpine", "redis:7-alpine", "ubuntu:22.04"))
    return f"ok format {rng.randint(5, 95)} ms"


def random_git_diffstat_lines(rng: random.Random, count: int) -> list[str]:
    """Generate git diff --stat histogram lines (`18 ++++++++----`) that must NEVER be flagged."""
    files = (
        "src/routes.ts", "src/app.py", "src/worker.rs", "tests/unit.test.ts",
        "pkg/cache/store.go", "docs/readme.md", "config/build.toml",
    )
    out: list[str] = []
    for _ in range(count):
        f = rng.choice(files)
        n = rng.randint(2, 48)
        plus = "+" * rng.randint(1, min(14, n))
        minus = "-" * rng.randint(0, min(8, n))
        if rng.random() < 0.5:
            out.append(f"{f} | {n} {plus}{minus}")
        else:
            out.append(f"{n} {plus}{minus}")
    return out


def random_test_pass_lines(rng: random.Random, count: int) -> list[str]:
    mod = rng.choice(TEST_MODULES)
    kinds = ("schema", "unit", "cache", "request", "parser", "handler", "codec", "router")
    out: list[str] = []
    start_num = rng.randint(1, 25)
    for i in range(count):
        k = kinds[(start_num + i) % len(kinds)]
        out.append(f"PASS src/{mod}/{k}_{start_num + i}.test.ts ({rng.randint(8, 85)} ms)")
    return out


def random_git_sha(rng: random.Random, length: int = 40) -> str:
    return "".join(rng.choice("0123456789abcdef") for _ in range(length))


def random_uuid(rng: random.Random) -> str:
    h = lambda n: "".join(rng.choice("0123456789abcdef") for _ in range(n))
    return f"{h(8)}-{h(4)}-4{h(3)}-{rng.choice('89ab')}{h(3)}-{h(12)}"


def pick_code_lines(rng: random.Random, count: int) -> list[str]:
    base = list(rng.choice(CODE_SNIPPETS))
    while len(base) < count:
        base.append("")
        base.extend(rng.choice(CODE_SNIPPETS))
    return base[:count]


def pick_terminal_lines(rng: random.Random, count: int) -> list[str]:
    lines: list[str] = []
    while len(lines) < count:
        block = list(rng.choice(TERMINAL_SNIPPETS))
        # Vary commit hashes / UUIDs / timings so model doesn't memorize fixed strings
        varied = []
        for ln in block:
            if "369cd09" in ln:
                ln = ln.replace("369cd09", random_git_sha(rng, 7))
            if "f47ac10b-58cc-4372-a567-0e02b2c3d479" in ln:
                ln = ln.replace("f47ac10b-58cc-4372-a567-0e02b2c3d479", random_uuid(rng))
            if "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae" in ln:
                ln = ln.replace(
                    "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae",
                    random_git_sha(rng, 64),
                )
            varied.append(ln)
        lines.extend(varied)
        lines.append("")
    return lines[:count]
