"""Realistic programming, terminal, browser, and desktop UI hard negatives (ZERO PII)."""

from __future__ import annotations

import random

CODE_SNIPPETS: tuple[tuple[str, ...], ...] = (
    (
        "import { useState, useMemo } from 'react';",
        "export interface HeroSectionProps { title: string; frameRate: number; canvasWidth: number; }",
        "export function HeroSection({ title, frameRate, canvasWidth }: HeroSectionProps) {",
        "  const [latencyMs, setLatencyMs] = useState<number>(11.4);",
        "  const apiEndpoint = process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:3000/api';",
        "  return <section className=\"flex flex-col gap-4\">{title}</section>;",
        "}",
    ),
    (
        "from dataclasses import dataclass",
        "from pathlib import Path",
        "import onnxruntime as ort",
        "@dataclass(frozen=True, slots=True)",
        "class TileDetectorConfig:",
        "    tile_width: int = 704",
        "    box_threshold: float = 0.45",
        "def load_session(model_path: Path, cfg: TileDetectorConfig) -> ort.InferenceSession:",
        "    api_key = os.environ.get('OPENAI_API_KEY', '')",
        "    return ort.InferenceSession(str(model_path), providers=['CUDAExecutionProvider'])",
    ),
    (
        "import ScreenCaptureKit",
        "@MainActor final class AppModel: ObservableObject {",
        "    @Published var captureState: CaptureState = .idle",
        "    private let coordinator = CaptureCoordinator()",
        "    func startSession(width: Int = 2560, height: Int = 1440) async throws {",
        "        let cfg = SCStreamConfiguration(); cfg.width = width; cfg.height = height",
        "        try await coordinator.attach(configuration: cfg)",
        "    }",
        "}",
    ),
    (
        "pub struct RingBuffer<T> { slots: VecDeque<T>, capacity: usize, deadline: Duration }",
        "impl<T> RingBuffer<T> {",
        "    pub fn new(capacity: usize, delay_ms: u64) -> Self {",
        "        Self { slots: VecDeque::with_capacity(capacity), capacity, deadline: Duration::from_millis(delay_ms) }",
        "    }",
        "}",
    ),
    (
        "CREATE TABLE IF NOT EXISTS telemetry_events (",
        "    event_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),",
        "    frame_width INTEGER NOT NULL DEFAULT 2560, latency_p95_ms DOUBLE PRECISION NOT NULL",
        ");",
    ),
)

TERMINAL_SNIPPETS: tuple[tuple[str, ...], ...] = (
    ("$ git log --oneline -n 4", "369cd09 Harden fail-closed hysteresis", "8b56541 Add 48kHz audio sync", "c41f0a2 Refactor CaptureCoordinator"),
    ("$ uv run --extra dev pytest -v", "tests/test_gate.py PASSED [ 50%]", "tests/test_floor.py PASSED [100%]", "=== 55 passed in 0.84s ==="),
    ("$ sha256sum models/*.onnx", "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae  ch_PP-OCRv5_det_mobile.onnx", "NVIDIA GeForce RTX 3090, 14 %, 1842 MiB"),
    ("$ bun run dev", "  - Local: http://localhost:3000", "  - Network: http://127.0.0.1:3000", "  GET /api/health 200 in 14ms (trace_id=f47ac10b-58cc-4372-a567-0e02b2c3d479)"),
    ("$ cmake --build build --config Release", "[100%] Built target privacy-buffer", "Worked for 2m 56s • 3:57 PM • Sat Dec 19"),
    ("$ docker compose ps", "app-postgres-1  postgres:16-alpine  Up 4h  127.0.0.1:5432->5432/tcp", "app-worker-1  ghcr.io/org/worker  Up 4h  0.0.0.0:8080->8080/tcp"),
)

MACCY_CLEAN_ENTRIES: tuple[str, ...] = (
    "git status --short", "uv run pytest -q", "cmake --build build --config Release", "npm run build && npm run lint",
    "docker compose up -d postgres redis", "curl -s http://localhost:3000/api/health | jq .",
    "Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass", "export CUDA_VISIBLE_DEVICES=0",
    "Still the angles are a little weird, let's keep the flat layout.", "Worked for 2m 56s • 3:57 PM",
    "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae", "f47ac10b-58cc-4372-a567-0e02b2c3d479",
    "ping -n 1 127.0.0.1", "https://github.com/yungalgo/stream-shield/issues/14", "python -m stream_shield.live --check",
)

EMPTY_FORM_PLACEHOLDERS: tuple[tuple[str, str], ...] = (
    ("Full Name", "Enter your full name"), ("Email Address", "Enter your email address"),
    ("Phone Number", "(000) 000-0000"), ("Street Address", "Enter street address"),
    ("Apartment / Suite", "Apt, Suite, Unit (optional)"), ("Card Number", "0000 0000 0000 0000"),
    ("Expiry Date", "MM / YY"), ("CVC", "3 digits"), ("API Key", "Paste your API key here"), ("Password", "Enter password"),
)

TEST_MODULES = ("refund_queue", "billing_sync", "auth_router", "capture_gate", "tile_cache", "session_store", "webhook_relay", "audit_stream")


def random_git_sha(rng: random.Random, length: int = 40) -> str:
    return "".join(rng.choice("0123456789abcdef") for _ in range(length))


def random_uuid(rng: random.Random) -> str:
    return f"{random_git_sha(rng, 8)}-{random_git_sha(rng, 4)}-4{random_git_sha(rng, 3)}-{rng.choice('89ab')}{random_git_sha(rng, 3)}-{random_git_sha(rng, 12)}"


def random_build_tag(rng: random.Random) -> str:
    k = rng.randrange(7)
    if k == 0:
        return f"build-{rng.randint(100000, 999999)}"
    if k == 1:
        return f"v{rng.randint(1, 5)}.{rng.randint(0, 19)}.{rng.randint(0, 9)}-rc{rng.randint(1, 5)}"
    if k == 2:
        return f"retry_after={rng.choice((30, 60, 120, 300, 600))}"
    if k == 3:
        return f"localhost:{rng.choice((3000, 5173, 8000, 8080, 9000))}"
    if k == 4:
        return f"{rng.choice(('sha256', 'sha1', 'md5', 'digest', 'etag', 'commit'))}:{random_git_sha(rng, rng.choice((10, 16, 32)))}"
    if k == 5:
        return rng.choice(("python:3.12-slim", "node:20-alpine", "postgres:16-alpine", "ubuntu:22.04"))
    return f"ok format {rng.randint(5, 95)} ms"


def random_git_diffstat_lines(rng: random.Random, count: int) -> list[str]:
    files = ("src/routes.ts", "src/app.py", "src/worker.rs", "tests/unit.test.ts", "docs/readme.md")
    out = []
    for _ in range(count):
        n = rng.randint(2, 48)
        bar = "+" * rng.randint(1, min(14, n)) + "-" * rng.randint(0, min(8, n))
        out.append(f"{rng.choice(files)} | {n} {bar}" if rng.random() < 0.5 else f"{n} {bar}")
    return out


def random_test_pass_lines(rng: random.Random, count: int) -> list[str]:
    mod, kinds, s = rng.choice(TEST_MODULES), ("schema", "unit", "cache", "parser", "handler", "router"), rng.randint(1, 25)
    return [f"PASS src/{mod}/{kinds[(s + i) % len(kinds)]}_{s + i}.test.ts ({rng.randint(8, 85)} ms)" for i in range(count)]


def pick_code_lines(rng: random.Random, count: int) -> list[str]:
    base = list(rng.choice(CODE_SNIPPETS))
    while len(base) < count:
        base.extend(("", *rng.choice(CODE_SNIPPETS)))
    return base[:count]


def pick_terminal_lines(rng: random.Random, count: int) -> list[str]:
    lines: list[str] = []
    while len(lines) < count:
        for ln in rng.choice(TERMINAL_SNIPPETS):
            ln = ln.replace("369cd09", random_git_sha(rng, 7)).replace("f47ac10b-58cc-4372-a567-0e02b2c3d479", random_uuid(rng))
            ln = ln.replace("4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae", random_git_sha(rng, 64))
            lines.append(ln)
        lines.append("")
    return lines[:count]
