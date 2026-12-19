#!/usr/bin/env bash
# End-to-end MacBook -> Odyssey G5 / GC573 HDMI -> Windows RTX 3090 HIL test runner.
# 1. Opens isolated Chrome kiosk displaying synthetic HIL_SYNC_READY on Odyssey G5 (2560x1440).
# 2. Starts Windows RTX 3090 live capture & Gate warm-up over SSH.
# 3. Once Windows prints `[HIL] CAPTURE_READY`, signals the page to start Scenes 1-6.
# 4. Waits for Windows independent OCR audit to finish, pulls report + redacted PNGs,
#    and cleanly closes the test Chrome window.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
WIN_HOST="${WIN_HOST:-algo@58.79.251.19}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
DELAY_MS="${1:-2500}"
OUT_LOCAL="${2:-/tmp/screen_redact_hil_out}"
PORT="${HIL_PORT:-18765}"
TMP_PROFILE="/tmp/screen_redact_hil_chrome_$$"
GO_FLAG="/tmp/screen_redact_hil_go_$$"

mkdir -p "$OUT_LOCAL"
rm -rf "$OUT_LOCAL"/*
rm -f "$GO_FLAG"

HTTP_PID=""
CHROME_PID=""

cleanup() {
  if [[ -n "$CHROME_PID" ]] && kill -0 "$CHROME_PID" 2>/dev/null; then
    kill "$CHROME_PID" 2>/dev/null || true
    sleep 0.5
    kill -9 "$CHROME_PID" 2>/dev/null || true
  fi
  if [[ -n "$HTTP_PID" ]] && kill -0 "$HTTP_PID" 2>/dev/null; then
    kill "$HTTP_PID" 2>/dev/null || true
  fi
  rm -rf "$TMP_PROFILE" "$GO_FLAG"
}
trap cleanup EXIT

echo "[HIL] Starting local sync server on 127.0.0.1:$PORT..."
python3 - "$REPO_DIR/scripts" "$PORT" "$GO_FLAG" >/dev/null 2>&1 <<'PY' &
import http.server
import json
import os
import sys

root, port, flag = sys.argv[1], int(sys.argv[2]), sys.argv[3]

class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=root, **kwargs)
    def do_GET(self):
        if self.path.split("?")[0] == "/state":
            body = json.dumps({"go": os.path.exists(flag)}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()
    def log_message(self, *args):
        pass

http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
PY
HTTP_PID=$!
sleep 0.4

echo "[HIL] Opening isolated synthetic Chrome kiosk on Odyssey G5 (2560x1440)..."
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  --user-data-dir="$TMP_PROFILE" \
  --new-window \
  --kiosk \
  --window-position=0,0 \
  --window-size=2560,1440 \
  --no-first-run \
  --no-default-browser-check \
  --disable-infobars \
  --autoplay-policy=no-user-gesture-required \
  "http://127.0.0.1:$PORT/hil_scenes.html?wait=1&t=$(date +%s)" >/dev/null 2>&1 &
CHROME_PID=$!
sleep 1.8

echo "[HIL] Launching Windows RTX 3090 live capture + independent OCR leak audit (delay_ms=$DELAY_MS)..."
ssh -i "$SSH_KEY" -o BatchMode=yes "$WIN_HOST" "powershell -NoProfile -ExecutionPolicy Bypass -Command \"
  \$ErrorActionPreference = 'Stop'
  Remove-Item -Recurse -Force 'C:\\stream\\hil_out' -ErrorAction SilentlyContinue
  \$env:SCREEN_REDACT_MODEL_DIR = 'C:\\stream\\screen-redact\\models'
  \$env:SCREEN_REDACT_CLASSIFIER_DIR = 'C:\\stream\\screen-redact\\models\\ettin_2d'
  \$env:SCREEN_REDACT_FFMPEG = (Get-Command ffmpeg).Source
  \$env:SCREEN_REDACT_CAPTURE_NAME = 'AVerMedia HD Capture GC573 1'
  \$env:SCREEN_REDACT_CAPTURE_FPS = '60'
  \$env:PYTHONUNBUFFERED = '1'
  & 'C:\\stream\\filtered-desktop\\.venv-filter\\Scripts\\python.exe' 'C:\\stream\\screen-redact\\scripts\\hil_capture_audit.py' --out-dir 'C:\\stream\\hil_out' --delay-ms $DELAY_MS --max-seconds 65
\"" | while IFS= read -r line; do
  echo "$line"
  if [[ "$line" == *"[HIL] CAPTURE_READY"* ]]; then
    touch "$GO_FLAG"
  fi
done

echo "[HIL] Pulling audit_report.json and redacted PNGs to $OUT_LOCAL..."
scp -i "$SSH_KEY" -o BatchMode=yes -r "$WIN_HOST:C:/stream/hil_out/*" "$OUT_LOCAL/" >/dev/null
ssh -i "$SSH_KEY" -o BatchMode=yes "$WIN_HOST" "powershell -NoProfile -Command \"Remove-Item -Recurse -Force 'C:\\stream\\hil_out' -ErrorAction SilentlyContinue\""

echo "[HIL] Done! Results saved in $OUT_LOCAL"
