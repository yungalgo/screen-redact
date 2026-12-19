from pathlib import Path

from screen_redact.floor import (
    load_blocklist,
    luhn_valid,
    scan_line_floor,
    scan_screen_floor,
)
from screen_redact.types import OcrLine, Region


def test_floor_catches_all_unambiguous_secrets():
    stripe_key = "sk_" + "live_1234567890abcdef1234"
    cases = [
        ("OPENAI_API_KEY=" + "sk-" + "proj-abcdef1234567890ABCD", "sk-" + "proj-abcdef1234567890ABCD"),
        ("STRIPE_SECRET=" + stripe_key, stripe_key),
        ("GITHUB_TOKEN=" + "ghp" + "_1234567890abcdefghij1234567890", "ghp" + "_1234567890abcdefghij1234567890"),
        ("AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE", "AKIAIOSFODNN7EXAMPLE"),
        ("postgres://app_prod:SuperSecretPass9@db.internal:5432/prod", "SuperSecretPass9"),
        ("Authorization: Bearer trial-12345678", "trial-12345678"),
        ("Contact: alice.kim+billing@northstar.io", "alice.kim+billing@northstar.io"),
        ("Password: Cedar!429xyz", "Cedar!429xyz"),
    ]
    for line, expected in cases:
        spans = scan_line_floor(0, line)
        matched = [line[s.start : s.end] for s in spans]
        assert expected in matched, f"Expected {expected!r} in {matched!r} for line {line!r}"

    # File paths stay visible by default (2-category policy), and optional redact_home_paths=True works.
    path_line = "Saved to /Users/yungalgo/Desktop/project.txt"
    assert scan_line_floor(0, path_line) == []
    opt_spans = scan_line_floor(0, path_line, redact_home_paths=True)
    assert [path_line[s.start : s.end] for s in opt_spans] == ["yungalgo"]


def test_floor_zero_false_positives_on_code_and_ui():
    clean_lines = [
        "final class AppModel: ObservableObject {",
        "private let coordinator = CaptureCoordinator()",
        "export function HeroSection({ frameRate }: HeroSectionProps) {",
        "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae",
        "trace_id=f47ac10b-58cc-4372-a567-0e02b2c3d479",
        "Sat Dec 19 4:15 PM • Worked for 2m 56s",
        "password = os.environ.get('DB_PASS', None)",
        "const url = 'http://127.0.0.1:3000/api/health';",
        "/Users/Shared/Public/README.md",
        "0000 0000 0000 0000",
    ]
    for line in clean_lines:
        spans = scan_line_floor(0, line)
        assert spans == [], f"Unexpected false positive on {line!r}: {spans}"


def test_floor_multiline_pem_and_blocklist(tmp_path: Path):
    bl_file = tmp_path / "blocklist.txt"
    bl_file.write_text("# comment\nMyRealHomeStreet\n", encoding="utf-8")
    bl = load_blocklist(bl_file)

    lines = [
        OcrLine(Region(10, 10, 300, 20), "cat ~/.ssh/id_ed25519", 0.99),
        OcrLine(Region(10, 40, 300, 20), "-----BEGIN OPENSSH PRIVATE KEY-----", 0.99),
        OcrLine(Region(10, 70, 300, 20), "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAA", 0.99),
        OcrLine(Region(10, 100, 300, 20), "-----END OPENSSH PRIVATE KEY-----", 0.99),
        OcrLine(Region(10, 130, 300, 20), "Normal code line", 0.99),
        OcrLine(Region(10, 160, 300, 20), "Delivery to myrealhomestreet today", 0.99),
    ]
    spans = scan_screen_floor(lines, blocklist=bl)
    flagged_lines = {s.line_index for s in spans}
    assert flagged_lines == {1, 2, 3, 5}


def test_luhn_validation():
    assert luhn_valid("4242424242424242")
    assert not luhn_valid("4242424242424243")
    assert not luhn_valid("0000000000000000")
