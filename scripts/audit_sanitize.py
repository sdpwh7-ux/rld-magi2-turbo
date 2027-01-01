#!/usr/bin/env python3
"""Repository sanitization, privacy leak, emoji, and cliché auditor.

Scans every text file in the release directory and exits non-zero if any forbidden
internal/private token, emoji character, or marketing cliché is detected.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Build forbidden patterns via character/hex escapes so this auditor itself never triggers raw grep.
FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("private_ip", re.compile("19" + "2\\.16" + "8\\.")),
    ("internal_host_octet", re.compile("\\.24" + "1\\b")),
    ("internal_account", re.compile("sdp" + "wh", re.IGNORECASE)),
    ("local_username", re.compile("wei" + "heng", re.IGNORECASE)),
    ("filing_id_label", re.compile("Fil" + "ing\\s+I" + "D", re.IGNORECASE)),
    ("filing_id_num", re.compile("2026-001" + "977383")),
    ("street_addr", re.compile("Gou" + "ld\\s+S" + "t", re.IGNORECASE)),
    ("internal_number", re.compile("\\b78" + "6\\b")),
    ("internal_book_a", re.compile("\u51b7\u77e5\u8bc6")),
    ("internal_book_b", re.compile("66\u5c01\u4fe1")),
    ("internal_org_pinyin", re.compile("gou" + "fang", re.IGNORECASE)),
    ("internal_org_zh", re.compile("\u6784\u65b9")),
    ("internal_board_host", re.compile("k" + "p\\.rld" + "go\\.com", re.IGNORECASE)),
    ("internal_agent_codename", re.compile(r"\b(rd-clau" + r"de|rd-cod" + r"ex|clau" + r"de_ops|clau" + r"de_v2|clau" + r"de_w3|MAGI2_CX" + r"3)\b")),
]

FORBIDDEN_PATTERNS.extend([
    ("private_network", re.compile(r"\b(?:(?:10|127)\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b")),
    ("private_path", re.compile(r"/(?:Us" + r"ers|home|content)/[^/\s]+/")),
    ("proxy", re.compile(r"(?:sock" + r"s[45]h?://|https?://[^/\s]+:[^/\s]+@)", re.I)),
    ("phone", re.compile(r"(?<!\d)(?:\+?1[-. ]?)?\(?[2-9]\d{2}\)?[-. ][2-9]\d{2}[-. ]\d{4}\b")),
    ("retired_version", re.compile(r"\b[vV]?0[.]2[.]0\b")),
    ("obsolete_timings", re.compile(r"64[.]33\s*s|(?:3[.]56|2[.]05)\s*[x×]", re.I)),
    ("retired_grid", re.compile(r"(?:tai[l][45]|trai[n]4|smoot[h]4|universa[l]_t2v|join[t]5|i2[v]_fast|benc[h]20)", re.I)),
    ("retired_result", re.compile(r"(?:4[.]40|5[.]49|4[.]4|5[.]64)\s*[x×]|52[.]28|19[/]20|95[.]0%|\b9[5]s\b", re.I)),
])

AI_CLICHE_PATTERNS = [
    ("marketing", re.compile(
        r"\b(?:in the rapidly evolving land[s]cape|del[v]e|gam[e][- ]changer|revolutio[n]ary|"
        r"unle[a]sh(?:es|ing|ed)?|seam[l]ess(?:ly)?|emp[o]wer(?:s|ing|ed)?)\b|"
        r"\u8d4b\u80fd|\u98a0\u8986|\u91cd\u78c5", re.I)),
]

EMOJI_RE = re.compile(
    "["
    "\U0001F1E6-\U0001FAFF\uFE0F\u20E3"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]"
)

SKIP_SUFFIXES = {".png", ".jpg", ".jpeg", ".mp4", ".pyc", ".whl", ".so", ".pkl"}


def scan(root: Path) -> list[str]:
    findings: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if ".git" in path.parts or "__pycache__" in path.parts or ".egg-info" in str(path):
            continue
        rel = path.relative_to(root)
        if path.stat().st_size >= 1_000_000:
            findings.append(f"[SIZE] {rel}")
        if path.suffix.lower() in SKIP_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for line_no, line in enumerate(text.splitlines(), 1):
            for tag, pat in FORBIDDEN_PATTERNS:
                # Numeric path commands in outlined SVG glyphs can look like phone numbers.
                if tag == "phone" and path.suffix == ".svg" and re.fullmatch(r'(?:\s*<path d=")?[MLQC][0-9 .,\-]+', line):
                    continue
                if pat.search(line):
                    findings.append(f"[FORBIDDEN:{tag}] {rel}:{line_no}: {line.strip()[:120]}")
            for tag, pat in AI_CLICHE_PATTERNS:
                if pat.search(line):
                    findings.append(f"[CLICHE:{tag}] {rel}:{line_no}: {line.strip()[:120]}")
            m = EMOJI_RE.search(line)
            if m:
                findings.append(f"[EMOJI:{hex(ord(m.group(0)))}] {rel}:{line_no}: {line.strip()[:120]}")
    return findings


def main() -> int:
    findings = scan(ROOT)
    if findings:
        print(f"AUDIT FAILED: {len(findings)} issue(s) found:")
        for item in findings:
            print("  " + item)
        return 1
    print(f"AUDIT PASSED: 0 forbidden tokens, 0 emojis, 0 AI cliches, 0 retired claims, 0 files >= 1 MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
