"""Security check and clean reproducible zip packager for Case 4 submission."""
from __future__ import annotations

import os
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXCLUDE_DIRS = {".venv", "__pycache__", ".pytest_cache", ".git", "hw_refs"}
SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{30,}"),
]


def scan_for_secrets() -> list[str]:
    hits: list[str] = []
    for path in ROOT.rglob("*"):
        if any(part in EXCLUDE_DIRS for part in path.parts):
            continue
        if not path.is_file():
            continue
        if path.suffix.lower() in {".pdf", ".png", ".zip", ".pyc"}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for pat in SECRET_PATTERNS:
            if pat.search(text):
                hits.append(str(path.relative_to(ROOT)))
                break
    return hits


def build_zip(out_zip: Path) -> int:
    count = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(ROOT.rglob("*")):
            if any(part in EXCLUDE_DIRS for part in path.parts):
                continue
            if path.is_dir():
                continue
            if path.resolve() == out_zip.resolve():
                continue
            if path.name.startswith(".") or path.suffix in {".aux", ".log", ".out", ".toc", ".fls", ".fdb_latexmk"}:
                continue
            if path.parent.name == "report" and path.suffix == ".pdf":
                continue
            arcname = Path("SA26010030_刘清源_最优控制案例4_可复现包") / path.relative_to(ROOT)
            zf.write(path, arcname=str(arcname))
            count += 1
    return count


def main() -> None:
    hits = scan_for_secrets()
    if hits:
        print("SECURITY FAILURE: potential API key found in:", hits, file=sys.stderr)
        sys.exit(2)
    print("Security scan PASSED: 0 API keys or secrets detected.")

    out_zip = ROOT / "SA26010030+刘清源+大作业_可复现代码包.zip"
    n = build_zip(out_zip)
    size_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"Packaged {n} files -> {out_zip} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
