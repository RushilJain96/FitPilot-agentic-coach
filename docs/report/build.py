"""Build the report: report.md -> report.html -> FitPilot_Report.pdf.

    uv run python docs/report/build.py

Uses markdown-it-py (already installed with rich) and a headless Edge or Chrome to print the PDF, so
no extra dependency is needed. A screenshot that is not in screenshots/ yet is drawn as a labelled
placeholder box, so the PDF can be built before every screenshot exists.
"""
from __future__ import annotations

import base64
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from markdown_it import MarkdownIt

HERE = Path(__file__).resolve().parent
SRC, HTML, PDF = HERE / "report.md", HERE / "report.html", HERE / "FitPilot_Report.pdf"
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "msedge", "google-chrome", "chromium", "chrome"]

CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
body { font-family: "Segoe UI", Helvetica, Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #191919; }
h1 { font-size: 30pt; margin: 0 0 6pt; }
h2 { font-size: 15pt; margin: 22pt 0 6pt; padding-bottom: 3pt; border-bottom: 1.5px solid #257de0; break-after: avoid; }
h3 { font-size: 12pt; margin: 14pt 0 4pt; break-after: avoid; }
p, li { orphans: 3; widows: 3; }
ul, ol { padding-left: 18pt; margin: 4pt 0 8pt; }
li { margin: 2pt 0; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font-size: 9pt; break-inside: auto; }
th, td { border: 1px solid #d4d4d4; padding: 4pt 5pt; vertical-align: top; text-align: left; }
th { background: #f2f5fa; }
tr { break-inside: avoid; }
code { font-family: Consolas, "Cascadia Mono", monospace; font-size: 8.8pt; background: #f4f4f4; padding: 0 2pt; border-radius: 2pt; }
pre { background: #f7f7f7; border: 1px solid #e2e2e2; border-radius: 4pt; padding: 7pt 9pt; font-size: 8pt;
      line-height: 1.35; white-space: pre-wrap; break-inside: avoid; }
pre code { background: none; padding: 0; font-size: 8pt; }
img { max-width: 100%; display: block; margin: 8pt auto 2pt; break-inside: avoid; }
p > em:only-child { display: block; text-align: center; color: #555; font-size: 9pt; margin-bottom: 8pt; }
hr { border: none; break-after: page; margin: 0; }
.cover { height: 250mm; display: flex; flex-direction: column; justify-content: center; break-after: page; }
.cover h2 { border: none; font-size: 17pt; font-weight: 500; color: #257de0; margin-top: 0; }
.cover p { font-size: 11.5pt; color: #444; margin: 4pt 0; }
.placeholder { border: 2px dashed #b0b0b0; border-radius: 6pt; color: #777; text-align: center; padding: 34pt 12pt;
               margin: 8pt 0 2pt; font-size: 10pt; break-inside: avoid; }
"""


MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".svg": "image/svg+xml",
        ".gif": "image/gif", ".webp": "image/webp"}


def _images(html: str) -> str:
    """Local images are embedded (the HTML is self-contained); missing ones become a dashed box naming the
    file to add."""
    def repl(m: re.Match) -> str:
        src, alt = m.group(1), m.group(2)
        if src.startswith(("http", "data:")):
            return m.group(0)
        path = (BASE / src).resolve()
        if not path.exists():
            return f'<div class="placeholder">Screenshot to add: <code>docs/report/{src}</code><br>{alt}</div>'
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'<img src="data:{MIME.get(path.suffix.lower(), "application/octet-stream")};base64,{data}" alt="{alt}">'
    return re.sub(r'<img src="([^"]+)" alt="([^"]*)"[^>]*>', repl, html)


BASE = HERE   # folder that image paths in the Markdown are relative to


def build_html() -> None:
    md = MarkdownIt("commonmark", {"html": True, "typographer": True}).enable("table")
    body = _images(md.render(SRC.read_text(encoding="utf-8")))
    HTML.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>FitPilot report</title>"
                    f"<style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")


def find_browser() -> str | None:
    for b in BROWSERS:
        path = shutil.which(b) or (b if Path(b).exists() else None)
        if path:
            return path
    return None


def build_pdf() -> bool:
    browser = find_browser()
    if browser is None:
        print("No Edge or Chrome found: open report.html in a browser and print it to PDF.")
        return False
    PDF.unlink(missing_ok=True)
    # a persistent throw-away profile: Edge's launcher can return before the printing process has finished
    prof = Path(tempfile.gettempdir()) / "fitpilot-report-browser"
    subprocess.run([browser, "--headless=new", "--disable-gpu", f"--user-data-dir={prof}",
                    "--no-pdf-header-footer", f"--print-to-pdf={PDF}", HTML.as_uri()],
                   check=False, timeout=180, capture_output=True)
    for _ in range(60):                          # wait up to a minute for the file to appear
        if PDF.exists() and PDF.stat().st_size > 0:
            time.sleep(1)
            return True
        time.sleep(1)
    return False


if __name__ == "__main__":
    # optional: build another Markdown file, e.g.  build.py docs/DEMO.md  -> docs/DEMO.html / docs/DEMO.pdf
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args:
        SRC = Path(args[0]).resolve()
        BASE, HTML, PDF = SRC.parent, SRC.with_suffix(".html"), SRC.with_suffix(".pdf")
    build_html()
    print(f"HTML: {HTML}")
    if "--html-only" not in sys.argv:
        print(f"PDF:  {PDF}" if build_pdf() else "PDF not built")
