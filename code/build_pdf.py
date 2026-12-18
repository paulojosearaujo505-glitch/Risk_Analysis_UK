"""
Convert draft/report.md into draft/report.pdf with figures and clean styling.
Usage: python code/build_pdf.py
"""

import sys
from pathlib import Path
import markdown
from weasyprint import HTML

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #111; }
h1 { font-size: 16pt; border-bottom: 1px solid #ccc; padding-bottom: 4px; }
h2 { font-size: 13pt; margin-top: 14px; }
h3 { font-size: 11.5pt; }
img { max-width: 100%; height: auto; display: block; margin: 8px auto; }
table { border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 8.5pt; }
th, td { border: 1px solid #999; padding: 4px 6px; text-align: right; }
th:first-child, td:first-child { text-align: left; }
code, pre { font-family: monospace; font-size: 9pt; background: #f5f5f5; }
pre { padding: 6px; overflow-x: auto; }
"""


def main() -> None:
    draft_dir = config.ROOT / "draft"
    md_path = draft_dir / "report.md"
    pdf_path = draft_dir / "report.pdf"

    md_text = md_path.read_text(encoding="utf-8")
    body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])
    html_str = f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"

    # Base URL set to draft/ so ../figures/... resolves correctly
    HTML(string=html_str, base_url=str(draft_dir)).write_pdf(str(pdf_path))

    kb = pdf_path.stat().st_size / 1024
    print(f"[ok] Saved {pdf_path.relative_to(config.ROOT)} ({kb:.1f} KB)")


if __name__ == "__main__":
    main()