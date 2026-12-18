"""
Convert draft/report.md into draft/report.pdf.

What this script handles (all of which Python-Markdown does not do on its own):
  - Math: \\( ... \\) inline and \\[ ... \\] display formulas are drawn as SVG
    images with matplotlib's mathtext, so no LaTeX installation is needed
  - Lists: a blank line is added before a list that follows a paragraph, and
    1-3 space indents are widened to 4, so lists and their formulas stay together
  - Code fences: the build stops with an error if a ``` block is not closed
  - Figures: ![caption](path) becomes a figure with a numbered caption
  - Tables and figures are never split across pages

Usage: python code/build_pdf.py
"""

import base64
import io
import re
import sys
from pathlib import Path

import markdown
import matplotlib
matplotlib.use("Agg")
from matplotlib import mathtext
from matplotlib.font_manager import FontProperties
from weasyprint import HTML

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

MATH_FONTSIZE = 11  # pt, close to the body text size

# LaTeX commands that matplotlib's mathtext spells differently
MATHTEXT_SWAPS = {r"\text{": r"\mathrm{", r"\le ": r"\leq ", r"\ge ": r"\geq ", r"\le}": r"\leq}"}

CSS = """
@page { size: A4; margin: 18mm 16mm; @bottom-center { content: counter(page); font-size: 9pt; } }
body { font-family: Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #111; }
h1 { font-size: 16pt; border-bottom: 1px solid #ccc; padding-bottom: 4px; }
h2 { font-size: 13pt; margin-top: 16px; page-break-after: avoid; }
h3 { font-size: 11.5pt; page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 8.5pt; page-break-inside: avoid; }
th, td { border: 1px solid #999; padding: 4px 6px; text-align: right; }
th:first-child, td:first-child { text-align: left; }
figure { margin: 10px 0; page-break-inside: avoid; }
figure img { max-width: 100%; height: auto; display: block; margin: 0 auto; }
figcaption { font-size: 9pt; color: #444; text-align: center; margin-top: 4px; }
img.math-inline { vertical-align: middle; }
div.math-display { text-align: center; margin: 8px 0; page-break-inside: avoid; }
code, pre { font-family: monospace; font-size: 9pt; background: #f5f5f5; }
pre { padding: 6px; white-space: pre-wrap; page-break-inside: avoid; }
"""

INLINE_MATH = re.compile(r"\\\((.+?)\\\)", re.S)
DISPLAY_MATH = re.compile(r"\\\[(.+?)\\\]", re.S)
LIST_ITEM = re.compile(r"^(\s*)([-*+]|\d+\.)\s")


def render_math(tex: str) -> str:
    """Draw one formula with matplotlib mathtext and return it as a base64 SVG data URI."""
    tex = " ".join(tex.split()) + " "                            # mathtext needs one line
    for old, new in MATHTEXT_SWAPS.items():
        tex = tex.replace(old, new)
    buf = io.BytesIO()
    try:
        mathtext.math_to_image(f"${tex.strip()}$", buf, prop=FontProperties(size=MATH_FONTSIZE), format="svg")
    except ValueError as err:
        sys.exit(f"ERROR: cannot draw this formula in report.md:\n  {tex.strip()}\n{err}")
    return "data:image/svg+xml;base64," + base64.b64encode(buf.getvalue()).decode()


def protect_math(md_text: str) -> tuple[str, dict]:
    """Swap formulas for placeholders so Markdown does not touch the backslashes."""
    store = {}

    def keep(kind):
        def _sub(m):
            key = f"MATHPLACEHOLDER{len(store)}X"
            store[key] = (kind, m.group(1))
            if kind == "inline":
                return key
            # Keep a display formula inside its list item: indent it like the line it starts on
            line_start = m.string.rfind("\n", 0, m.start()) + 1
            indented = m.string[line_start:m.start()].strip() == "" and m.start() > line_start
            pad = "    " if indented else ""
            return f"\n\n{pad}{key}\n\n"
        return _sub

    md_text = DISPLAY_MATH.sub(keep("display"), md_text)
    md_text = INLINE_MATH.sub(keep("inline"), md_text)
    return md_text, store


def fix_lists(md_text: str) -> str:
    """Blank line before a list that follows a paragraph; widen 1-3 space indents to 4."""
    out = []
    in_code = False
    for line in md_text.split("\n"):
        if line.strip().startswith("```"):
            in_code = not in_code
        m = LIST_ITEM.match(line)
        lead = len(line) - len(line.lstrip(" "))
        if not m and not in_code and 0 < lead < 4 and line.strip():
            line = "    " + line.lstrip()                     # text that continues a list item
        if m and not in_code:
            indent = len(m.group(1))
            if 0 < indent < 4:
                line = "    " + line.lstrip()
            prev = out[-1] if out else ""
            if prev.strip() and not LIST_ITEM.match(prev) and not prev.startswith(" "):
                out.append("")
        out.append(line)
    return "\n".join(out)


def check_code_fences(md_text: str) -> None:
    """Stop if a ``` code block is opened but never closed."""
    fences = sum(1 for line in md_text.split("\n") if line.strip().startswith("```"))
    if fences % 2:
        sys.exit("ERROR: report.md has an unclosed ``` code block. Add the closing ``` line.")


def add_figure_captions(html: str) -> str:
    """<p><img alt="X" ...></p> becomes a numbered <figure> with the alt text as caption."""
    count = 0

    def _sub(m):
        nonlocal count
        count += 1
        return f'<figure>{m.group(0)[3:-4]}<figcaption>Figure {count}. {m.group(1)}</figcaption></figure>'

    return re.sub(r'<p><img alt="([^"]*)"[^>]*></p>', _sub, html)


def restore_math(html: str, store: dict) -> str:
    """Put the rendered formulas back in place of the placeholders."""
    for key, (kind, tex) in store.items():
        uri = render_math(tex)
        if kind == "display":
            tag = f'<div class="math-display"><img src="{uri}"></div>'
            html = html.replace(f"<p>{key}</p>", tag).replace(key, tag)
        else:
            html = html.replace(key, f'<img class="math-inline" src="{uri}">')
    return html


def main() -> None:
    draft_dir = config.ROOT / "draft"
    md_path = draft_dir / "report.md"
    pdf_path = draft_dir / "report.pdf"

    md_text = md_path.read_text(encoding="utf-8")
    check_code_fences(md_text)
    md_text, store = protect_math(md_text)
    md_text = fix_lists(md_text)

    body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    body = add_figure_captions(body)
    body = restore_math(body, store)

    html_str = f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"
    # Base URL set to draft/ so ../figures/... resolves correctly
    HTML(string=html_str, base_url=str(draft_dir)).write_pdf(str(pdf_path))

    kb = pdf_path.stat().st_size / 1024
    print(f"[ok] Saved {pdf_path.relative_to(config.ROOT)} ({kb:.1f} KB, {len(store)} formulas)")


if __name__ == "__main__":
    main()
