#!/usr/bin/env python3
"""Write the speaker notes in presentation/notes.md into the formats the talk tools read.

  presentation/slides.pdfpc  text notes for pdfpc and Podium (JSON, next to slides.pdf)
  presentation/slides.pptx   PowerPoint: each PDF page as a full-slide picture, with its notes

notes.md has one section for each PDF page, in page order, headed `## <page> <slide title>`.
The script stops if the page numbers or the titles do not match slides.pdf.

Needs pdfinfo, pdftotext and pdftoppm (poppler-utils). The .pptx also needs python-pptx;
without it only the .pdfpc file is written, unless --pptx is given.

  tools/build-notes.py           # .pdfpc, and .pptx if python-pptx is installed
  tools/build-notes.py --pptx    # fail if the .pptx cannot be written
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

PRES = Path(__file__).resolve().parent.parent / "presentation"
PDF, NOTES = PRES / "slides.pdf", PRES / "notes.md"
DURATION_MIN, LAST_MIN = 20, 3
AUTHORS = "José Valdivia Agüero, Esteban Leiva Montenegro, Isaac Palma Medina"


def run(*cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def key(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def read_notes():
    """[(title, note)] in page order, checked against the page numbers and slides.pdf."""
    parts = re.split(r"^## +(\d+) +(.+?) *$", NOTES.read_text(encoding="utf-8"), flags=re.M)
    sections = [(int(n), t, body.strip()) for n, t, body in zip(parts[1::3], parts[2::3], parts[3::3])]
    pages = int(re.search(r"^Pages:\s+(\d+)", run("pdfinfo", str(PDF)), re.M)[1])
    errors = []
    if [n for n, _, _ in sections] != list(range(1, pages + 1)):
        errors.append(f"notes.md has sections {[n for n, _, _ in sections]}, slides.pdf has {pages} pages")
    for n, title, _ in sections:
        if n <= pages and key(title) not in key(run("pdftotext", "-f", str(n), "-l", str(n), str(PDF), "-")):
            errors.append(f"page {n}: title {title!r} is not on that page of slides.pdf")
    if errors:
        sys.exit("notes.md does not match slides.pdf:\n  " + "\n  ".join(errors))
    return [(t, body) for _, t, body in sections]


def write_pdfpc(notes):
    path = PDF.with_suffix(".pdfpc")
    try:  # keep settings that pdfpc or the user saved, replace only the notes
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    data.update(pdfpcFormat=2, disableMarkdown=True)
    data.setdefault("duration", DURATION_MIN)
    data.setdefault("lastMinutes", LAST_MIN)
    data["pages"] = [{"idx": i, "label": str(i + 1), "overlay": 0, "note": note}
                     for i, (_, note) in enumerate(notes)]
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{path.relative_to(PRES.parent)}: notes for {len(notes)} pages")


def write_pptx(notes):
    from pptx import Presentation
    from pptx.util import Emu, Inches

    pres = Presentation()
    pres.slide_width, pres.slide_height = Inches(13.333), Inches(7.5)  # 16:9, as the PDF
    props = pres.core_properties
    props.title = "High-Throughput Distributed LLM Inference"
    # Replace python-pptx's template metadata (its own author name) with the team.
    props.author = props.last_modified_by = AUTHORS
    props.subject = "One vLLM replica, tensor-parallel across the four GPUs of an Iris node"
    props.keywords = props.comments = ""
    props.created = props.modified = datetime.now(timezone.utc).replace(microsecond=0, tzinfo=None)
    props.revision = 1
    blank = pres.slide_layouts[6]
    with tempfile.TemporaryDirectory() as tmp:
        run("pdftoppm", "-r", "300", "-png", str(PDF), f"{tmp}/page")
        images = sorted(Path(tmp).glob("page-*.png"))
        for (title, note), image in zip(notes, images):
            slide = pres.slides.add_slide(blank)
            pic = slide.shapes.add_picture(str(image), Emu(0), Emu(0),
                                           pres.slide_width, pres.slide_height)
            pic.name = title
            pic._element.nvPicPr.cNvPr.set("descr", title)  # alt text
            slide.notes_slide.notes_text_frame.text = note
        path = PDF.with_suffix(".pptx")
        pres.save(path)
    print(f"{path.relative_to(PRES.parent)}: {len(notes)} slides with notes")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pptx", action="store_true", help="fail if python-pptx is missing")
    args = ap.parse_args()
    notes = read_notes()
    write_pdfpc(notes)
    try:
        import pptx  # noqa: F401
    except ImportError:
        if args.pptx:
            sys.exit("python-pptx is not installed: pip install python-pptx")
        print("slides.pptx not written: python-pptx is not installed (pip install python-pptx)")
        return
    write_pptx(notes)


if __name__ == "__main__":
    main()
