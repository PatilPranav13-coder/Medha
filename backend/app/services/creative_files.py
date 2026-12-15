"""Render authored text in memory. No HTML, external templates or remote resources."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re
import textwrap
from threading import Lock

from fastapi import HTTPException

TYPES = {
    "pdf": "application/pdf",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
_pdf_lock = Lock()


def sections(text: str) -> list[tuple[str, list[str]]]:
    """Markdown headings begin sections. Preserve indentation and literal code."""
    result = []
    heading, lines, code = "", [], False
    for line in text.expandtabs(4).splitlines():
        if line.strip().startswith("```"):
            code = not code
            continue
        found = None if code else re.fullmatch(r"#{1,6}\s+(.+)", line)
        if found:
            if heading or lines:
                result.append((heading, lines))
            heading, lines = found[1], []
        elif line.strip():
            lines.append(line)
    if heading or lines:
        result.append((heading, lines))
    if not result or len(result) > 64 or sum(len(v) for _, v in result) > 600:
        raise HTTPException(422, "Use 1–64 sections and at most 600 nonblank lines.")
    return result


def _word(title: str, content: list, out: BytesIO) -> None:
    from docx import Document
    from docx.shared import Pt, RGBColor

    doc = Document()
    doc.core_properties.title = title
    doc.core_properties.author = "Medha"
    doc.styles["Normal"].font.size = Pt(11)
    doc.styles["Heading 1"].font.color.rgb = RGBColor.from_string("006E63")
    doc.add_heading(title, 0)
    for heading, lines in content:
        if heading:
            doc.add_heading(heading, 1)
        for line in lines:
            if line.startswith(("- ", "* ")):
                doc.add_paragraph(line[2:], style="List Bullet")
            else:
                doc.add_paragraph(line)
    doc.save(out)


def _deck(title: str, content: list, out: BytesIO) -> None:
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.util import Inches, Pt

    deck = Presentation()
    deck.core_properties.title = title
    deck.core_properties.author = "Medha"
    deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)
    blank = deck.slide_layouts[6]

    def slide(heading: str, body: list[str], cover: bool = False) -> None:
        if len(deck.slides) >= 64:
            raise HTTPException(422, "The deck exceeds 64 slides. Split it into shorter topics.")
        page = deck.slides.add_slide(blank)
        page.background.fill.solid()
        page.background.fill.fore_color.rgb = RGBColor.from_string("102F34" if cover else "F6FAF9")

        def box(y: float, height: float, text: str, size: int, color: str, bold: bool = False) -> None:
            frame = page.shapes.add_textbox(Inches(.8), Inches(y), Inches(11.7), Inches(height)).text_frame
            frame.word_wrap = True
            frame.auto_size = None
            frame.text = text
            for p in frame.paragraphs:
                p.font.name, p.font.size, p.font.bold = "Calibri", Pt(size), bold
                p.font.color.rgb = RGBColor.from_string(color)
                p.space_after = Pt(5)

        box(.45, .45, f"MEDHA    /    {len(deck.slides):02d}", 14, "77E7C2" if cover else "00705F", True)
        if cover:
            box(2.0, 4.6, heading, 38 if len(heading) <= 54 else 31, "FFFFFF", True)
        else:
            box(1.03, 1.43, heading, 27 if len(heading) < 55 else 21, "112F34", True)
            box(2.56, 4.55, "\n".join(body), 19, "244953")

    slide(title, [], True)
    for heading, lines in content:
        if len(heading) > 90:
            lines = [heading, *lines]
            heading = ""
        wrapped = [part for line in lines for part in textwrap.wrap(
            line, width=62, replace_whitespace=False, drop_whitespace=False)]
        for start in range(0, max(1, len(wrapped)), 8):
            slide(heading or "Overview", wrapped[start:start+8])
    deck.save(out)


def _pdf(title: str, content: list, out: BytesIO) -> None:
    import reportlab
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen.canvas import Canvas

    # ReportLab registers fonts process-wide. Serialize the per-document subsets.
    with _pdf_lock:
        family = "MedhaVera"
        if family not in pdfmetrics.getRegisteredFontNames():
            font_path = Path(reportlab.__file__).parent / "fonts" / "Vera.ttf"
            pdfmetrics.registerFont(TTFont(family, str(font_path)))
        glyphs = pdfmetrics.getFont(family).face.charWidths
        pdf = Canvas(out, pagesize=A4, pageCompression=1)
        pdf.setTitle(title)
        pdf.setAuthor("Medha")
        width, height = A4

        def page() -> float:
            pdf.setFillColorRGB(.01, .4, .36)
            pdf.setFont(family, 10)
            pdf.drawString(48, height-44, "MEDHA")
            pdf.drawRightString(width-48, height-44, f"{pdf.getPageNumber():02d}")
            pdf.setStrokeColorRGB(.73, .83, .82)
            pdf.line(48, height-56, width-48, height-56)
            return height-90

        y = page()
        for heading, lines in [(title, []), *content]:
            for value, size in [(heading, 21 if not lines else 15), *((v, 11) for v in lines)]:
                if not value:
                    continue
                if any(ord(char) not in glyphs for char in value):
                    raise HTTPException(422, "This PDF font lacks some characters. Export Word to preserve them.")
                # Measure one character at a time so long code lines remain bounded.
                start = 0
                while start < len(value):
                    end, space, used = start, start, 0.
                    while end < len(value):
                        used += glyphs[ord(value[end])] * size / 1000
                        if used > width-96:
                            break
                        end += 1
                        if value[end-1] == " ":
                            space = end
                    if end < len(value) and space > start:
                        end = space
                    if y < 52:
                        pdf.showPage()
                        y = page()
                    pdf.setFont(family, size)
                    pdf.setFillColorRGB(.08, .19, .23)
                    pdf.drawString(48, y, value[start:end])
                    y -= size * 1.42
                    start = end
                y -= 6
        pdf.save()


def render(kind: str, title: str, text: str) -> bytes:
    data = BytesIO()
    {"docx": _word, "pptx": _deck, "pdf": _pdf}[kind](title, sections(text), data)
    return data.getvalue()
