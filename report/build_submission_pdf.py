
from pathlib import Path
import re
from xml.sax.saxutils import escape

from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Table, TableStyle, LongTable
)

SOURCE = Path("report/submission_report.md")
OUTPUT = Path("report/submission_report.pdf")
TEMP = Path("report/submission_report_temp.pdf")

PAGE_SIZE = landscape(A4)

def inline(text):
    text = escape(text.strip())

    text = re.sub(
        r"`([^`]+)`",
        r"<font name='Courier'>\1</font>",
        text
    )
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(
        r"(?<!\*)\*([^*]+)\*(?!\*)",
        r"<i>\1</i>",
        text
    )

    return text


def build_report(scale):

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=12 * scale,
        leading=13 * scale,
        alignment=TA_LEFT,
        spaceAfter=3 * scale
    ))

    styles.add(ParagraphStyle(
        name="Section",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=9.5 * scale,
        leading=11 * scale,
        spaceBefore=3 * scale,
        spaceAfter=1.5 * scale,
        keepWithNext=True
    ))

    styles.add(ParagraphStyle(
        name="Subsection",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=8 * scale,
        leading=9 * scale,
        spaceBefore=2 * scale,
        spaceAfter=1 * scale,
        keepWithNext=True
    ))

    styles.add(ParagraphStyle(
        name="BodySmall",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=7.4 * scale,
        leading=8.3 * scale,
        spaceAfter=1.5 * scale,
        alignment=TA_LEFT
    ))

    styles.add(ParagraphStyle(
        name="TableSmall",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=6.3 * scale,
        leading=7 * scale,
        spaceAfter=0
    ))

    styles.add(ParagraphStyle(
        name="TableHead",
        parent=styles["BodyText"],
        fontName="Helvetica-Bold",
        fontSize=6.5 * scale,
        leading=7.2 * scale,
        textColor=colors.white
    ))

    text = SOURCE.read_text(encoding="utf-8-sig")
    lines = text.splitlines()

    story = []
    i = 0

    while i < len(lines):

        line = lines[i].strip()

        if not line:
            i += 1
            continue

        # Markdown tables
        if line.startswith("|"):

            raw_rows = []

            while (
                i < len(lines)
                and lines[i].strip().startswith("|")
            ):
                cells = [
                    c.strip()
                    for c in lines[i].strip().strip("|").split("|")
                ]

                if not all(
                    re.fullmatch(r":?-{3,}:?", c or "-")
                    for c in cells
                ):
                    raw_rows.append(cells)

                i += 1

            if raw_rows:

                ncols = max(len(r) for r in raw_rows)

                raw_rows = [
                    r + [""] * (ncols - len(r))
                    for r in raw_rows
                ]

                data = []

                for ri, row in enumerate(raw_rows):

                    style = (
                        "TableHead"
                        if ri == 0
                        else "TableSmall"
                    )

                    data.append([
                        Paragraph(inline(cell), styles[style])
                        for cell in row
                    ])

                available = PAGE_SIZE[0] - 16 * mm

                weights = []

                for col in range(ncols):

                    maxlen = max(
                        len(re.sub(r"<[^>]+>", "", row[col]))
                        for row in raw_rows
                    )

                    weights.append(max(8, min(maxlen, 45)))

                total = sum(weights)

                widths = [
                    available * w / total
                    for w in weights
                ]

                table = LongTable(
                    data,
                    colWidths=widths,
                    repeatRows=1,
                    hAlign="LEFT",
                    splitByRow=1
                )

                table.setStyle(TableStyle([
                    (
                        "BACKGROUND",
                        (0, 0), (-1, 0),
                        colors.HexColor("#26384A")
                    ),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    (
                        "GRID",
                        (0, 0), (-1, -1),
                        0.25,
                        colors.HexColor("#AAB4BE")
                    ),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 2),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                    ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
                    (
                        "ROWBACKGROUNDS",
                        (0, 1), (-1, -1),
                        [
                            colors.white,
                            colors.HexColor("#F1F4F7")
                        ]
                    )
                ]))

                story.extend([
                    table,
                    Spacer(1, 1 * mm * scale)
                ])

            continue

        # Headings and paragraphs
        if line.startswith("# "):

            story.append(
                Paragraph(
                    inline(line[2:]),
                    styles["ReportTitle"]
                )
            )

        elif line.startswith("## "):

            story.append(
                Paragraph(
                    inline(line[3:]),
                    styles["Section"]
                )
            )

        elif line.startswith("### "):

            story.append(
                Paragraph(
                    inline(line[4:]),
                    styles["Subsection"]
                )
            )

        elif re.match(r"^\d+\.\s+", line):

            content = re.sub(r"^\d+\.\s+", "", line)

            story.append(
                Paragraph(
                    "• " + inline(content),
                    styles["BodySmall"]
                )
            )

        elif line.startswith("- "):

            story.append(
                Paragraph(
                    "• " + inline(line[2:]),
                    styles["BodySmall"]
                )
            )

        else:

            story.append(
                Paragraph(
                    inline(line),
                    styles["BodySmall"]
                )
            )

        i += 1

    doc = SimpleDocTemplate(
        str(TEMP),
        pagesize=PAGE_SIZE,
        rightMargin=8 * mm,
        leftMargin=8 * mm,
        topMargin=7 * mm,
        bottomMargin=7 * mm,
        title="The Relay - LLM Reliability and Retrieval Experiment",
        author=""
    )

    doc.build(story)

    return len(PdfReader(str(TEMP)).pages)


def main():

    if not SOURCE.exists():
        raise FileNotFoundError(
            f"Source Markdown not found: {SOURCE}"
        )

    # Try progressively smaller formatting until exactly 2 pages.
    scales = [
        round(1.0 - i * 0.025, 3)
        for i in range(17)
    ]

    for scale in scales:

        pages = build_report(scale)

        print(
            f"Testing scale: {scale} | Pages: {pages}"
        )

        if pages == 2:

            TEMP.replace(OUTPUT)

            print("\nSUCCESS: Exactly 2 pages generated.")
            print("Created:", OUTPUT)
            print("Bytes:", OUTPUT.stat().st_size)
            print("Page count:", pages)

            return

    if TEMP.exists():
        TEMP.unlink()

    raise RuntimeError(
        "Could not fit the complete report into exactly "
        "2 pages without further layout changes."
    )


if __name__ == "__main__":
    main()
