"""CSV and PDF report generation."""
from __future__ import annotations

import csv
import io
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import config

CSV_FIELDS = [
    ("inspection_id", "Inspection ID"), ("inspected_at", "Date/Time"), ("image_filename", "Image"),
    ("product_category", "Product category"), ("prediction_status", "Final status"),
    ("defect_category", "Defect category"), ("anomaly_score", "Anomaly score"),
    ("threshold", "Decision threshold"), ("defect_count", "Defect count"),
]


def csv_bytes(records: list[dict]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow([config.PROJECT_NAME])
    w.writerow([h for _, h in CSV_FIELDS])
    for r in records:
        # prefix text starting with spreadsheet formula characters to prevent CSV injection
        row = []
        for k, _ in CSV_FIELDS:
            v = r[k]
            if isinstance(v, str) and v[:1] in ("=", "+", "-", "@"):
                v = "'" + v
            row.append(v)
        w.writerow(row)
    return buf.getvalue().encode("utf-8-sig")


def _fit_image(path: Path, max_w: float, max_h: float):
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
    s = min(max_w / w, max_h / h)
    return RLImage(str(path), width=w * s, height=h * s)


def pdf_bytes(rec: dict) -> bytes:
    styles = getSampleStyleSheet()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm,
                            title=f"Inspection report #{rec['inspection_id']}")
    status = rec["prediction_status"]
    status_color = {"DEFECTIVE": colors.HexColor("#d92d3a"), "NON-DEFECTIVE": colors.HexColor("#1f9d55"),
                    "UNCERTAIN": colors.HexColor("#c79100")}[status]

    story = [Paragraph(config.PROJECT_NAME, styles["Title"]),
             Paragraph("Inspection Report", styles["Heading2"]), Spacer(1, 4 * mm)]

    def esc(s):
        return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    rows = [
        ["Inspection ID", f"#{rec['inspection_id']}"],
        ["Date / time", rec["inspected_at"].replace("T", " ")],
        ["Image file", Paragraph(esc(rec["image_filename"]), styles["BodyText"])],
        ["Product category", rec["product_category"]],
        ["Detection result", status],
        ["Defect category", rec["defect_category"]],
        ["Anomaly score", f"{rec['anomaly_score']:.4f}"],
        ["Decision threshold", f"{rec['threshold']:.4f}"],
        ["Defect count", str(rec["defect_count"])],
        ["Final inspection status", status],
    ]
    t = Table(rows, colWidths=[55 * mm, 110 * mm])
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef2f7")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("TEXTCOLOR", (1, 4), (1, 4), status_color), ("TEXTCOLOR", (1, 9), (1, 9), status_color),
        ("FONTNAME", (1, 9), (1, 9), "Helvetica-Bold"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story += [t, Spacer(1, 6 * mm)]

    imgs = []
    for label, rel in (("Uploaded image", rec["stored_image_path"]), ("Annotated image", rec["annotated_image_path"])):
        p = config.BASE_DIR / rel
        if p.exists():
            imgs.append([Paragraph(f"<b>{label}</b>", styles["BodyText"]), _fit_image(p, 80 * mm, 80 * mm)])
    if imgs:
        it = Table([[c[0] for c in imgs], [c[1] for c in imgs]], colWidths=[82 * mm] * len(imgs))
        it.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.append(it)

    story += [Spacer(1, 6 * mm), Paragraph(
        "Note: the anomaly score is a nearest-neighbour feature distance produced by a PatchCore model "
        "trained only on defect-free images. It is not a probability. The model localises anomalies but "
        "does not classify defect types.", styles["Italic"])]
    doc.build(story)
    return buf.getvalue()
