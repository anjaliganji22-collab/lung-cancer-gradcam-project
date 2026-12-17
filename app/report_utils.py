"""Generate downloadable one-click PDF summary reports using ReportLab."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _pil_to_rl_image(pil_img: Image.Image, max_width_in: float, max_height_in: float) -> RLImage:
    """Convert a PIL image into a scaled ReportLab flowable Image."""
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="PNG")
    buf.seek(0)

    w, h = pil_img.size
    aspect = h / max(w, 1)
    width = max_width_in * inch
    height = width * aspect
    if height > max_height_in * inch:
        height = max_height_in * inch
        width = height / max(aspect, 1e-6)
    return RLImage(buf, width=width, height=height)


def build_pdf_report(
    clinician_name: str,
    clinician_role: str,
    patient_info: dict[str, Any],
    risk_result: dict[str, Any],
    scan_name: str,
    model_label: str,
    predicted_class: str,
    confidence: float,
    prob_map: dict[str, float],
    ct_image: Image.Image,
    xai_image: Image.Image,
    doctor_notes: str = "",
) -> bytes:
    """Build a single-click PDF summary report and return its raw bytes."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.5 * inch,
        bottomMargin=0.5 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=16,
        spaceAfter=4,
        textColor=colors.HexColor("#0F2942"),
    )
    section_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=11.5,
        spaceBefore=8,
        spaceAfter=4,
        textColor=colors.HexColor("#1B4965"),
    )
    body_style = ParagraphStyle(
        "BodySmall",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13,
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontSize=8.2,
        leading=11,
        textColor=colors.HexColor("#7A2E00"),
        backColor=colors.HexColor("#FFF3CD"),
        borderPadding=6,
    )

    story: list[Any] = []
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    story.append(Paragraph("Lung Cancer Detection Using Grad-CAM — Report", title_style))
    story.append(
        Paragraph(
            f"Generated: {timestamp} | Clinician: {clinician_name} ({clinician_role}) | Scan: {scan_name}",
            body_style,
        )
    )
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            "<b>EDUCATIONAL RESEARCH PROTOTYPE DISCLAIMER:</b> This report is produced by an "
            "experimental deep learning prototype and is not a clinical diagnosis. All findings "
            "must be reviewed by a qualified radiologist or pulmonologist.",
            disclaimer_style,
        )
    )

    story.append(Paragraph("1. Patient Details & Baseline Risk Assessment", section_style))
    patient_table_data = [
        ["Patient ID / Name", str(patient_info.get("patient_id", "N/A")), "Age", str(patient_info.get("age", "N/A"))],
        [
            "Smoker",
            "Yes" if patient_info.get("is_smoker") else "No",
            "Smoking Years",
            str(patient_info.get("smoking_years", 0)),
        ],
        [
            "Family History",
            "Yes" if patient_info.get("family_history") else "No",
            "Baseline Risk",
            f"{risk_result['risk_level']} ({risk_result['risk_score']}/100)",
        ],
    ]
    patient_table = Table(patient_table_data, colWidths=[1.45 * inch, 2.0 * inch, 1.35 * inch, 2.3 * inch])
    patient_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EEF4F8")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#EEF4F8")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(patient_table)
    story.append(Spacer(1, 4))
    story.append(Paragraph(f"<b>Risk Factors:</b> {risk_result['factors_summary']}", body_style))

    story.append(Paragraph("2. Model Prediction & Class Probabilities", section_style))
    probs_str = " | ".join(f"{cls}: {prob * 100:.2f}%" for cls, prob in prob_map.items())
    pred_table_data = [
        ["Model", model_label, "Predicted Class", f"{predicted_class} ({confidence * 100:.2f}%)"],
        ["Class Probabilities", probs_str, "", ""],
    ]
    pred_table = Table(pred_table_data, colWidths=[1.35 * inch, 2.1 * inch, 1.35 * inch, 2.3 * inch])
    pred_table.setStyle(
        TableStyle(
            [
                ("SPAN", (1, 1), (3, 1)),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EEF4F8")),
                ("BACKGROUND", (2, 0), (2, 0), colors.HexColor("#EEF4F8")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(pred_table)

    story.append(Paragraph("3. CT Slice & 3-Method XAI Heatmaps", section_style))
    ct_flowable = _pil_to_rl_image(ct_image, max_width_in=2.1, max_height_in=2.1)
    xai_flowable = _pil_to_rl_image(xai_image, max_width_in=4.8, max_height_in=2.1)
    img_table = Table(
        [
            [Paragraph("<b>Input CT Slice</b>", body_style), Paragraph("<b>Grad-CAM | Grad-CAM++ | Score-CAM</b>", body_style)],
            [ct_flowable, xai_flowable],
        ],
        colWidths=[2.2 * inch, 4.9 * inch],
    )
    img_table.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(img_table)

    story.append(Paragraph("4. Clinician Notes & Follow-Up Suggestion", section_style))
    notes_text = doctor_notes.strip() if doctor_notes.strip() else "No additional clinician notes recorded."
    story.append(Paragraph(notes_text.replace("\n", "<br/>"), body_style))

    doc.build(story)
    return buffer.getvalue()
