"""Generate polished FINAL_SENTINEL_REPORT.pdf with real annotated frame images."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from sentinel.app.config import PROJECT_ROOT


def build_pdf() -> Path:
    out_pdf = PROJECT_ROOT / "FINAL_SENTINEL_REPORT.pdf"
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title="Sentinel Final Technical Report",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Title"],
        fontSize=22,
        leading=26,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=6,
    )
    sub_style = ParagraphStyle(
        "DocSub",
        parent=styles["Normal"],
        fontSize=10.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=16,
    )
    h1 = ParagraphStyle(
        "H1",
        parent=styles["Heading1"],
        fontSize=13,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=14,
        spaceAfter=6,
    )
    body = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=6,
    )

    story = []
    story.append(Paragraph("SENTINEL — Final Technical Report", title_style))
    story.append(
        Paragraph(
            "Video-First Context-Aware Drone Security Analyst | FlytBase Agentic AI Engineer Assignment | 29 Dec 2026",
            sub_style,
        )
    )

    story.append(Paragraph("1. Executive Summary", h1))
    story.append(
        Paragraph(
            "Sentinel is a modular, video-first drone security analyst prototype that ingests real video footage, "
            "extracts frames via OpenCV, executes pretrained Ultralytics YOLO11n object detection, maps detections "
            "into validated Frame/Observation contracts, and connects them into an unchanged deterministic "
            "intelligence engine (temporal correlation, event memory, lifecycle state machine, Security Pressure "
            "Score, Evidence Confidence Score, evidence bundles, and rule-based alerts), presented through a modern "
            "dark Security Operations Center (SOC) Streamlit dashboard.",
            body,
        )
    )

    story.append(Paragraph("2. Architecture & Protected Scoring Formulas", h1))
    story.append(
        Paragraph(
            "<b>Pipeline:</b> Real Video &rarr; VideoValidator &rarr; VideoReader &rarr; FrameExtractor &rarr; "
            "YOLO11n (CPU) &rarr; FrameAnnotator &amp; PerceptionAdapter &rarr; SQLite &rarr; Temporal Correlation "
            "&amp; Lifecycle &rarr; SPS / ECS &rarr; Evidence Bundles &amp; Alerts &rarr; SOC Dashboard.<br/><br/>"
            "<b>Security Pressure Score (SPS):</b> 0.30P + 0.25Z + 0.20T + 0.15R + 0.10M "
            "(Bands: 0-24 NORMAL, 25-49 WATCH, 50-74 ELEVATED, 75-100 HIGH).<br/>"
            "<b>Evidence Confidence Score (ECS):</b> 0.40V + 0.30C + 0.20T + 0.10Q "
            "(measures evidence quality/completeness, completely independent of SPS and raw detector confidence).",
            body,
        )
    )

    story.append(Paragraph("3. Real-Video Experiment Results (YOLO11n, CPU)", h1))
    exp_rows = [
        ["Metric", "Actual Verified Value"],
        ["Source Video", "person-bicycle-car-detection.mp4 (intel-iot-devkit/sample-videos)"],
        ["Resolution / FPS / Duration", "768 x 432 | 12.0 FPS | 53.917s (647 total frames)"],
        ["Model / Runtime", "yolo11n.pt (ultralytics 8.4.264) | torch 2.16.0+cpu | cv2 5.1.0"],
        ["Sampling / Config", "2.0s interval | conf=0.25 | imgsz=640 | device=cpu"],
        ["Frames Extracted / Processed", "27 / 27 in 7.355s (~0.27s/frame)"],
        ["Detection Instances", "13 (person: 8, car: 4, bicycle: 1) | 17 zero-detection frames"],
        ["Downstream Stage 2/3 Output", "27 events (observed), 27 bundles, 135 rule evals, 0 alerts"],
        ["Representative Event Scores", "SPS = 13.75 (NORMAL) | ECS = 80.50"],
    ]
    tbl = Table(exp_rows, colWidths=[2.4 * inch, 4.7 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 10))

    # Embed real original & annotated frames from the actual YOLO11n run
    run_dir = "RUN-VID-452B11B7E0EF-yolo11n_pt-c25-i640-s20"
    story.append(Paragraph("4. Real Visual Evidence (Original vs Annotated YOLO11n)", h1))
    samples = [
        ("VID-452B11B7E0EF-F00002", "2.0s — person (90.81%)"),
        ("VID-452B11B7E0EF-F00010", "18.0s — car (90.73%)"),
        ("VID-452B11B7E0EF-F00025", "48.0s — car (87%), bicycle (61.52%), person (51.66%)"),
    ]
    for fid, caption in samples:
        orig = PROJECT_ROOT / "data" / "frames" / "original" / run_dir / f"{fid}.jpg"
        ann = PROJECT_ROOT / "data" / "frames" / "annotated" / run_dir / f"{fid}_annotated.jpg"
        if orig.is_file() and ann.is_file():
            img_tbl = Table(
                [
                    [Image(str(orig), width=3.4 * inch, height=1.91 * inch), Image(str(ann), width=3.4 * inch, height=1.91 * inch)],
                    [f"Original: {fid}", f"Annotated: {caption}"],
                ],
                colWidths=[3.55 * inch, 3.55 * inch],
            )
            img_tbl.setStyle(
                TableStyle(
                    [
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("FONTSIZE", (0, 1), (-1, 1), 7.5),
                        ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#475569")),
                        ("TOPPADDING", (0, 0), (-1, -1), 3),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ]
                )
            )
            story.append(img_tbl)

    story.append(Paragraph("5. Synthetic Regression Dataset & Test Verification", h1))
    ver_rows = [
        ["Verification Item", "Result"],
        ["Synthetic Ingestion (sentinel.db)", "132 inputs -> 128 stored, 4 dupes skipped, 118 telemetry"],
        ["Synthetic Events / Alerts", "118 events (80 observed, 36 monitoring, 2 resolved) | 12 alerts (6 RULE_C, 6 RULE_E)"],
        ["Synthetic SPS / ECS Range", "SPS: 13.75 - 50.50 (mean 27.60) | ECS: 44.00 - 100.00 (mean 87.54)"],
        ["Full Automated Pytest Suite", "56 passed in 4.06s (Stages 1 - 6, zero failures)"],
        ["Streamlit AppTest Verification", "12 / 12 renders passed (6 pages x 2 datasets, exceptions=[])"],
    ]
    vtbl = Table(ver_rows, colWidths=[2.6 * inch, 4.5 * inch])
    vtbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(vtbl)

    story.append(Paragraph("6. Honest Limitations & Future Work", h1))
    story.append(
        Paragraph(
            "&bull; No cross-frame object tracking / re-identification (counts represent per-frame instances only).<br/>"
            "&bull; No ground-truth bounding boxes for the sample clip; precision, recall, mAP, and accuracy are not claimed.<br/>"
            "&bull; Default PyTorch wheel installed torch 2.16.0+cpu; CUDA wheel enables RTX 3050 GPU acceleration.<br/>"
            "&bull; Public cloud URL and 5-8 minute student voiceover video require external account login / recording "
            "(documented in docs/DEPLOYMENT_GUIDE.md and docs/DEMO_VIDEO_SCRIPT.md).",
            body,
        )
    )

    doc.build(story)
    return out_pdf


if __name__ == "__main__":
    pdf_path = build_pdf()
    print(f"GENERATED_PDF: {pdf_path.name} ({pdf_path.stat().st_size:,} bytes)")
