"""ReportLab PDF generator for Road Safety Conflict Screening Assessments."""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import APP_NAME, APP_TITLE, DATA_SOURCE_LABELS, ENGINEERING_DISCLAIMER

NAVY = colors.HexColor("#1A1F29")
BLUE = colors.HexColor("#334155")
CYAN = colors.HexColor("#EA580C")
SLATE = colors.HexColor("#525B6A")
LIGHT_BG = colors.HexColor("#F5F6F8")
BORDER = colors.HexColor("#CBD5E1")
HIGH_RED = colors.HexColor("#C81E1E")
MED_AMBER = colors.HexColor("#B45309")
LOW_GREEN = colors.HexColor("#475569")


def _make_charts(events: List[dict], analysis: Dict) -> Optional[io.BytesIO]:
    """Build a crisp side-by-side summary chart image (risk dist + interaction types)."""
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.7), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    # Left: risk distribution
    counts = [
        sum(1 for e in events if e.get("risk_level") == "high"),
        sum(1 for e in events if e.get("risk_level") == "medium"),
        sum(1 for e in events if e.get("risk_level") == "low"),
    ]
    bars = axes[0].bar(["High", "Medium", "Low"], counts, color=["#C81E1E", "#B45309", "#475569"], width=0.55)
    axes[0].set_title("Conflict Risk Screening Distribution", fontsize=9.5, color="#1A1F29", fontweight="bold")
    axes[0].set_ylabel("Flagged Events", fontsize=8, color="#475569")
    axes[0].tick_params(labelsize=8)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].spines[["top", "right"]].set_visible(False)
    for b, c in zip(bars, counts):
        axes[0].text(b.get_x() + b.get_width() / 2, c + 0.05, str(c), ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Right: interaction categories
    cats: Dict[str, int] = {}
    for e in events:
        k = str(e.get("interaction_type", "Other"))
        cats[k] = cats.get(k, 0) + 1
    if cats:
        items = sorted(cats.items(), key=lambda x: x[1])[-5:]
        labels = [k.replace(" ↔ ", "\nvs ") for k, _ in items]
        vals = [v for _, v in items]
        axes[1].barh(labels, vals, color="#EA580C", height=0.55)
        axes[1].set_title("Road-User Interaction Types", fontsize=9.5, color="#1A1F29", fontweight="bold")
        axes[1].tick_params(labelsize=7.5)
        axes[1].grid(axis="x", alpha=0.25)
    else:
        axes[1].text(0.5, 0.5, "No conflict events flagged", ha="center", va="center", color="#64748B", fontsize=8.5)
        axes[1].set_axis_off()
    axes[1].spines[["top", "right"]].set_visible(False)

    plt.tight_layout(pad=1.4)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def generate_assessment_pdf(
    analysis: Dict,
    events: List[dict],
    recommendations: List[dict],
    exposure: Dict,
    output_path: Path,
    site: Optional[Dict] = None,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.6 * cm,
        title=f"{APP_NAME} Road Safety Screening Report",
    )

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("CRTitle", parent=styles["Title"], textColor=colors.white, fontSize=16, leading=20, alignment=0)
    s_sub = ParagraphStyle("CRSub", parent=styles["Normal"], textColor=colors.HexColor("#CFFAFE"), fontSize=9, leading=12)
    s_h2 = ParagraphStyle("CRH2", parent=styles["Heading2"], textColor=NAVY, fontSize=11.5, spaceBefore=12, spaceAfter=5)
    s_body = ParagraphStyle("CRBody", parent=styles["Normal"], textColor=colors.HexColor("#1E293B"), fontSize=8.6, leading=12)
    s_small = ParagraphStyle("CRSmall", parent=styles["Normal"], textColor=SLATE, fontSize=7.4, leading=10)

    story = []

    # Header banner
    banner = Table(
        [[Paragraph(f"<b>{APP_NAME}</b> — Road Safety Screening Report", s_title)],
         [Paragraph(APP_TITLE, s_sub)]],
        colWidths=[17.8 * cm],
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("LEFTPADDING", (0, 0), (-1, -1), 14),
        ("RIGHTPADDING", (0, 0), (-1, -1), 14),
        ("TOPPADDING", (0, 0), (-1, 0), 12),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 12),
    ]))
    story.append(banner)
    story.append(Spacer(1, 0.35 * cm))

    # Disclaimer strip
    disc = Table([[Paragraph(f"<b>Scientific & Engineering Notice:</b> {ENGINEERING_DISCLAIMER}", s_small)]], colWidths=[17.8 * cm])
    disc.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#ECFEFF")),
        ("BOX", (0, 0), (-1, -1), 0.7, CYAN),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(disc)
    story.append(Spacer(1, 0.25 * cm))

    # 1. Analysis Metadata
    story.append(Paragraph("1. Analysis Metadata & Provenance", s_h2))
    src_key = str(analysis.get("data_source", "field_fixed_cctv"))
    meta_rows = [
        ["Analysis ID", str(analysis.get("analysis_id", "")), "Generated", datetime.now().strftime("%Y-%m-%d %H:%M")],
        ["Video File", str(analysis.get("video_name", "")), "Site", str(analysis.get("site_label", "Unassigned"))],
        ["Data Provenance", DATA_SOURCE_LABELS.get(src_key, src_key), "Stage", str(analysis.get("intervention_stage", "baseline")).title()],
        ["Detector / Tracker", f"{analysis.get('detector_key', '')} / {analysis.get('tracker_type', '')}",
         "Calibration Mode", "4-pt Homography (m, km/h)" if analysis.get("is_calibrated") else "Image-Space (uncalibrated)"],
        ["Duration / Sampled", f"{analysis.get('video_duration_s', 0):.1f}s / {analysis.get('sampled_frames', 0)} frames",
         "Camera Motion", "FLAGGED (moving camera)" if analysis.get("camera_motion_flagged") else "Static / Low motion"],
    ]
    meta_tbl = Table(meta_rows, colWidths=[3.3 * cm, 5.7 * cm, 3.2 * cm, 5.6 * cm])
    meta_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), LIGHT_BG),
        ("BACKGROUND", (2, 0), (2, -1), LIGHT_BG),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.8),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(meta_tbl)

    # 2. Summary KPIs
    story.append(Paragraph("2. Screening Summary, Candidate vs. Verified Counts & Exposure", s_h2))
    verified_genuine = sum(1 for e in events if e.get("review_status") == "genuine_conflict")
    rejected_fp = sum(1 for e in events if e.get("review_status") == "false_positive")
    unreviewed_n = sum(1 for e in events if e.get("review_status") == "unreviewed")
    kpi_data = [
        ["Unique Peds", "Unique Vehs", "Candidates", "Verified / FP / Unrev.", "Candidates/min", "Per 100 Users"],
        [
            str(analysis.get("total_unique_pedestrians", 0)),
            str(analysis.get("total_unique_vehicles", 0)),
            str(len(events)),
            f"{verified_genuine} / {rejected_fp} / {unreviewed_n}",
            str(exposure.get("conflicts_per_min") if exposure.get("conflicts_per_min") is not None else "N/A"),
            str(exposure.get("conflicts_per_100_users") if exposure.get("conflicts_per_100_users") is not None else "N/A"),
        ],
    ]
    kpi_tbl = Table(kpi_data, colWidths=[2.95 * cm] * 6)
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BLUE),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 7.6),
        ("FONTSIZE", (0, 1), (-1, 1), 10.5),
        ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 0.3 * cm))

    chart_buf = _make_charts(events, analysis)
    if chart_buf:
        story.append(Image(chart_buf, width=17.4 * cm, height=5.7 * cm))
        story.append(Spacer(1, 0.2 * cm))

    # Actual peak event snapshot if stored on disk
    snap_paths = [Path(e["snapshot_path"]) for e in events if e.get("snapshot_path") and Path(e["snapshot_path"]).is_file()]
    if snap_paths:
        story.append(Paragraph("Actual Event Evidence Snapshot", s_h2))
        story.append(Image(str(snap_paths[0]), width=11.0 * cm, height=8.2 * cm))
        story.append(Paragraph(f"Annotated output frame from {analysis.get('video_name', '')} · File: {snap_paths[0].name}", s_small))
        story.append(Spacer(1, 0.2 * cm))

    # 3. Site context (if available)
    if site:
        story.append(Paragraph("3. Field Site Assessment Context", s_h2))
        s_txt = (
            f"<b>{site.get('site_name', '')}</b> — {site.get('village_or_town', '')}, "
            f"{site.get('district', '')} ({site.get('state', '')}) | Road: {site.get('road_class', '')} | "
            f"Crossing: {site.get('crossing_type', '')} | Lanes: {site.get('lanes', '')} | "
            f"Markings: {site.get('crossing_markings', '')} | Calming: {site.get('traffic_calming', '')} | "
            f"Lighting: {site.get('lighting_status', '')} | Obstructions: {site.get('obstructions', 'None noted')}"
        )
        story.append(Paragraph(s_txt, s_body))

    # 4. Top flagged conflict events
    story.append(Paragraph("4. Flagged Conflict Events (Top 15 by Screening Score)", s_h2))
    if events:
        ev_rows = [["Time", "Interaction", "Category", "TTC / PET", "Score", "Tier", "Review"]]
        for ev in events[:15]:
            t_parts = []
            if ev.get("ttc_s") is not None:
                prefix = "TTC" if ev.get("is_calibrated") else "TTC*"
                t_parts.append(f"{prefix} {ev['ttc_s']:.2f}s")
            if ev.get("pet_s") is not None:
                t_parts.append(f"PET {ev['pet_s']:.2f}s")
            metric = " / ".join(t_parts) if t_parts else "Prox/Man."
            ev_rows.append([
                f"{ev.get('timestamp_s', 0):.1f}s",
                Paragraph(str(ev.get("interaction_type", "")), s_small),
                Paragraph(str(ev.get("conflict_category", "")), s_small),
                metric,
                f"{ev.get('risk_score', 0):.1f}",
                str(ev.get("risk_level", "")).upper(),
                str(ev.get("review_status", "unreviewed")).replace("_", " "),
            ])
        et = Table(ev_rows, colWidths=[1.3 * cm, 4.1 * cm, 3.6 * cm, 2.8 * cm, 1.3 * cm, 1.6 * cm, 3.1 * cm], repeatRows=1)
        style_cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.2),
            ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (4, 1), (5, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]
        for r_idx, ev in enumerate(events[:15], start=1):
            rl = ev.get("risk_level", "low")
            c_map = {"high": HIGH_RED, "medium": MED_AMBER, "low": LOW_GREEN}
            style_cmds.append(("TEXTCOLOR", (5, r_idx), (5, r_idx), c_map.get(rl, SLATE)))
            style_cmds.append(("FONTNAME", (5, r_idx), (5, r_idx), "Helvetica-Bold"))
        et.setStyle(TableStyle(style_cmds))
        story.append(et)
        if not analysis.get("is_calibrated"):
            story.append(Spacer(1, 0.12 * cm))
            story.append(Paragraph("*TTC* denotes uncalibrated image-space proxy approximation (not physically calibrated meters/seconds).", s_small))
    else:
        story.append(Paragraph("No potential conflict events exceeded configured screening thresholds.", s_body))

    # 5. Preventive Recommendations
    story.append(Paragraph("5. Evidence-Linked Preventive Recommendations (IRC / MoRTH Guidance)", s_h2))
    if recommendations:
        r_rows = [["Priority", "Recommended Investigation", "Observed Evidence", "IRC / MoRTH Reference"]]
        for r in recommendations:
            r_rows.append([
                Paragraph(f"<b>{r['priority']}</b>", s_small),
                Paragraph(f"<b>{r['intervention']}</b><br/>{r['rationale']}", s_small),
                Paragraph(r["evidence"], s_small),
                Paragraph(r["irc_reference"], s_small),
            ])
        rt = Table(r_rows, colWidths=[1.8 * cm, 7.2 * cm, 4.6 * cm, 4.2 * cm], repeatRows=1)
        rt.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), CYAN),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.4),
            ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(rt)

    story.append(Spacer(1, 0.35 * cm))
    story.append(Paragraph(
        "<b>Known Taxonomy & Model Notes:</b> Default Apache-2.0 YOLOX COCO weights detect pedestrians, bicycles, "
        "motorcycles, cars, buses, and trucks, but lack a dedicated auto-rickshaw (three-wheeler) class. "
        "Human verification of flagged events is strongly recommended before initiating engineering action.",
        s_small,
    ))

    doc.build(story)
    return output_path
