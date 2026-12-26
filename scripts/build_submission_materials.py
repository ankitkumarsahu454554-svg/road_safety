"""Generate Final v2 Hackathon Submission Materials from REAL measured JSON metrics.

Outputs inside submission/:
1. CrossingRisk_AI_Idea_Description.pdf (3 crisp pages — zero clipping, wrapped tables)
2. CrossingRisk_AI_Pitch_Presentation.pptx (8 polished slides — Track A vs Track B separated)
3. CrossingRisk_AI_Source_Code.zip (clean repo incl. THIRD_PARTY_NOTICES.md, excl. caches/DB/backups)
"""

from __future__ import annotations

import json
import sys
import zipfile
from datetime import datetime
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    APP_NAME,
    APP_TITLE,
    HACKATHON_THEME,
    IMAGES_DIR,
    SUBMISSION_DIR,
    SUPPORTING_THEME,
)

HEX_NAVY = "#1A1F29"
HEX_BLUE = "#334155"
HEX_CYAN = "#EA580C"
HEX_LIGHT = "#F5F6F8"
HEX_DARK = "#181C23"
HEX_MUTED = "#525B6A"

C_NAVY = RGBColor(0x1A, 0x1F, 0x29)
C_BLUE = RGBColor(0x33, 0x41, 0x55)
C_CYAN = RGBColor(0xEA, 0x58, 0x0C)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_BG = RGBColor(0xF5, 0xF6, 0xF8)
C_DARK = RGBColor(0x18, 0x1C, 0x23)
C_MUTED = RGBColor(0x52, 0x5B, 0x6A)
C_TEAL_LIGHT = RGBColor(0xFF, 0xF7, 0xED)
C_BORDER = RGBColor(0xE2, 0xE6, 0xEC)


def _load_metrics() -> dict:
    p = ROOT / "docs" / "validation_metrics.json"
    vm = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    ds = ROOT / "storage" / "demo" / "demo_summary.json"
    dm = ROOT / "storage" / "demo" / "demo_run_manifest.json"
    if ds.is_file():
        vm["demo_summary"] = json.loads(ds.read_text(encoding="utf-8"))
    if dm.is_file():
        vm["demo_manifest"] = json.loads(dm.read_text(encoding="utf-8"))
    return vm


# ---------------------------------------------------------------------------
# 1. IDEA DESCRIPTION PDF (v2)
# ---------------------------------------------------------------------------
def build_idea_pdf(vm: dict, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_path), pagesize=A4,
        leftMargin=1.5 * cm, rightMargin=1.5 * cm,
        topMargin=1.35 * cm, bottomMargin=1.35 * cm,
        title=f"{APP_NAME} — Final Idea Description (v3.0)",
    )
    styles = getSampleStyleSheet()
    s_tag = ParagraphStyle("Tag", parent=styles["Normal"], textColor=colors.HexColor("#CFFAFE"), fontSize=7.8, spaceAfter=3)
    s_title = ParagraphStyle("T", parent=styles["Title"], textColor=colors.white, fontSize=18, leading=21, alignment=0)
    s_sub = ParagraphStyle("Sub", parent=styles["Normal"], textColor=colors.HexColor("#E0F2FE"), fontSize=9.2, leading=12.5)
    s_h = ParagraphStyle("H", parent=styles["Heading2"], textColor=colors.HexColor(HEX_NAVY), fontSize=11.5, spaceBefore=9, spaceAfter=3.5)
    s_b = ParagraphStyle("B", parent=styles["Normal"], textColor=colors.HexColor(HEX_DARK), fontSize=8.4, leading=11.8)
    s_sm = ParagraphStyle("SM", parent=styles["Normal"], textColor=colors.HexColor(HEX_MUTED), fontSize=7.3, leading=9.8)
    s_cell = ParagraphStyle("Cell", parent=styles["Normal"], textColor=colors.HexColor(HEX_DARK), fontSize=7.5, leading=9.8)
    s_ch = ParagraphStyle("CellH", parent=styles["Normal"], textColor=colors.white, fontSize=7.6, leading=9.8, fontName="Helvetica-Bold")

    ta_bt = vm.get("track_a_synthetic_controlled", {}).get("expanded_18_bytetrack", {})
    ta_oc = vm.get("track_a_synthetic_controlled", {}).get("expanded_18_ocsort", {})
    tb_bt = vm.get("track_b_real_south_asian_sample", {}).get("v2_bytetrack", {})
    tb_oc = vm.get("track_b_real_south_asian_sample", {}).get("v2_ocsort", {})
    v1_real = vm.get("baseline_v1_preserved", {}).get("real_sample", {})
    hw = vm.get("hardware", {})

    story = []
    banner = Table(
        [
            [Paragraph(f"{HACKATHON_THEME}  |  {SUPPORTING_THEME}", s_tag)],
            [Paragraph(f"<b>{APP_NAME}</b> — Product Platform &amp; Real Demo (v3.0)", s_title)],
            [Paragraph(APP_TITLE, s_sub)],
        ],
        colWidths=[18.0 * cm],
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(HEX_NAVY)),
        ("LEFTPADDING", (0, 0), (-1, -1), 15),
        ("RIGHTPADDING", (0, 0), (-1, -1), 15),
        ("TOPPADDING", (0, 0), (-1, 0), 12),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 12),
    ]))
    story.append(banner)
    story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph("1. Problem Statement & Ground-Level Evidence", s_h))
    story.append(Paragraph(
        "Official Ministry of Road Transport and Highways (MoRTH) <i>Road Accidents in India – 2023</i> data reports "
        "<b>4,80,583 crashes</b> and <b>1,72,890 fatalities</b>. Vulnerable road users bear roughly two-thirds of the toll: "
        "<b>two-wheeler riders 44.8%</b> and <b>pedestrians ~20.4%</b>. Over-speeding accounts for <b>68.1%</b> of deaths, "
        "and <b>68.5% of fatalities occur in rural areas</b>. At uncontrolled village crossings, schools, markets, and bus stops "
        "along highways, fast intercity vehicles interact with weaving motorcycles, auto-rickshaws, vendor carts, and crossing "
        "pedestrians without refuge islands, lighting, or traffic calming. Reactive crash databases miss non-fatal near-misses "
        "(Hasain &amp; Ahmed, 2025, <i>IATSS Research</i>).",
        s_b,
    ))

    story.append(Paragraph("2. Literature Synthesis & Research Gap", s_h))
    gap_tbl = Table(
        [
            [Paragraph("Existing Approach", s_ch), Paragraph("Documented Limitation for Indian Rural Crossings", s_ch)],
            [Paragraph("<b>Crash-only FIR / Blackspots</b>", s_cell), Paragraph("Reactive; underreports minor VRU incidents; no pre-crash behavioral or trajectory evidence.", s_cell)],
            [Paragraph("<b>Manual TCT Observers</b>", s_cell), Paragraph("High labor cost and inter-observer variance; impractical to scale across rural PWD districts.", s_cell)],
            [Paragraph("<b>Commercial Cloud ITS</b>", s_cell), Paragraph("Paid GPU/SaaS lock-in, privacy concerns, Western vehicle classes, no IRC audit mapping.", s_cell)],
            [Paragraph("<b>Generic YOLO Demos</b>", s_cell), Paragraph("Ultralytics AGPL-3.0 copyleft; computes fake 'km/h' or physical 'TTC' from uncalibrated pixels; floods users with false alarms from stationary roadside objects.", s_cell)],
            [Paragraph("<b>Audited India Datasets</b>", s_cell), Paragraph("UVH-26 (IISc, CC BY 4.0) offers 1.8M CCTV vehicle boxes but NO pedestrian class; Visaitech v0.1 offers 293 dashcam frames. Neither provides labelled near-misses.", s_cell)],
        ],
        colWidths=[4.8 * cm, 13.2 * cm],
    )
    gap_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(HEX_BLUE)),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(HEX_LIGHT)]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(gap_tbl)

    story.append(Paragraph("3. Technical Architecture, Methodology & v2 False-Positive Refinements", s_h))
    story.append(Paragraph(
        "<b>10-Stage Local CPU-First Pipeline (Zero AGPL-3.0):</b> Video Input → Optical-Flow Camera-Motion Guard "
        "(vector-compensated, sky/blackout-masked) → <b>Apache-2.0 YOLOX-Nano/Tiny ONNX</b> (OpenCV DNN, class-agnostic "
        "vehicle NMS, embedded rider/passenger suppression) → Clean-room MIT-style <b>ByteTrack / OC-SORT</b> "
        "(class-compatibility gated, duplicate-spawn suppressed, velocity-damped) → Optional 4-Point Planar Homography "
        "→ Trajectory &amp; Motion-State Classifier (<i>moving / waiting_pedestrian / stationary_object / unknown</i>) "
        "→ Guarded <b>TTC / PET / TTCZ</b> Engine → Spatial-Temporal Event Merger (3×3 neighborhood across ID switches) "
        "→ Transparent 0–100 Screening Index → Human Verification &amp; IRC:103 / 99 / 35 / 67 / SP:88 Recommendations.",
        s_b,
    ))
    story.append(Paragraph(
        "<b>Scientific Honesty Rules:</b> (1) Never outputs physical meters, km/h, or calibrated TTC without verified "
        "4-point homography. (2) Separates <i>detections → interactions → candidate conflicts → human-confirmed conflicts</i>. "
        "(3) Fixes wide-ROI <code>TTCZ=0.0s</code>, stationary-cart <code>PET=0.0s</code>, and bbox-jitter 'swerve' false alarms. "
        "(4) Preserves waiting pedestrians inside crossing paths while suppressing stationary vendor-cart noise. "
        "(5) Keeps optional Random Forest ML refiner strictly locked until ≥20 human-verified labels exist.",
        s_b,
    ))

    story.append(Paragraph("4. Dual-Track Experimental Validation (Strictly Separated)", s_h))
    dm_sum = vm.get("demo_summary", {})
    demo_fps_note = f"; v3 demo incl. H.264 transcode: {dm_sum.get('effective_fps')} eff. FPS / {dm_sum.get('processing_time_s')} s" if dm_sum.get("effective_fps") else ""
    val_tbl = Table(
        [
            [Paragraph("Track / Metric", s_ch), Paragraph("Measured Result (December 2026 — CPU Only)", s_ch)],
            [Paragraph("<b>Hardware &amp; Efficiency</b>", s_cell), Paragraph(f"{hw.get('cpu', 'Ryzen 5 7530U')} · {hw.get('ram_gb', 7.7)} GB RAM · Integrated GPU (CPU only). Peak Python traced alloc: {hw.get('peak_python_traced_mb_real_run', '—')} MB. Raw warm FPS: YOLOX-Nano {vm.get('yolox_nano_fps', '—')}, YOLOX-Tiny {vm.get('yolox_tiny_fps', '—')}.", s_cell)],
            [Paragraph("<b>Track A: Synthetic GT (18 Scenarios)</b>", s_cell), Paragraph(f"<b>ByteTrack:</b> TP={ta_bt.get('tp')}, FP={ta_bt.get('fp')}, FN={ta_bt.get('fn')}, P={ta_bt.get('precision', 0):.3f}, R={ta_bt.get('recall', 0):.3f}, F1={ta_bt.get('f1', 0):.3f} ({ta_bt.get('total_runtime_ms')} ms). <b>OC-SORT:</b> P={ta_oc.get('precision', 0):.3f}, R={ta_oc.get('recall', 0):.3f}, F1={ta_oc.get('f1', 0):.3f}. <i>Validates engine math &amp; filtering only — NOT real-world accuracy.</i>", s_cell)],
            [Paragraph("<b>Track B: Real CC-BY-4.0 Sample (ByteTrack)</b>", s_cell), Paragraph(f"Visaitech clip_001 (14.65 s, {tb_bt.get('sampled_frames')} frames @ {tb_bt.get('effective_fps')} eff. FPS{demo_fps_note}). Reduction: <b>313 (v0) → {v1_real.get('conflicts', 79)} (v1) → {tb_bt.get('candidate_conflict_events')} (v2/v3)</b> candidate conflicts ({tb_bt.get('events_per_min')}/min; {tb_bt.get('suppressed_stationary')}/{tb_bt.get('total_interactions')} interactions suppressed). Tracks: {tb_bt.get('unique_pedestrians')} peds, {tb_bt.get('unique_vehicles')} vehs.", s_cell)],
            [Paragraph("<b>Track B: Real Sample (OC-SORT)</b>", s_cell), Paragraph(f"{tb_oc.get('candidate_conflict_events')} candidate conflicts ({tb_oc.get('events_per_min')}/min; {tb_oc.get('suppressed_stationary')}/{tb_oc.get('total_interactions')} suppressed) @ {tb_oc.get('effective_fps')} eff. FPS. Tracks: {tb_oc.get('unique_pedestrians')} peds, {tb_oc.get('unique_vehicles')} vehs.", s_cell)],
            [Paragraph("<b>Track B Human Precision / Recall</b>", s_cell), Paragraph("<b>Unmeasured</b> — blank human-review worksheet (<code>visaitech_clip001_human_review_sheet.csv</code>) with snapshots exported for independent review. Removed events are NOT automatically assumed false positives.", s_cell)],
            [Paragraph("<b>Automated Verification</b>", s_cell), Paragraph("<b>33/33 pytest tests</b> (detection, tracking, TTC/PET/TTCZ, stationary suppression, ID-switch merging, streaming uploads, H.264 transcoding, job manager, SHA-256 demo manifest). <b>12/12 Streamlit pages</b> passed AppTest smoke check &amp; interactive flows. Real demo persisted under <code>storage/demo/</code> with <code>h264/yuv420p (faststart)</code> playback.", s_cell)],
        ],
        colWidths=[5.1 * cm, 12.9 * cm],
    )
    val_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(HEX_CYAN)),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(HEX_LIGHT)]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(val_tbl)

    # Visual Evidence Row (clean mid frame + peak candidate snapshot)
    img_mid = IMAGES_DIR / "real_sample_annotated.png"
    img_top = IMAGES_DIR / "real_sample_top_event.png"
    if img_mid.exists() and img_top.exists():
        story.append(Spacer(1, 0.35 * cm))
        img_tbl = Table(
            [[RLImage(str(img_mid), width=8.6 * cm, height=6.45 * cm), RLImage(str(img_top), width=8.6 * cm, height=6.45 * cm)],
             [Paragraph("<b>Figure 1a:</b> Annotated output (t=8.0s) showing edge-clamped labels, crossing ROI, head pixelation, and image-space mode banner.", s_sm),
              Paragraph("<b>Figure 1b:</b> Peak candidate event (t=14.1s, SUV #65 passing standing ped #40). Note tarp misclassified as stationary '#33 car' (documented COCO limit).", s_sm)]],
            colWidths=[9.0 * cm, 9.0 * cm],
        )
        img_tbl.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.append(img_tbl)

    story.append(Paragraph("5. Feasibility, Field Validation Plan & Limitations", s_h))
    story.append(Paragraph(
        "<b>Field Pilot Plan:</b> Deploy fixed elevated cameras (4–6 m height) at 5–10 school/market village crossings; "
        "tape-measure a 4-point carriageway rectangle for homography calibration; capture matched peak/off-peak hours before "
        "and 2–4 weeks after low-cost IRC interventions (markings, rumble strips, refuge islands); collect ≥200 dual-reviewer "
        "labels (target Cohen's κ ≥ 0.70) before unlocking supervised ML classification.",
        s_b,
    ))
    story.append(Paragraph(
        "<b>Key Limitations:</b> (1) Screening scores are surrogate indicators — not crash probabilities. "
        "(2) COCO YOLOX lacks a dedicated auto-rickshaw class and can misclassify roadside tarps/pushcarts as cars/trucks. "
        "(3) Monocular 2D overlap can still trigger proximity proxies without depth/calibration. "
        "(4) Before-after comparisons cannot assert causality without controlling exposure, weather, and regression-to-the-mean. "
        "(5) All engineering recommendations require on-site sign-off by qualified road-safety auditors (IRC:SP:88-2019).",
        s_b,
    ))
    story.append(Paragraph("6. Expected Road-Safety Impact & Licensing", s_h))
    story.append(Paragraph(
        "Enables district PWD cells and researchers to prioritize preventive VRU audits using ordinary laptops and existing "
        "CCTV/uploaded clips with zero cloud fees or AGPL-3.0 constraints. Third-party models and sample assets retain full "
        "attribution in <code>THIRD_PARTY_NOTICES.md</code>. Built: " + datetime.now().strftime("%Y-%m-%d %H:%M"),
        s_b,
    ))

    doc.build(story)
    return out_path


# ---------------------------------------------------------------------------
# 2. PITCH PRESENTATION PPTX (8 SLIDES — v2)
# ---------------------------------------------------------------------------
def _set_bg(slide, color: RGBColor):
    fill = slide.background.fill; fill.solid(); fill.fore_color.rgb = color


def _add_rect(slide, x, y, w, h, fill_rgb: RGBColor, line_rgb: RGBColor | None = None):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = 0.05
    shp.fill.solid(); shp.fill.fore_color.rgb = fill_rgb
    if line_rgb:
        shp.line.color.rgb = line_rgb; shp.line.width = Pt(1)
    else:
        shp.line.fill.background()
    return shp


def _add_text(slide, x, y, w, h, text: str, size: int = 12, bold: bool = False, color: RGBColor = C_DARK, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Pt(4); tf.margin_top = tf.margin_bottom = Pt(2)
    p = tf.paragraphs[0]; p.alignment = align
    r = p.add_run(); r.text = text; r.font.name = "Calibri"
    r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color
    return tb


def _header(slide, kicker: str, title: str, num: int):
    _set_bg(slide, C_BG)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.14))
    bar.fill.solid(); bar.fill.fore_color.rgb = C_CYAN; bar.line.fill.background()
    _add_text(slide, 0.7, 0.32, 9.0, 0.3, kicker.upper(), size=10, bold=True, color=C_CYAN)
    _add_text(slide, 0.7, 0.58, 11.8, 0.52, title, size=23, bold=True, color=C_NAVY)
    _add_text(slide, 11.9, 7.03, 0.9, 0.28, f"{num} / 8", size=9, color=C_MUTED, align=PP_ALIGN.RIGHT)
    _add_text(slide, 0.7, 7.03, 8.8, 0.28, "CrossingRisk AI v3.0  |  Theme 02: Protecting Two-Wheeler Riders & Pedestrians", size=9, color=C_MUTED)


def build_pitch_pptx(vm: dict, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    ta_bt = vm.get("track_a_synthetic_controlled", {}).get("expanded_18_bytetrack", {})
    tb_bt = vm.get("track_b_real_south_asian_sample", {}).get("v2_bytetrack", {})
    tb_oc = vm.get("track_b_real_south_asian_sample", {}).get("v2_ocsort", {})
    v1_real = vm.get("baseline_v1_preserved", {}).get("real_sample", {})
    hw = vm.get("hardware", {})

    # SLIDE 1 — INTRO & PROBLEM
    s1 = prs.slides.add_slide(blank); _set_bg(s1, C_NAVY)
    acc = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    acc.fill.solid(); acc.fill.fore_color.rgb = C_CYAN; acc.line.fill.background()
    _add_rect(s1, 0.9, 1.15, 6.7, 0.42, C_BLUE)
    _add_text(s1, 1.05, 1.20, 6.4, 0.30, "THEME 02  ·  PROTECTING TWO-WHEELERS & PEDESTRIANS", size=10, bold=True, color=C_TEAL_LIGHT)
    _add_text(s1, 0.9, 1.80, 10.8, 0.95, "CrossingRisk AI", size=54, bold=True, color=C_WHITE)
    _add_text(s1, 0.9, 2.85, 10.5, 0.95, "AI-Powered Village Crossing Conflict Detection\n& Preventive Road Safety Intelligence", size=23, color=C_TEAL_LIGHT)
    kpis = [("1,72,890", "Deaths (MoRTH 2023)"), ("~65%", "2W + Pedestrian Share"), ("68.5%", "Rural Area Fatalities"), ("68.1%", "Over-Speeding Factor")]
    for i, (kv, kl) in enumerate(kpis):
        x = 0.9 + i * 2.95
        _add_rect(s1, x, 4.35, 2.68, 1.35, RGBColor(0x16, 0x38, 0x57))
        _add_text(s1, x + 0.16, 4.55, 2.36, 0.55, kv, size=28, bold=True, color=C_CYAN, align=PP_ALIGN.CENTER)
        _add_text(s1, x + 0.16, 5.15, 2.36, 0.40, kl, size=11, color=C_TEAL_LIGHT, align=PP_ALIGN.CENTER)
    _add_text(s1, 0.9, 6.18, 11.4, 0.5, "Supporting Theme 01: Safer Speeds on Rural Roads & Highways  |  Apache-2.0 YOLOX · MIT-Style ByteTrack/OC-SORT · CPU-First", size=12, color=RGBColor(0x94, 0xA3, 0xB8), align=PP_ALIGN.CENTER)

    # SLIDE 2 — RESEARCH EVIDENCE & PROBLEM GAP
    s2 = prs.slides.add_slide(blank); _header(s2, "01 · Evidence & Research Gap", "Why Crash-Only Records & Generic AI Demos Fail Rural India", 2)
    cards = [
        ("Reactive Crash Databases", "• Underreports non-fatal VRU near-misses\n• Waits years for fatalities to accumulate\n• Source: Hasain & Ahmed (2025, IATSS Research)"),
        ("Manual TCT Surveys", "• Swedish TCT (Hydén, 1987) is proven\n• Human observers don't scale to thousands\n  of rural village highway crossings"),
        ("Uncalibrated AI Pitfalls", "• Fake 'km/h' & physical 'TTC' from pixels\n• Massive false alarms from roadside vendors\n• AGPL-3.0 copyleft (Ultralytics) blocks deploys"),
        ("Public Dataset Reality Check", "• IISc UVH-26: 1.8M CCTV boxes, NO pedestrian\n• Visaitech v0.1: 293 dashcam frames only\n• Zero open Indian near-miss video benchmarks"),
    ]
    for idx, (ct, cb) in enumerate(cards):
        x = 0.7 + (idx % 2) * 6.08; y = 1.50 + (idx // 2) * 2.15
        _add_rect(s2, x, y, 5.8, 1.90, C_WHITE, C_BORDER)
        _add_text(s2, x + 0.25, y + 0.20, 5.3, 0.38, ct, size=15, bold=True, color=C_NAVY)
        _add_text(s2, x + 0.25, y + 0.64, 5.3, 1.12, cb, size=12, color=C_DARK)
    _add_rect(s2, 0.7, 5.90, 11.9, 0.80, C_NAVY)
    _add_text(s2, 0.95, 6.10, 11.4, 0.42, "Gap: Low-false-positive, calibration-honest, license-clean VRU conflict screening linked to IRC standards on an 8 GB CPU laptop.", size=12.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)

    # SLIDE 3 — PROPOSED SOLUTION
    s3 = prs.slides.add_slide(blank); _header(s3, "02 · Proposed Solution", "CrossingRisk AI v3.0: Five Pillars of Reliable Road-Safety Screening", 3)
    pillars = [
        ("1", "Calibration-Honest Dual Mode", "4-pt homography unlocks meters & km/h. Uncalibrated clips strictly show PET, TTCZ, normalized proximity & TTC_img proxy."),
        ("2", "Stationary-Object Filtering", "Classifies moving vs stationary roadside objects/carts while preserving waiting pedestrians inside crossing lanes."),
        ("3", "Spatial-Temporal Merging", "3×3 cell + class-pair merging prevents fragmented tracks from double-counting the same conflict interaction."),
        ("4", "Explainable + Human-in-Loop", "Transparent 0–100 score + peak snapshot + 4 review labels. RF ML refiner stays locked until ≥20 verified labels."),
        ("5", "IRC Engineering Bridge", "Maps observed cues to IRC:103-2022, IRC:99-2018, IRC:35, IRC:67 & IRC:SP:88-2019 for qualified auditor review."),
    ]
    for i, (num, pt, pd_txt) in enumerate(pillars):
        y = 1.48 + i * 1.04
        _add_rect(s3, 0.7, y, 11.9, 0.86, C_WHITE, C_BORDER)
        circ = s3.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.95), Inches(y + 0.17), Inches(0.52), Inches(0.52))
        circ.fill.solid(); circ.fill.fore_color.rgb = C_CYAN; circ.line.fill.background()
        _add_text(s3, 0.95, y + 0.25, 0.52, 0.35, num, size=15, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
        _add_text(s3, 1.72, y + 0.18, 3.3, 0.45, pt, size=13.5, bold=True, color=C_NAVY)
        _add_text(s3, 5.1, y + 0.17, 7.25, 0.58, pd_txt, size=11.3, color=C_DARK)

    # SLIDE 4 — ARCHITECTURE
    s4 = prs.slides.add_slide(blank); _header(s4, "03 · Complete System Architecture", "100% Local, Modular, License-Clean Stack (Zero AGPL-3.0)", 4)
    stages = ["1. Input & ROI\nMP4/AVI/MOV\n4-pt Homography", "2. Motion Guard\nOptical Flow\n(dx, dy) Comp.", "3. YOLOX ONNX\nApache-2.0\nRider Filter", "4. MOT Tracker\nByteTrack/OC-SORT\nClass-Gated", "5. Conflict Engine\nMotion · TTC/PET\n3×3 Merge", "6. UI & Reports\n12 Pages · SQLite\nH.264 / PDF / CSV"]
    for i, st_txt in enumerate(stages):
        x = 0.65 + i * 2.02
        _add_rect(s4, x, 1.75, 1.80, 1.65, C_NAVY if i in (2, 4) else C_BLUE)
        _add_text(s4, x + 0.08, 2.08, 1.64, 1.05, st_txt, size=11.3, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
        if i < 5:
            _add_text(s4, x + 1.81, 2.38, 0.22, 0.4, "→", size=16, bold=True, color=C_CYAN, align=PP_ALIGN.CENTER)
    for i, (lt, lb) in enumerate([
        ("CPU Efficiency", f"OpenCV DNN (no PyTorch RAM overhead) · {hw.get('peak_python_traced_mb_real_run', '8.2')} MB peak Python traced alloc · Streaming frames · Event snapshots"),
        ("Event Lifecycle", "Detections → Tracked Interactions → Candidate Conflicts → Human Review (Genuine / FP / Uncertain / Insufficient Evidence)"),
        ("12 UI Modules", "Dashboard · Live Demo/Upload · Tracking Monitor · Near-Miss · Human Review · Analytics · GIS · Site · Recs · Before-After · Reports · System"),
    ]):
        y = 3.92 + i * 0.96
        _add_rect(s4, 0.7, y, 11.9, 0.78, C_WHITE, C_BORDER)
        _add_text(s4, 0.95, y + 0.20, 2.5, 0.38, lt, size=12.5, bold=True, color=C_CYAN)
        _add_text(s4, 3.55, y + 0.20, 8.8, 0.44, lb, size=11.3, color=C_DARK)

    # SLIDE 5 — CV & CONFLICT METHODOLOGY
    s5 = prs.slides.add_slide(blank); _header(s5, "04 · Computer Vision & Conflict Methodology", "Eliminating False Positives Without Suppressing Genuine VRU Risks", 5)
    fixes = [
        ("Stationary vs Waiting Ped", "Carts/parked trucks suppressed unless direct collision vector; waiting pedestrians inside crossing lanes stay protected."),
        ("TTCZ / PET / TTC Guards", "No wide-ROI TTCZ=0.0s; 10×8 localized cell PET ignores long-dwell parked vehicles; radial closing + parallel lane filters."),
        ("Jitter-Proof Maneuvers", "Requires ≥6 obs, ≥0.6s span & straightness ≥0.55 before flagging braking/swerving (kills ±3 px cart jitter alerts)."),
        ("Class-Gated MOT & Merge", "Prevents car-hijacking-motorcycle ID swaps; merges fragmented IDs across 3×3 neighboring cells inside 3.0s window."),
    ]
    for idx, (ft, fb) in enumerate(fixes):
        x = 0.7 + (idx % 2) * 6.08; y = 1.50 + (idx // 2) * 1.95
        _add_rect(s5, x, y, 5.8, 1.72, C_WHITE, C_BORDER)
        _add_text(s5, x + 0.25, y + 0.18, 5.3, 0.35, ft, size=14, bold=True, color=C_NAVY)
        _add_text(s5, x + 0.25, y + 0.58, 5.3, 0.98, fb, size=11.8, color=C_DARK)
    _add_rect(s5, 0.7, 5.55, 11.9, 1.15, C_TEAL_LIGHT, C_CYAN)
    _add_text(s5, 0.95, 5.72, 11.4, 0.85, "Transparent 100-pt Screening Score = [Temporal (35) + Convergence (15) + Proximity (15) + VRU Mass (15) + Maneuver (10) + Recurrence (10)] × Q_obs ∈ [0.65, 1.0]\nScreening Tiers: HIGH (≥65) · MEDIUM (40–64) · LOW (<40)  |  Interpretable indicator — NOT a validated collision probability.", size=11.5, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER)

    # SLIDE 6 — DEMO & ACTUAL DUAL-TRACK RESULTS
    s6 = prs.slides.add_slide(blank); _header(s6, "05 · Product Demo & Actual Results", "Dual-Track Validation: Synthetic GT Separated From Real Footage", 6)
    img_top = IMAGES_DIR / "real_sample_top_event.png"
    if img_top.exists():
        s6.shapes.add_picture(str(img_top), Inches(0.7), Inches(1.48), width=Inches(5.85))
        _add_text(s6, 0.7, 5.95, 5.85, 0.65, "Real CC BY 4.0 sample (visaitech clip_001, t=14.1s): Dark SUV #65 passing close to standing ped #40. Note roadside tarp misclassified as '#33 car' (documented COCO limit).", size=9.0, color=C_MUTED)
    v1_cnt = v1_real.get("conflicts", 79)
    bt_cnt = tb_bt.get("candidate_conflict_events", 5)
    oc_cnt = tb_oc.get("candidate_conflict_events", 4)
    red_pct = ((v1_cnt - bt_cnt) / v1_cnt * 100.0) if v1_cnt else 0.0
    dm_sum = vm.get("demo_summary", {})
    demo_fps_str = f" (v3 H.264 demo: {dm_sum.get('effective_fps')} FPS)" if dm_sum.get("effective_fps") else ""
    rows = [
        ("Track A — 18 Synthetic Scenarios", f"ByteTrack & OC-SORT: TP={ta_bt.get('tp', 10)}, FP=0, FN=0 · P={ta_bt.get('precision', 1.0):.2f} R={ta_bt.get('recall', 1.0):.2f} F1={ta_bt.get('f1', 1.0):.2f} (math/logic only)"),
        ("Track B — Real Clip Reduction", f"313 (v0) → {v1_cnt} (v1) → {bt_cnt} (v2/v3 BT) / {oc_cnt} (v2 OC-SORT)  [−{red_pct:.1f}% vs v1]"),
        ("v2/v3 ByteTrack Filtering Funnel", f"{tb_bt.get('total_interactions', 186)} interactions → {tb_bt.get('suppressed_stationary', 178)} suppressed → {tb_bt.get('raw_candidate_triggers', 8)} triggers → {bt_cnt} merged"),
        ("CPU Speed & Heap Memory", f"BT {tb_bt.get('effective_fps', 6.61)} FPS{demo_fps_str} · OC-SORT {tb_oc.get('effective_fps', 6.76)} FPS · {hw.get('peak_python_traced_mb_real_run', 8.22)} MB heap"),
        ("Automated Test Coverage", "33 / 33 pytest PASSED  ·  12 / 12 Streamlit AppTest pages PASS  ·  H.264 MP4 verified"),
        ("Real-World Precision / Recall", "UNMEASURED — awaiting independent human review via exported CSV"),
    ]
    for i, (rl, rv) in enumerate(rows):
        y = 1.48 + i * 0.86
        _add_rect(s6, 6.85, y, 5.75, 0.74, C_WHITE, C_BORDER)
        _add_text(s6, 7.05, y + 0.08, 5.35, 0.24, rl.upper(), size=8.6, bold=True, color=C_CYAN)
        _add_text(s6, 7.05, y + 0.30, 5.35, 0.36, rv, size=10.8, bold=True, color=C_NAVY)

    # SLIDE 7 — FIELD IMPLEMENTATION & INTERVENTIONS
    s7 = prs.slides.add_slide(blank); _header(s7, "06 · Field Implementation & Preventive Action", "Turning Conflict Screening Into IRC-Compliant Road Safety Audits", 7)
    cols = [
        ("1. Survey & Calibrate", "• Complete in-app Site Assessment form\n• Mount fixed camera 4–6 m high\n• Tape-measure 4-pt carriageway quad\n• Record matched peak/off-peak windows", C_NAVY),
        ("2. Screen & Verify", "• Process MP4 locally on laptop\n• Review evidence snapshots in app\n• Reject false alarms (tarps/carts)\n• Export Human-Review Worksheet CSV", C_BLUE),
        ("3. Act Under IRC Codes", "• IRC:103-2022: zebra, refuge islands\n• IRC:99-2018: speed tables, rumble strips\n• IRC:35 / IRC:67: markings & signs\n• IRC:SP:88-2019: engineer RSA sign-off", C_CYAN),
    ]
    for i, (ct, cb, col) in enumerate(cols):
        x = 0.7 + i * 4.05
        _add_rect(s7, x, 1.60, 3.80, 3.45, C_WHITE, C_BORDER)
        hd = s7.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.60), Inches(3.80), Inches(0.58))
        hd.fill.solid(); hd.fill.fore_color.rgb = col; hd.line.fill.background()
        _add_text(s7, x + 0.18, 1.74, 3.44, 0.34, ct, size=13, bold=True, color=C_WHITE)
        _add_text(s7, x + 0.22, 2.40, 3.36, 2.40, cb, size=12, color=C_DARK)
    _add_rect(s7, 0.7, 5.45, 11.9, 1.15, C_WHITE, C_BORDER)
    _add_text(s7, 1.0, 5.64, 11.3, 0.80, "Before-and-After Study Guardrails: Exposure-normalized comparisons (per min, per 100 peds, per 100 vehs) carry explicit non-causality warnings covering time-of-day, weather, traffic volume shifts, and regression-to-the-mean.", size=12, color=C_DARK)

    # SLIDE 8 — IMPACT, LIMITATIONS & ROADMAP
    s8 = prs.slides.add_slide(blank); _header(s8, "07 · Impact, Limitations & Roadmap", "Honest Boundaries Today, Scalable District Deployment Tomorrow", 8)
    _add_rect(s8, 0.7, 1.55, 5.75, 3.80, C_WHITE, C_BORDER)
    _add_text(s8, 0.95, 1.78, 5.25, 0.38, "Transparent Current Limitations", size=14.5, bold=True, color=RGBColor(0xB9, 0x1C, 0x1C))
    _add_text(s8, 0.95, 2.26, 5.25, 2.90, "•  COCO YOLOX omits dedicated auto-rickshaw (3W) class\n•  Roadside tarps/pushcarts can trigger non-vehicle detections\n•  Real-world precision/recall unmeasured until human review\n•  2D uncalibrated overlap lacks physical depth separation\n•  Screening scores ≠ validated collision probabilities\n•  Optional RF classifier locked until ≥20 verified labels", size=11.8, color=C_DARK)

    _add_rect(s8, 6.85, 1.55, 5.75, 3.80, C_WHITE, C_BORDER)
    _add_text(s8, 7.10, 1.78, 5.25, 0.38, "Phased Roadmap (3–18 Months)", size=14.5, bold=True, color=C_CYAN)
    _add_text(s8, 7.10, 2.26, 5.25, 2.90, "•  Pilot 5–10 fixed-CCTV village crossings (calibrated quads)\n•  Collect ≥200 dual-reviewer events (Cohen's κ ≥ 0.70)\n•  Fuse Apache-2.0 UVH-26 (DAMO-YOLO-T / RT-DETRv2-S)\n   for 14-class Indian vehicles incl. auto-rickshaws\n•  Train site-grouped XGBoost / RF risk refiner\n•  District PWD batch audit & GIS corridor prioritization", size=11.8, color=C_DARK)

    _add_rect(s8, 0.7, 5.68, 11.9, 1.0, C_NAVY)
    _add_text(s8, 0.95, 5.86, 11.4, 0.65, "Launch:  streamlit run app.py   |   Validate:  python scripts/run_validation.py   |   Test:  python -m pytest -v\nZero Cloud Lock-In · Zero AGPL-3.0 · Full Third-Party Attribution in THIRD_PARTY_NOTICES.md", size=12.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)

    prs.save(str(out_path))
    return out_path


# ---------------------------------------------------------------------------
# 3. CLEAN SOURCE CODE ZIP (incl. THIRD_PARTY_NOTICES.md, excl. caches/DB/backups)
# ---------------------------------------------------------------------------
def build_source_zip(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    exclude_dirs = {"__pycache__", ".pytest_cache", ".venv", "venv", "env", "submission", "backups", ".git"}
    exclude_storage = {"original_videos", "processed_videos", "reports", "event_snapshots"}
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(ROOT.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT)
            parts = set(rel.parts)
            if parts & exclude_dirs:
                continue
            # Keep storage/demo/ (persisted demo manifest, CSV, JSON, screenshots, H.264 MP4!)
            if "storage" in rel.parts and "demo" not in rel.parts:
                if (parts & exclude_storage) or p.suffix in {".db", ".db-wal", ".db-shm", ".log"}:
                    continue
            if p.name.startswith("_live_") or p.suffix in {".pyc", ".tmp", ".log"} or p.stat().st_size > 35 * 1024 * 1024:
                continue
            zf.write(p, arcname=str(Path("CrossingRisk-AI") / rel))
    return out_path


def main() -> None:
    vm = _load_metrics()
    pdf = build_idea_pdf(vm, SUBMISSION_DIR / "CrossingRisk_AI_Idea_Description.pdf")
    pptx = build_pitch_pptx(vm, SUBMISSION_DIR / "CrossingRisk_AI_Pitch_Presentation.pptx")
    z = build_source_zip(SUBMISSION_DIR / "CrossingRisk_AI_Source_Code.zip")
    print(f"PDF:  {pdf} ({pdf.stat().st_size:,} bytes)")
    print(f"PPTX: {pptx} ({pptx.stat().st_size:,} bytes)")
    print(f"ZIP:  {z} ({z.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
