"""Unified v3 product design system: light canvas, charcoal ink, safety-orange accents."""

from __future__ import annotations

import html
import streamlit as st

from config import (
    ACCENT_ORANGE,
    ACCENT_ORANGE_DARK,
    BG_LIGHT,
    CARD_BORDER,
    ENGINEERING_DISCLAIMER,
    PRIMARY_CHARCOAL,
    TEXT_MUTED,
    TEXT_PRIMARY,
)


def inject_theme() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: {TEXT_PRIMARY};
        }}
        .stApp {{
            background-color: {BG_LIGHT};
        }}
        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }}

        /* Enterprise charcoal sidebar rail */
        section[data-testid="stSidebar"] {{
            background-color: {PRIMARY_CHARCOAL};
            border-right: 1px solid #2A313E;
        }}
        section[data-testid="stSidebar"] * {{
            color: #E5E7EB;
        }}
        section[data-testid="stSidebar"] .stRadio > label {{
            color: #9CA3AF !important;
            font-size: 0.70rem !important;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            font-weight: 700;
            margin-bottom: 4px;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            background: transparent;
            border-left: 3px solid transparent;
            border-radius: 0 6px 6px 0;
            padding: 6px 10px;
            margin-bottom: 2px;
            font-size: 0.84rem;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background: rgba(255, 255, 255, 0.06);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
            background: rgba(234, 88, 12, 0.16);
            border-left: 3px solid {ACCENT_ORANGE};
            color: #FFFFFF !important;
            font-weight: 600;
        }}

        /* Primary CTA buttons in safety orange */
        button[kind="primary"] {{
            background-color: {ACCENT_ORANGE} !important;
            border-color: {ACCENT_ORANGE} !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            border-radius: 7px !important;
        }}
        button[kind="primary"]:hover {{
            background-color: {ACCENT_ORANGE_DARK} !important;
            border-color: {ACCENT_ORANGE_DARK} !important;
        }}

        /* Breadcrumb & page header */
        .cr-crumb {{
            font-size: 0.74rem;
            font-weight: 600;
            color: {TEXT_MUTED};
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 4px;
        }}
        .cr-crumb span {{
            color: {ACCENT_ORANGE};
        }}
        .cr-page-head {{
            background: #FFFFFF;
            border: 1px solid {CARD_BORDER};
            border-left: 4px solid {ACCENT_ORANGE};
            border-radius: 10px;
            padding: 16px 22px;
            margin-bottom: 16px;
        }}
        .cr-page-head h1 {{
            margin: 0 0 3px 0;
            font-size: 1.42rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: {TEXT_PRIMARY};
        }}
        .cr-page-head p {{
            margin: 0;
            font-size: 0.86rem;
            color: {TEXT_MUTED};
        }}

        /* Hero launch strip (restrained charcoal surface, no loud gradients) */
        .cr-exp-box {{
            background: {PRIMARY_CHARCOAL};
            border-radius: 12px;
            padding: 20px 24px;
            color: #FFFFFF;
            margin-bottom: 14px;
            border-bottom: 3px solid {ACCENT_ORANGE};
        }}
        .cr-exp-box h2 {{
            margin: 0 0 4px 0;
            font-size: 1.30rem;
            font-weight: 800;
            color: #FFFFFF;
        }}
        .cr-exp-box p {{
            margin: 0;
            font-size: 0.88rem;
            color: #CBD5E1;
        }}

        /* KPI cards */
        .cr-kpi {{
            background: #FFFFFF;
            border: 1px solid {CARD_BORDER};
            border-top: 3px solid {PRIMARY_CHARCOAL};
            border-radius: 9px;
            padding: 13px 15px;
            height: 100%;
        }}
        .cr-kpi.orange {{ border-top-color: {ACCENT_ORANGE}; }}
        .cr-kpi.danger {{ border-top-color: #C81E1E; }}
        .cr-kpi.muted {{ border-top-color: #94A3B8; }}
        .cr-kpi-label {{
            font-size: 0.70rem;
            font-weight: 700;
            color: {TEXT_MUTED};
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 3px;
        }}
        .cr-kpi-val {{
            font-size: 1.50rem;
            font-weight: 800;
            color: {TEXT_PRIMARY};
            line-height: 1.15;
        }}
        .cr-kpi-sub {{
            font-size: 0.73rem;
            color: {TEXT_MUTED};
            margin-top: 3px;
        }}

        /* Clean white surface card */
        .cr-card {{
            background: #FFFFFF;
            border: 1px solid {CARD_BORDER};
            border-radius: 9px;
            padding: 15px 18px;
            margin-bottom: 12px;
        }}

        /* Scientific notice strip */
        .cr-disclaimer {{
            background: #FFF7ED;
            border: 1px solid #FED7AA;
            border-left: 3px solid {ACCENT_ORANGE};
            border-radius: 6px;
            padding: 8px 13px;
            font-size: 0.78rem;
            color: #7C2D12;
            margin: 6px 0 14px 0;
        }}

        /* Provenance / status badges */
        .cr-badge {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.69rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }}
        .cr-badge-high {{ background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }}
        .cr-badge-medium {{ background: #FFFBEB; color: #92400E; border: 1px solid #FDE68A; }}
        .cr-badge-low {{ background: #F1F5F9; color: #334155; border: 1px solid #CBD5E1; }}
        .cr-badge-real {{ background: #FFF7ED; color: #9A3412; border: 1px solid #FDBA74; }}
        .cr-badge-syn {{ background: #F1F5F9; color: #1E293B; border: 1px solid #94A3B8; }}
        .cr-badge-ok {{ background: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; }}

        /* Metrics widget styling */
        div[data-testid="stMetric"] {{
            background: #FFFFFF;
            border: 1px solid {CARD_BORDER};
            border-radius: 8px;
            padding: 10px 13px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str, tag: str = "") -> None:
    crumb = f'<div class="cr-crumb">CrossingRisk AI &nbsp;/&nbsp; <span>{html.escape(tag)}</span></div>' if tag else ""
    st.markdown(
        f"""
        <div class="cr-page-head">
            {crumb}
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi(label: str, value: str, sub: str = "", variant: str = "") -> None:
    # Map legacy variant names smoothly
    vmap = {"navy": "", "cyan": "orange", "amber": "muted", "green": ""}
    mapped = vmap.get(variant, variant)
    cls = f"cr-kpi {mapped}".strip()
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="cr-kpi-label">{html.escape(label)}</div>
            <div class="cr-kpi-val">{html.escape(str(value))}</div>
            <div class="cr-kpi-sub">{html.escape(sub)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer(text: str = ENGINEERING_DISCLAIMER) -> None:
    st.markdown(f'<div class="cr-disclaimer"><b>Scientific Notice:</b> {html.escape(text)}</div>', unsafe_allow_html=True)


def render_workflow_strip(active_index: int = 0) -> None:
    # Subtle restrained breadcrumb strip rather than flashy pills
    steps = ["Upload / Demo", "Configure", "Detect & Track", "Review Events", "Analytics", "Report"]
    parts = [
        f"<b style='color:{ACCENT_ORANGE};'>{i+1}. {s}</b>" if i == active_index else f"<span style='color:{TEXT_MUTED};'>{i+1}. {s}</span>"
        for i, s in enumerate(steps)
    ]
    st.markdown(f"<div style='font-size:0.77rem;margin:0 0 10px 2px;'>{' &nbsp;›&nbsp; '.join(parts)}</div>", unsafe_allow_html=True)


def risk_badge_html(level: str) -> str:
    lv = str(level or "low").lower()
    cls = {"high": "cr-badge-high", "medium": "cr-badge-medium", "low": "cr-badge-low"}.get(lv, "cr-badge-low")
    return f'<span class="cr-badge {cls}">{html.escape(lv.upper())}</span>'


def provenance_badge_html(data_source: str) -> str:
    if data_source == "synthetic_benchmark":
        return '<span class="cr-badge cr-badge-syn">CONTROLLED SYNTHETIC TEST</span>'
    if data_source == "public_sample_dashcam":
        return '<span class="cr-badge cr-badge-real">REAL SAMPLE VIDEO — AI PROCESSING RESULT</span>'
    return '<span class="cr-badge cr-badge-ok">USER FIELD VIDEO</span>'
