"""Coordinated report generation service (CSV, JSON, PDF)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from analytics.exposure_analysis import compute_exposure_metrics
from analytics.intervention_engine import generate_recommendations
from config import REPORTS_DIR
from database.repositories import CrossingRiskRepository
from reporting.csv_exporter import export_events_csv, export_human_review_csv
from reporting.json_exporter import export_analysis_json
from reporting.pdf_generator import generate_assessment_pdf


class ReportService:
    def __init__(self, repo: Optional[CrossingRiskRepository] = None) -> None:
        self.repo = repo or CrossingRiskRepository()

    def build_bundle(self, analysis_id: str) -> Dict[str, Path]:
        analysis = self.repo.get_analysis(analysis_id)
        if not analysis:
            raise ValueError(f"Analysis not found: {analysis_id}")
        events = self.repo.list_events(analysis_id=analysis_id)
        site = self.repo.get_site(analysis["site_id"]) if analysis.get("site_id") else None
        exposure = compute_exposure_metrics(
            len(events),
            int(analysis.get("high_risk_count", 0)),
            int(analysis.get("total_unique_pedestrians", 0)),
            int(analysis.get("total_unique_vehicles", 0)),
            float(analysis.get("video_duration_s", 0.0)),
        )
        recs = generate_recommendations(analysis, events, site=site)

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        csv_path = export_events_csv(events, REPORTS_DIR / f"{analysis_id}_conflicts.csv")
        review_csv_path = export_human_review_csv(events, REPORTS_DIR / f"{analysis_id}_human_review.csv")
        json_path = export_analysis_json(
            analysis, events, recs, exposure,
            REPORTS_DIR / f"{analysis_id}_bundle.json", site=site,
        )
        pdf_path = generate_assessment_pdf(
            analysis, events, recs, exposure,
            REPORTS_DIR / f"{analysis_id}_assessment.pdf", site=site,
        )
        return {"csv": csv_path, "review_csv": review_csv_path, "json": json_path, "pdf": pdf_path}
