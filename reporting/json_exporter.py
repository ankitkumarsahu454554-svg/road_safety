"""Structured JSON export bundle for full reproducibility."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from config import APP_NAME, APP_VERSION, ENGINEERING_DISCLAIMER


def export_analysis_json(
    analysis: Dict,
    events: List[dict],
    recommendations: List[dict],
    exposure: Dict,
    output_path: Path,
    site: Optional[Dict] = None,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "application": APP_NAME,
        "version": APP_VERSION,
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "disclaimer": ENGINEERING_DISCLAIMER,
        "analysis": {k: v for k, v in analysis.items() if not k.endswith("_json")},
        "site_assessment": site,
        "exposure_metrics": exposure,
        "conflict_events": events,
        "recommendations": recommendations,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2, default=str)
    return output_path
