"""Headless Streamlit UI smoke test verifying all 12 v3 product pages render without exceptions."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest

PAGES = [
    "Overview Dashboard",
    "Live Demo / Video Analysis",
    "Detection and Tracking Monitor",
    "Near-Miss Intelligence",
    "Human Event Review",
    "Road Risk Analytics",
    "GIS Risk Map",
    "Field Site Assessment",
    "Preventive Intervention Recommendations",
    "Before-and-After Analysis",
    "Reports and Exports",
    "System Information",
]


def run_ui_smoke() -> None:
    app_file = str(ROOT / "app.py")
    for page in PAGES:
        at = AppTest.from_file(app_file, default_timeout=25)
        at.run()
        if at.exception:
            raise AssertionError(f"Initial load failed: {at.exception}")
        at.sidebar.radio[0].set_value(page).run()
        if at.exception:
            raise AssertionError(f"Page '{page}' raised exception: {at.exception}")
        print(f"UI PASS: {page}")
    print(f"ALL {len(PAGES)} STREAMLIT PAGES RENDERED WITH ZERO EXCEPTIONS!")


if __name__ == "__main__":
    run_ui_smoke()
