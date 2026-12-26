"""End-to-end integration tests: video -> track -> conflict -> SQLite -> CSV/JSON/PDF -> compare."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analytics.comparison import compare_analyses
from backend.analysis_orchestrator import AnalysisConfig, AnalysisOrchestrator
from backend.report_service import ReportService
from backend.video_service import probe_video
from database.models import Detection
from database.repositories import CrossingRiskRepository
from scripts.generate_synthetic_benchmark import generate_synthetic_crossing
from vision.calibration import build_homography_calibration
from vision.detector import CallableDetector


def test_end_to_end_synthetic_gt_to_reports_and_error_handling(tmp_path: Path):
    # 1. Generate synthetic crossing video with known GT
    vid_path = tmp_path / "syn_test.mp4"
    gt_path = tmp_path / "syn_gt.json"
    generate_synthetic_crossing(output_mp4=vid_path, gt_json=gt_path, duration_s=10.0, fps=15.0)
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    meta = probe_video(vid_path)
    assert meta.is_valid and meta.width == 640 and meta.height == 360

    # Frame-indexed GT detector adapter to test tracking + conflict + calibration + reports deterministically
    frame_idx_holder = {"i": 0}
    frames_gt = gt["frames"]

    def _gt_det(_frame):
        # Stride may skip frames; estimate nearest GT timestamp via pixel matching or sequential call
        idx = min(len(frames_gt) - 1, frame_idx_holder["i"])
        frame_idx_holder["i"] += 2  # matches stride=2 at 15fps -> 7.5fps
        out = []
        for obj in frames_gt[idx]["objects"]:
            out.append(Detection(tuple(obj["bbox"]), 0.92, 0 if obj["class_name"] == "pedestrian" else 2, obj["class_name"]))
        return out

    repo = CrossingRiskRepository(db_path=tmp_path / "test.db")
    repo.upsert_site(
        {
            "site_id": "SITE-SYN-01",
            "site_name": "Synthetic Village Crossing Test",
            "crossing_markings": "Faded",
            "traffic_calming": "Absent",
            "lighting_status": "Poor",
            "signage_status": "Missing",
        }
    )

    cal = build_homography_calibration(
        [tuple(p) for p in gt["calibration_quad"]],
        gt["calibration_real_width_m"],
        gt["calibration_real_length_m"],
    )
    orch = AnalysisOrchestrator(repo=repo)
    cfg = AnalysisConfig(
        detector_key="gt_mock",
        tracker_type="bytetrack",
        sample_fps=7.5,
        roi_polygon=[tuple(p) for p in gt["roi_polygon"]],
        calibration=cal,
        save_annotated_video=True,
        data_source="synthetic_benchmark",
        intervention_stage="baseline",
        site_id="SITE-SYN-01",
        site_label="Synthetic Village Crossing Test",
    )
    res = orch.run(vid_path, cfg, detector_override=CallableDetector(_gt_det, "GTMockDetector"))

    assert res["status"] == "completed"
    assert res["total_unique_pedestrians"] >= 2
    assert res["total_unique_vehicles"] >= 2
    assert res["total_conflicts"] >= 2, f"Expected both synthetic crossing conflicts, got {res['total_conflicts']}"
    assert Path(res["annotated_video_path"]).exists()

    # Check human review update
    events = repo.list_events(analysis_id=res["analysis_id"])
    repo.update_event_review(events[0]["event_id"], "genuine_conflict", "Verified synthetic scenario")
    updated = repo.list_events(analysis_id=res["analysis_id"], review_status="genuine_conflict")
    assert len(updated) == 1

    # Check full report bundle export (CSV, JSON, PDF)
    bundle = ReportService(repo=repo).build_bundle(res["analysis_id"])
    assert bundle["csv"].exists() and bundle["csv"].stat().st_size > 100
    assert bundle["json"].exists() and bundle["json"].stat().st_size > 200
    assert bundle["pdf"].exists() and bundle["pdf"].stat().st_size > 1500

    # Check before/after comparison API
    comp = compare_analyses(res, events, res, events)
    assert any("Causality caveat" in w for w in comp["warnings"])

    # 2. Error handling for corrupt/non-existent video
    bad_file = tmp_path / "corrupt.mp4"
    bad_file.write_bytes(b"not a valid video")
    assert probe_video(bad_file).is_valid is False
    with pytest.raises(ValueError):
        orch.run(bad_file, cfg)
