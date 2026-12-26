"""Reproducible Dual-Track Validation Runner for CrossingRisk AI.

Runs:
- Track A: 18-scenario controlled synthetic ground-truth benchmark (ByteTrack & OC-SORT)
           plus legacy 2-conflict synthetic MP4 video end-to-end check.
- Track B: Real South Asian CC BY 4.0 sample video (`visaitech_clip_001_dashcam_ccby4.mp4`)
           under both ByteTrack and OC-SORT, generating event snapshots + blank human-review CSV.

Preserves previous baseline metrics (`backups/baseline_v1/validation_metrics_v1.json`)
inside `docs/validation_metrics.json` without mixing Track A and Track B figures.
"""

from __future__ import annotations

import json
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.expanded_benchmark as eb
from backend.analysis_orchestrator import AnalysisConfig, AnalysisOrchestrator
from backend.report_service import ReportService
from config import IMAGES_DIR, SAMPLE_VIDEOS_DIR
from database.models import Detection
from database.repositories import CrossingRiskRepository
from vision.calibration import build_homography_calibration
from vision.detector import CallableDetector, load_detector


def main() -> None:
    repo = CrossingRiskRepository()
    orch = AnalysisOrchestrator(repo=repo)

    # Raw warm CPU detector FPS (quick 5-run median)
    raw_fps = {}
    for mk in ("yolox_nano", "yolox_tiny"):
        det = load_detector(mk, conf_threshold=0.35)
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        _ = det.detect(blank)
        samples = []
        for _ in range(5):
            t0 = time.perf_counter()
            det.detect(blank)
            samples.append(time.perf_counter() - t0)
        raw_fps[mk] = round(1.0 / float(np.median(samples)), 1)
    print("RAW WARM CPU FPS:", raw_fps)

    # ---------------- TRACK A: Expanded 18-scenario synthetic benchmark ----------------
    syn_bt = eb.run_expanded_benchmark("bytetrack")
    syn_oc = eb.run_expanded_benchmark("ocsort")
    print(
        "TRACK A BYTETRACK:",
        {k: syn_bt[k] for k in ("scenario_count", "tp", "fp", "fn", "precision", "recall", "f1", "total_runtime_ms")},
    )
    for r in syn_bt["per_scenario"]:
        if r["fp"] or r["fn"]:
            print("  BT ISSUE:", r)
    print(
        "TRACK A OCSORT:   ",
        {k: syn_oc[k] for k in ("scenario_count", "tp", "fp", "fn", "precision", "recall", "f1", "total_runtime_ms")},
    )
    for r in syn_oc["per_scenario"]:
        if r["fp"] or r["fn"]:
            print("  OC ISSUE:", r)

    # Legacy 2-conflict synthetic MP4 end-to-end check
    syn_mp4 = SAMPLE_VIDEOS_DIR / "synthetic_village_crossing_benchmark.mp4"
    syn_gt = json.loads((SAMPLE_VIDEOS_DIR / "synthetic_village_crossing_gt.json").read_text(encoding="utf-8"))
    f_idx = {"i": 0}
    frames_gt = syn_gt["frames"]

    def _gt_fn(_fr):
        idx = min(len(frames_gt) - 1, f_idx["i"])
        f_idx["i"] += 2
        return [
            Detection(tuple(o["bbox"]), 0.92, 0 if o["class_name"] == "pedestrian" else 2, o["class_name"])
            for o in frames_gt[idx]["objects"]
        ]

    cal = build_homography_calibration(
        [tuple(p) for p in syn_gt["calibration_quad"]],
        syn_gt["calibration_real_width_m"],
        syn_gt["calibration_real_length_m"],
    )
    res_legacy = orch.run(
        syn_mp4,
        AnalysisConfig(
            detector_key="gt_mock",
            tracker_type="bytetrack",
            sample_fps=7.5,
            roi_polygon=[tuple(p) for p in syn_gt["roi_polygon"]],
            calibration=cal,
            save_annotated_video=True,
            save_event_snapshots=True,
            data_source="synthetic_benchmark",
            intervention_stage="v2_refined",
            site_label="Legacy Synthetic Crossing Benchmark (v2)",
        ),
        detector_override=CallableDetector(_gt_fn, "GTMockDetector"),
    )
    ev_legacy = repo.list_events(res_legacy["analysis_id"])
    print(
        "LEGACY SYN V2:",
        res_legacy["total_conflicts"],
        "events:",
        [(e["start_time_s"], e["end_time_s"], e["interaction_type"], e["risk_score"]) for e in ev_legacy],
    )

    # ---------------- TRACK B: Real South Asian CC BY 4.0 clip ----------------
    sample = SAMPLE_VIDEOS_DIR / "visaitech_clip_001_dashcam_ccby4.mp4"
    tracemalloc.start()
    res_real_bt = orch.run(
        sample,
        AnalysisConfig(
            detector_key="yolox_tiny",
            tracker_type="bytetrack",
            conf_threshold=0.35,
            sample_fps=8.0,
            max_frames=160,
            save_annotated_video=True,
            save_event_snapshots=True,
            privacy_blur_heads=True,
            data_source="public_sample_dashcam",
            intervention_stage="v2_refined",
            site_label="Visaitech CC-BY-4.0 Public Sample (clip_001, v2 ByteTrack)",
        ),
    )
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_py_mb = round(peak_bytes / (1024 * 1024), 2)

    ev_real_bt = repo.list_events(res_real_bt["analysis_id"])
    bundle_real = ReportService(repo=repo).build_bundle(res_real_bt["analysis_id"])

    # OC-SORT comparison on exact same real clip
    res_real_oc = orch.run(
        sample,
        AnalysisConfig(
            detector_key="yolox_tiny",
            tracker_type="ocsort",
            conf_threshold=0.35,
            sample_fps=8.0,
            max_frames=160,
            save_annotated_video=False,
            save_event_snapshots=False,
            privacy_blur_heads=False,
            data_source="public_sample_dashcam",
            intervention_stage="v2_refined_ocsort",
            site_label="Visaitech CC-BY-4.0 Public Sample (clip_001, v2 OC-SORT)",
        ),
    )

    # Save crisp mid-frame + top event snapshot for docs/slides
    ann_cap = cv2.VideoCapture(res_real_bt["annotated_video_path"])
    n_ann = int(ann_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ann_cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(n_ann - 1, int(n_ann * 0.55))))
    ok, fr = ann_cap.read()
    ann_cap.release()
    if ok:
        cv2.imwrite(str(IMAGES_DIR / "real_sample_annotated.png"), fr)

    if ev_real_bt and ev_real_bt[0].get("snapshot_path") and Path(ev_real_bt[0]["snapshot_path"]).exists():
        snap_img = cv2.imread(ev_real_bt[0]["snapshot_path"])
        if snap_img is not None:
            cv2.imwrite(str(IMAGES_DIR / "real_sample_top_event.png"), snap_img)

    print("REAL V2 BYTETRACK:", {
        k: res_real_bt.get(k) for k in (
            "analysis_id", "video_duration_s", "sampled_frames", "effective_fps", "processing_time_s",
            "camera_motion_flagged", "camera_motion_median_px", "total_unique_pedestrians",
            "total_unique_vehicles", "class_counts", "total_interactions", "suppressed_stationary",
            "raw_candidate_triggers", "total_conflicts", "high_risk_count", "medium_risk_count", "low_risk_count",
        )
    })
    print("  Peak Python traced alloc (MB):", peak_py_mb)
    print("  Human Review CSV:", bundle_real["review_csv"])
    for e in ev_real_bt:
        print(
            f"  REAL EV: {e['event_id']} {e['start_time_s']:.1f}-{e['end_time_s']:.1f}s "
            f"({e['obs_frames']}f m={e['merged_count']}) "
            f"{e['track_a_class']}({e['motion_state_a']})#{e['track_a_id']} <-> "
            f"{e['track_b_class']}({e['motion_state_b']})#{e['track_b_id']} "
            f"{e['conflict_category']} score={e['risk_score']} {e['risk_level']} "
            f"ttc={e['ttc_s']} pet={e['pet_s']}"
        )

    print("REAL V2 OCSORT:", {
        k: res_real_oc.get(k) for k in (
            "analysis_id", "effective_fps", "total_unique_pedestrians", "total_unique_vehicles",
            "total_interactions", "suppressed_stationary", "raw_candidate_triggers",
            "total_conflicts", "high_risk_count", "medium_risk_count", "low_risk_count",
        )
    })

    v1_path = ROOT / "backups" / "baseline_v1" / "validation_metrics_v1.json"
    v1 = json.loads(v1_path.read_text(encoding="utf-8")) if v1_path.exists() else {}

    metrics_v2 = {
        "schema_version": "2.0",
        "measured_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "baseline_v1_preserved": v1,
        "hardware": {
            "cpu": "AMD Ryzen 5 7530U (6C/12T)",
            "ram_gb": 7.7,
            "gpu": "Integrated AMD Radeon Graphics (CPU inference only)",
            "peak_python_traced_mb_real_run": peak_py_mb,
        },
        "yolox_nano_fps": raw_fps["yolox_nano"],
        "yolox_tiny_fps": raw_fps["yolox_tiny"],
        "track_a_synthetic_controlled": {
            "disclaimer": "Synthetic deterministic trajectories validate engine math, motion filtering, tracking & merging — NOT real-world accuracy.",
            "expanded_18_bytetrack": syn_bt,
            "expanded_18_ocsort": syn_oc,
            "legacy_2event_video_v2": {
                "expected_planted": len(syn_gt["expected_conflicts"]),
                "detected_events": res_legacy["total_conflicts"],
                "unique_pedestrians": res_legacy["total_unique_pedestrians"],
                "unique_vehicles": res_legacy["total_unique_vehicles"],
                "events": [
                    {
                        "window": f"{e['start_time_s']:.1f}-{e['end_time_s']:.1f}s",
                        "interaction": e["interaction_type"],
                        "score": e["risk_score"],
                        "level": e["risk_level"],
                    }
                    for e in ev_legacy
                ],
            },
        },
        "track_b_real_south_asian_sample": {
            "dataset": "visaitech/vehicle-mixed-traffic-detection (CC BY 4.0)",
            "clip": "visaitech_clip_001_dashcam_ccby4.mp4",
            "provenance_note": "Anonymized public dashcam footage (stationary/slow under flyover beside vendor carts). NOT fixed village crossing CCTV.",
            "v2_bytetrack": {
                "analysis_id": res_real_bt["analysis_id"],
                "video_duration_s": res_real_bt["video_duration_s"],
                "sampled_frames": res_real_bt["sampled_frames"],
                "effective_fps": res_real_bt["effective_fps"],
                "processing_time_s": res_real_bt["processing_time_s"],
                "camera_motion_flagged": res_real_bt["camera_motion_flagged"],
                "camera_motion_median_px": res_real_bt["camera_motion_median_px"],
                "unique_pedestrians": res_real_bt["total_unique_pedestrians"],
                "unique_vehicles": res_real_bt["total_unique_vehicles"],
                "class_counts": res_real_bt["class_counts"],
                "total_interactions": res_real_bt["total_interactions"],
                "suppressed_stationary": res_real_bt["suppressed_stationary"],
                "raw_candidate_triggers": res_real_bt["raw_candidate_triggers"],
                "candidate_conflict_events": res_real_bt["total_conflicts"],
                "events_per_min": round(res_real_bt["total_conflicts"] / max(0.05, res_real_bt["video_duration_s"] / 60.0), 1),
                "high": res_real_bt["high_risk_count"],
                "medium": res_real_bt["medium_risk_count"],
                "low": res_real_bt["low_risk_count"],
                "human_review_csv": str(bundle_real["review_csv"]),
                "real_world_precision": "unmeasured (awaiting independent human review)",
                "real_world_recall": "unmeasured (awaiting independent human review)",
            },
            "v2_ocsort": {
                "analysis_id": res_real_oc["analysis_id"],
                "effective_fps": res_real_oc["effective_fps"],
                "unique_pedestrians": res_real_oc["total_unique_pedestrians"],
                "unique_vehicles": res_real_oc["total_unique_vehicles"],
                "total_interactions": res_real_oc["total_interactions"],
                "suppressed_stationary": res_real_oc["suppressed_stationary"],
                "raw_candidate_triggers": res_real_oc["raw_candidate_triggers"],
                "candidate_conflict_events": res_real_oc["total_conflicts"],
                "events_per_min": round(res_real_oc["total_conflicts"] / max(0.05, res_real_oc["video_duration_s"] / 60.0), 1),
                "high": res_real_oc["high_risk_count"],
                "medium": res_real_oc["medium_risk_count"],
                "low": res_real_oc["low_risk_count"],
            },
        },
    }
    (ROOT / "docs" / "validation_metrics.json").write_text(json.dumps(metrics_v2, indent=2), encoding="utf-8")
    # Also write a clean canonical copy of the human review worksheet inside docs/research/ for easy access
    review_copy = ROOT / "docs" / "research" / "visaitech_clip001_human_review_sheet.csv"
    review_copy.write_bytes(Path(bundle_real["review_csv"]).read_bytes())
    print("Saved docs/validation_metrics.json (v2) and", review_copy)


if __name__ == "__main__":
    main()
