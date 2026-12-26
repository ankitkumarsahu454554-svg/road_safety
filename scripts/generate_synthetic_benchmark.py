"""Generate a clearly labeled SYNTHETIC crossing benchmark video + ground-truth JSON.

PURPOSE:
Deterministic verification of tracking consistency, TTC/PET mathematics,
calibration homography, and UI workflows when real fixed-camera village
crossing near-miss footage is not yet uploaded.

PROVENANCE: Strictly `synthetic_benchmark` — NEVER presented as field footage.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import SAMPLE_VIDEOS_DIR


def generate_synthetic_crossing(
    output_mp4: Path = SAMPLE_VIDEOS_DIR / "synthetic_village_crossing_benchmark.mp4",
    gt_json: Path = SAMPLE_VIDEOS_DIR / "synthetic_village_crossing_gt.json",
    width: int = 640,
    height: int = 360,
    fps: float = 15.0,
    duration_s: float = 10.0,
) -> tuple[Path, Path]:
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(round(fps * duration_s))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_mp4), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create synthetic video at {output_mp4}")

    # Exact synthetic road-plane geometry (640x360 canvas, fixed top-oblique view)
    # Crossing zone band: x in [250, 390], y in [150, 300]
    actors_gt = []
    # Scenario 1 (t=0.5s..5.5s): Pedestrian crosses south->north across crossing ROI
    # while a fast motorcycle approaches left->right and passes close behind/near (near-miss #1 ~t=3.0s)
    # Scenario 2 (t=4.5s..9.5s): Second pedestrian crosses north->south as a bus/car drives right->left (near-miss #2 ~t=7.2s)
    expected_conflicts = [
        {"scenario": "ped1_vs_m2w", "approx_time_s": 3.0, "classes": ["pedestrian", "motorcycle"]},
        {"scenario": "ped2_vs_car", "approx_time_s": 7.0, "classes": ["pedestrian", "car"]},
    ]

    for fi in range(n_frames):
        t = fi / fps
        frame = np.full((height, width, 3), (126, 152, 118), dtype=np.uint8)  # rural grass verge

        # Unpaved shoulders
        cv2.rectangle(frame, (0, 128), (width, 148), (110, 128, 150), -1)
        cv2.rectangle(frame, (0, 302), (width, 324), (110, 128, 150), -1)
        # Asphalt carriageway
        cv2.rectangle(frame, (0, 148), (width, 302), (72, 74, 78), -1)
        # Center dashed line
        for x in range(10, width, 44):
            cv2.rectangle(frame, (x, 223), (x + 22, 227), (210, 210, 210), -1)
        # Faded zebra crossing stripes
        for y in range(154, 298, 22):
            cv2.rectangle(frame, (275, y), (365, y + 11), (195, 195, 195), -1)

        # Roadside shed / bus-stop roof cue at top
        cv2.rectangle(frame, (190, 42), (310, 112), (96, 108, 124), -1)
        cv2.putText(frame, "VILLAGE BUS STOP (SYNTHETIC)", (194, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (235, 240, 245), 1)
        cv2.putText(frame, "SYNTHETIC BENCHMARK — NOT FIELD FOOTAGE", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 40, 80), 2)
        cv2.putText(frame, f"t={t:05.2f}s  |  Fixed Camera (Simulated)", (12, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 245, 250), 1)

        frame_objs = []

        # Actor 1: Pedestrian #1 crossing south -> north at x=318
        if 0.4 <= t <= 6.2:
            y_foot = 315.0 - (t - 0.4) * 29.0
            x_c = 318.0
            bbox = (x_c - 11, y_foot - 42, x_c + 11, y_foot)
            cv2.rectangle(frame, (int(bbox[0]), int(bbox[1] + 12)), (int(bbox[2]), int(bbox[3])), (30, 130, 220), -1)
            cv2.circle(frame, (int(x_c), int(bbox[1] + 7)), 6, (180, 210, 235), -1)
            frame_objs.append({"gt_id": 1, "class_name": "pedestrian", "bbox": [round(v, 1) for v in bbox]})

        # Actor 2: Motorcycle approaching left -> right (y=215), near-miss with Ped #1 near t=3.0s
        if 1.0 <= t <= 5.2:
            x_c = 60.0 + (t - 1.0) * 128.0
            y_foot = 232.0
            # Slight swerve/slowdown around t=2.8..3.4s
            if 2.6 <= t <= 3.6:
                y_foot += 10.0 * np.sin((t - 2.6) * np.pi)
            bbox = (x_c - 22, y_foot - 32, x_c + 22, y_foot)
            cv2.rectangle(frame, (int(bbox[0]), int(bbox[1] + 10)), (int(bbox[2]), int(bbox[3])), (20, 70, 210), -1)
            cv2.circle(frame, (int(bbox[0] + 8), int(y_foot - 4)), 7, (30, 30, 30), -1)
            cv2.circle(frame, (int(bbox[2] - 8), int(y_foot - 4)), 7, (30, 30, 30), -1)
            cv2.circle(frame, (int(x_c), int(bbox[1] + 6)), 6, (230, 230, 230), -1)
            frame_objs.append({"gt_id": 2, "class_name": "motorcycle", "bbox": [round(v, 1) for v in bbox]})

        # Actor 3: Pedestrian #2 crossing north -> south at x=340
        if 4.4 <= t <= 9.6:
            y_foot = 148.0 + (t - 4.4) * 30.0
            x_c = 340.0
            bbox = (x_c - 11, y_foot - 42, x_c + 11, y_foot)
            cv2.rectangle(frame, (int(bbox[0]), int(bbox[1] + 12)), (int(bbox[2]), int(bbox[3])), (200, 140, 40), -1)
            cv2.circle(frame, (int(x_c), int(bbox[1] + 7)), 6, (180, 210, 235), -1)
            frame_objs.append({"gt_id": 3, "class_name": "pedestrian", "bbox": [round(v, 1) for v in bbox]})

        # Actor 4: Car driving right -> left (y_foot=252), near-miss with Ped #2 near t=7.0s
        if 4.6 <= t <= 9.4:
            x_c = 610.0 - (t - 4.6) * 116.0
            y_foot = 258.0
            bbox = (x_c - 38, y_foot - 36, x_c + 38, y_foot)
            cv2.rectangle(frame, (int(bbox[0]), int(bbox[1] + 8)), (int(bbox[2]), int(bbox[3])), (190, 120, 60), -1)
            cv2.rectangle(frame, (int(bbox[0] + 12), int(bbox[1] + 2)), (int(bbox[2] - 12), int(bbox[1] + 14)), (220, 235, 245), -1)
            cv2.circle(frame, (int(bbox[0] + 14), int(y_foot - 2)), 7, (25, 25, 25), -1)
            cv2.circle(frame, (int(bbox[2] - 14), int(y_foot - 2)), 7, (25, 25, 25), -1)
            frame_objs.append({"gt_id": 4, "class_name": "car", "bbox": [round(v, 1) for v in bbox]})

        actors_gt.append({"frame_index": fi, "timestamp_s": round(t, 3), "objects": frame_objs})
        writer.write(frame)

    writer.release()
    gt_payload = {
        "provenance": "synthetic_benchmark",
        "disclaimer": "Generated programmatically for deterministic pipeline unit/validation testing. Not real road footage.",
        "width": width,
        "height": height,
        "fps": fps,
        "duration_s": duration_s,
        "roi_polygon": [[250, 150], [390, 150], [390, 300], [250, 300]],
        "calibration_quad": [[250, 150], [390, 150], [390, 300], [250, 300]],
        "calibration_real_width_m": 4.0,
        "calibration_real_length_m": 7.0,
        "expected_conflicts": expected_conflicts,
        "frames": actors_gt,
    }
    gt_json.write_text(json.dumps(gt_payload, indent=2), encoding="utf-8")
    return output_mp4, gt_json


if __name__ == "__main__":
    mp4, gt = generate_synthetic_crossing()
    print(f"Created synthetic benchmark: {mp4} ({mp4.stat().st_size} bytes) and GT: {gt}")
