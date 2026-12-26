"""Central configuration for CrossingRisk AI."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

APP_NAME = "CrossingRisk AI"
APP_TITLE = "AI-Powered Village Crossing Conflict Detection & Preventive Road Safety Intelligence"
APP_VERSION = "1.0.0"
HACKATHON_THEME = "THEME 02 – Protecting Two-Wheeler Riders and Pedestrians"
SUPPORTING_THEME = "THEME 01 – Safer Speeds on Rural Roads and Highways"

ROOT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = ROOT_DIR / "assets"
MODELS_DIR = ASSETS_DIR / "models"
SAMPLE_VIDEOS_DIR = ASSETS_DIR / "sample_videos"
IMAGES_DIR = ASSETS_DIR / "images"

STORAGE_DIR = ROOT_DIR / "storage"
ORIGINAL_VIDEOS_DIR = STORAGE_DIR / "original_videos"
PROCESSED_VIDEOS_DIR = STORAGE_DIR / "processed_videos"
EVENT_SNAPSHOTS_DIR = STORAGE_DIR / "event_snapshots"
DEMO_DIR = STORAGE_DIR / "demo"
DEMO_SCREENSHOTS_DIR = DEMO_DIR / "screenshots"
REPORTS_DIR = STORAGE_DIR / "reports"
DB_PATH = STORAGE_DIR / "crossingrisk.db"
LOG_PATH = STORAGE_DIR / "crossingrisk.log"
DOCS_DIR = ROOT_DIR / "docs"
SUBMISSION_DIR = ROOT_DIR / "submission"

for _d in (
    MODELS_DIR,
    SAMPLE_VIDEOS_DIR,
    IMAGES_DIR,
    ORIGINAL_VIDEOS_DIR,
    PROCESSED_VIDEOS_DIR,
    EVENT_SNAPSHOTS_DIR,
    DEMO_DIR,
    DEMO_SCREENSHOTS_DIR,
    REPORTS_DIR,
    SUBMISSION_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Model registry (permissive licenses only; NO Ultralytics AGPL-3.0 runtime)
# ---------------------------------------------------------------------------
MODEL_REGISTRY: Dict[str, dict] = {
    "yolox_tiny": {
        "display_name": "YOLOX-Tiny (ONNX, Apache-2.0 — Recommended CPU)",
        "filename": "yolox_tiny.onnx",
        "input_size": (416, 416),
        "license": "Apache-2.0",
        "url": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx",
        "notes": "COCO-80 classes; accurate & fast on laptop CPUs. No dedicated auto-rickshaw class.",
    },
    "yolox_nano": {
        "display_name": "YOLOX-Nano (ONNX, Apache-2.0 — Ultra-Fast CPU)",
        "filename": "yolox_nano.onnx",
        "input_size": (416, 416),
        "license": "Apache-2.0",
        "url": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx",
        "notes": "Smallest 3.7 MB COCO-80 model; fastest throughput on low-RAM CPUs.",
    },
    "yolox_s": {
        "display_name": "YOLOX-S (ONNX, Apache-2.0 — Higher Accuracy, Optional Download)",
        "filename": "yolox_s.onnx",
        "input_size": (640, 640),
        "license": "Apache-2.0",
        "url": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
        "notes": "Higher recall for small distant pedestrians; slower on CPU.",
    },
    "torchvision_ssdlite": {
        "display_name": "Torchvision SSDLite320 MobileNetV3 (BSD-3-Clause — Fallback)",
        "filename": "",
        "input_size": (320, 320),
        "license": "BSD-3-Clause",
        "url": "",
        "notes": "Automatic PyTorch fallback if ONNX weights are unavailable.",
    },
}

# COCO 80-class indices relevant to road safety
COCO_ROAD_CLASS_MAP: Dict[int, str] = {
    0: "pedestrian",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# Torchvision COCO-91 indices (different numbering from standard COCO-80!)
TORCHVISION_COCO_MAP: Dict[int, str] = {
    1: "pedestrian",
    2: "bicycle",
    3: "car",
    4: "motorcycle",
    6: "bus",
    8: "truck",
}

CANONICAL_CLASSES: List[str] = [
    "pedestrian",
    "bicycle",
    "motorcycle",
    "three_wheeler",  # Taxonomy placeholder — not present in COCO-pretrained weights
    "car",
    "bus",
    "truck",
]

VRU_CLASSES = {"pedestrian", "bicycle", "motorcycle"}
HEAVY_VEHICLE_CLASSES = {"bus", "truck"}
MOTORIZED_VEHICLE_CLASSES = {"motorcycle", "three_wheeler", "car", "bus", "truck"}

# Visualization BGR colors for OpenCV overlays
CLASS_COLORS_BGR: Dict[str, tuple] = {
    "pedestrian": (0, 200, 255),     # Amber-cyan accent
    "bicycle": (180, 230, 80),       # Lime-teal
    "motorcycle": (255, 165, 0),     # Bright blue-orange -> Cyan-blue in BGR? Actually (255,165,0) is cyan-ish blue
    "three_wheeler": (180, 105, 255),
    "car": (235, 130, 50),           # Steel blue
    "bus": (60, 110, 220),           # Terracotta
    "truck": (45, 75, 180),          # Deep rust
}

RISK_COLORS_BGR: Dict[str, tuple] = {
    "high": (45, 45, 230),
    "medium": (0, 165, 255),
    "low": (80, 190, 90),
}

RISK_COLORS_HEX: Dict[str, str] = {
    "high": "#DC2626",
    "medium": "#D97706",
    "low": "#059669",
}

# ---------------------------------------------------------------------------
# Default detection, tracking, and conflict screening parameters
# ---------------------------------------------------------------------------
DEFAULT_CONF_THRESHOLD = 0.35
DEFAULT_NMS_THRESHOLD = 0.45
DEFAULT_SAMPLE_FPS = 6.0
DEFAULT_MAX_FRAMES = 600  # Safety guard for CPU responsiveness on long uploads
DEFAULT_TRACK_BUFFER = 18

DEFAULT_TTC_THRESHOLD_S = 3.0
DEFAULT_PET_THRESHOLD_S = 3.5
DEFAULT_PROXIMITY_NORM_THRESHOLD = 1.65
DEFAULT_PROXIMITY_METERS_THRESHOLD = 4.0
DEFAULT_EVENT_COOLDOWN_S = 4.5
DEFAULT_EVENT_MERGE_WINDOW_S = 3.0
DEFAULT_MIN_TRACK_OBS = 4
DEFAULT_MIN_TRACK_DURATION_S = 0.35
DEFAULT_MIN_MOVING_SPEED_PX_S = 22.0
DEFAULT_MIN_MOVING_SPEED_M_S = 0.75
DEFAULT_CAMERA_MOTION_PX_THRESHOLD = 3.0

REVIEW_STATUS_OPTIONS = [
    "unreviewed",
    "genuine_conflict",
    "false_positive",
    "uncertain",
    "insufficient_evidence",
]

SUPPORTED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
MAX_UPLOAD_MB = 300
MAX_RECOMMENDED_DURATION_S = 600  # 10 min soft guidance for CPU laptop

DATA_SOURCE_LABELS: Dict[str, str] = {
    "field_fixed_cctv": "Field Fixed CCTV / Roadside Recording",
    "public_sample_dashcam": "Bundled Real Sample Video (CC BY 4.0, Dashcam)",
    "public_sample_fixed": "Public Sample Footage (Fixed Camera)",
    "synthetic_benchmark": "Controlled Synthetic Test Benchmark (Known GT)",
}

# Product design palette — clean light canvas, charcoal text, safety-orange accent
PRIMARY_CHARCOAL = "#1A1F29"
TEXT_PRIMARY = "#181C23"
ACCENT_ORANGE = "#EA580C"
ACCENT_ORANGE_DARK = "#C2410C"
PRIMARY_BLUE = "#1A1F29"   # Legacy token alias mapped to charcoal for existing imports
SECONDARY_BLUE = "#334155"
ACCENT_CYAN = "#EA580C"    # Legacy token alias mapped to safety orange
BG_LIGHT = "#F5F6F8"
CARD_BORDER = "#E2E6EC"
TEXT_MUTED = "#525B6A"

RISK_COLORS_HEX.update({
    "high": "#C81E1E",
    "medium": "#B45309",
    "low": "#475569",
})

# Default real & synthetic demo sample filenames
REAL_DEMO_FILENAME = "visaitech_clip_001_dashcam_ccby4.mp4"
SYNTHETIC_DEMO_FILENAME = "synthetic_village_crossing_benchmark.mp4"
SYNTHETIC_GT_FILENAME = "synthetic_village_crossing_gt.json"

REAL_DEMO_ATTRIBUTION = (
    "Visaitech Mixed-Traffic Vehicle Detection Dataset v0.1 "
    "(visaitech/vehicle-mixed-traffic-detection, CC BY 4.0). "
    "Anonymized South Asian roadside/dashcam clip (stationary/slow under flyover beside vendor carts). "
    "NOT fixed village-crossing CCTV and NOT ground-truthed for near-misses."
)

APP_VERSION = "3.0.0"

# Default disclaimer surfaced across UI and reports
ENGINEERING_DISCLAIMER = (
    "Screening scores are interpretable surrogate safety indicators — NOT validated "
    "probabilities of a collision. All road-safety recommendations require field "
    "verification and design sign-off by qualified road-safety engineers (IRC:SP:88-2019)."
)
