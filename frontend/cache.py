"""Streamlit resource/data caching helpers & application file logging setup."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict

import streamlit as st

from backend.demo_service import load_saved_demo_manifest, sha256_file
from backend.job_manager import AnalysisJobManager
from backend.video_service import VideoMetadata, probe_video
from config import LOG_PATH, MODEL_REGISTRY, MODELS_DIR
from vision.detector import load_detector


def configure_logging() -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    if any(getattr(h, "_cr_handler", False) for h in root.handlers):
        return
    fh = logging.FileHandler(str(LOG_PATH), encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    fh._cr_handler = True  # type: ignore[attr-defined]
    root.addHandler(fh)
    root.setLevel(logging.INFO)


@st.cache_resource(show_spinner=False)
def get_job_manager() -> AnalysisJobManager:
    """Single process-level job manager preventing duplicate concurrent CPU runs."""
    return AnalysisJobManager()


@st.cache_resource(show_spinner=False)
def get_cached_detector(model_key: str, conf_threshold: float):
    """Cache initialized ONNX/Torchvision detector keyed by model & threshold."""
    return load_detector(model_key=model_key, conf_threshold=conf_threshold, allow_download=False)


@st.cache_data(ttl=10, show_spinner=False)
def get_cached_video_metadata(path_str: str, mtime: float) -> VideoMetadata:
    return probe_video(Path(path_str))


@st.cache_data(ttl=60, show_spinner=False)
def get_cached_file_sha256(path_str: str, mtime: float) -> str:
    p = Path(path_str)
    return sha256_file(p) if p.is_file() else ""


@st.cache_data(ttl=10, show_spinner=False)
def get_cached_demo_status(manifest_mtime: float) -> Dict:
    return load_saved_demo_manifest()


def get_model_availability() -> Dict[str, dict]:
    out = {}
    for key, info in MODEL_REGISTRY.items():
        fname = info.get("filename") or ""
        p = (MODELS_DIR / fname) if fname else None
        exists = bool(p and p.is_file() and p.stat().st_size > 100_000) if fname else True
        out[key] = {
            "display_name": info["display_name"],
            "license": info["license"],
            "available": exists,
            "path": str(p) if p else "(PyTorch builtin fallback)",
            "size_mb": round(p.stat().st_size / (1024 * 1024), 2) if (p and exists) else None,
        }
    return out
