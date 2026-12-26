"""Automated tests for v3 product layer: streaming upload, H.264 encoder, job manager, demo manifest."""

from __future__ import annotations

import io
import time
from pathlib import Path

import pytest

from backend.demo_service import load_saved_demo_manifest, sha256_file
from backend.job_manager import AnalysisJobManager
from backend.video_service import ensure_browser_playable_mp4, get_ffmpeg_exe, save_uploaded_stream
from config import DEMO_DIR, SAMPLE_VIDEOS_DIR


def test_streaming_upload_validates_extension_mime_and_size():
    with pytest.raises(ValueError, match="Unsupported video format"):
        save_uploaded_stream("evil.exe", io.BytesIO(b"1234"))
    with pytest.raises(ValueError, match="Unexpected MIME"):
        save_uploaded_stream("clip.mp4", io.BytesIO(b"1234"), reported_mime="text/plain")
    with pytest.raises(ValueError, match="empty"):
        save_uploaded_stream("clip.mp4", io.BytesIO(b""))
    with pytest.raises(ValueError, match="exceeds"):
        save_uploaded_stream("big.mp4", io.BytesIO(b"x" * (2 * 1024 * 1024)), max_mb=1)


def test_job_manager_prevents_duplicate_and_cancels():
    jm = AnalysisJobManager()

    def _slow(mgr, stop_evt):
        for i in range(40):
            if stop_evt.is_set():
                return {"status": "stopped"}
            mgr.update(progress=i / 40, processed_frames=i, total_frames=40)
            time.sleep(0.02)
        return {"status": "completed", "analysis_id": "an_done"}

    j1 = jm.start_job("test_job", _slow)
    assert j1 is not None
    assert jm.is_running()
    # Second concurrent start must be rejected cleanly
    assert jm.start_job("dup_job", _slow) is None
    assert jm.request_cancel() is True
    for _ in range(30):
        if not jm.is_running():
            break
        time.sleep(0.05)
    assert jm.get_snapshot().status == "cancelled"


def test_h264_transcode_browser_compatibility(tmp_path: Path):
    src = SAMPLE_VIDEOS_DIR / "synthetic_village_crossing_benchmark.mp4"
    dst = tmp_path / "out_h264.mp4"
    ok, codec = ensure_browser_playable_mp4(src, dst, max_width=640)
    assert ok and dst.is_file() and dst.stat().st_size > 1000
    if get_ffmpeg_exe():
        assert "h264" in codec.lower()
        raw = dst.read_bytes()
        assert b"avc1" in raw or b"avcC" in raw


def test_persisted_demo_manifest_integrity():
    state = load_saved_demo_manifest()
    assert state["exists"] is True
    assert state["stale"] is False, f"Manifest unexpectedly stale: {state.get('reason')}"
    manifest = state["manifest"]
    for fname, expected_hash in manifest["output_hashes"].items():
        p = DEMO_DIR / fname
        assert p.is_file(), f"Missing demo artifact: {fname}"
        assert sha256_file(p) == expected_hash, f"Hash mismatch for {fname}"
