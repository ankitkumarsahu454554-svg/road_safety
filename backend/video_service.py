"""Video validation, streaming upload saving, metadata probing, and browser H.264 encoding."""

from __future__ import annotations

import logging
import mimetypes
import re
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Optional, Tuple

import cv2
import numpy as np

from config import MAX_UPLOAD_MB, ORIGINAL_VIDEOS_DIR, SUPPORTED_VIDEO_EXTS

logger = logging.getLogger(__name__)


@dataclass
class VideoMetadata:
    path: Path
    name: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float
    file_size_mb: float
    mime_type: str = ""
    codec_fourcc: str = ""
    is_valid: bool = False
    error: str = ""


def get_ffmpeg_exe() -> Optional[str]:
    """Return system `ffmpeg` or `imageio-ffmpeg` static binary path if available."""
    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return sys_ff
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        return exe if exe and Path(exe).is_file() else None
    except Exception:
        return None


def get_free_disk_mb(directory: Optional[Path] = None) -> float:
    target = Path(directory or ORIGINAL_VIDEOS_DIR)
    target.mkdir(parents=True, exist_ok=True)
    return round(shutil.disk_usage(str(target)).free / (1024 * 1024), 1)


def sanitize_filename(name: str) -> str:
    stem = Path(name).stem
    ext = Path(name).suffix.lower()
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._") or "video"
    return f"{clean[:60]}_{uuid.uuid4().hex[:6]}{ext}"


def save_uploaded_stream(
    filename: str,
    file_obj: BinaryIO,
    max_mb: int = MAX_UPLOAD_MB,
    reported_mime: str = "",
) -> Path:
    """Stream an uploaded file-like object to disk without loading the whole file in RAM."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_VIDEO_EXTS:
        raise ValueError(
            f"Unsupported video format '{ext}'. Supported: {', '.join(sorted(SUPPORTED_VIDEO_EXTS))}."
        )
    if reported_mime and not (reported_mime.startswith("video/") or reported_mime == "application/octet-stream"):
        raise ValueError(f"Unexpected MIME type '{reported_mime}'. Please upload a video file.")

    free_mb = get_free_disk_mb(ORIGINAL_VIDEOS_DIR)
    if free_mb < max_mb + 100:
        raise OSError(f"Insufficient disk space ({free_mb:.0f} MB free). Free space before uploading.")

    ORIGINAL_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    dst = ORIGINAL_VIDEOS_DIR / sanitize_filename(filename)
    tmp = dst.with_suffix(dst.suffix + ".part")

    total = 0
    max_bytes = int(max_mb) * 1024 * 1024
    try:
        file_obj.seek(0)
        with open(tmp, "wb") as out:
            while True:
                chunk = file_obj.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"Uploaded file exceeds {max_mb} MB limit.")
                out.write(chunk)
        if total == 0:
            raise ValueError("Uploaded file is empty.")
        tmp.replace(dst)
        return dst
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def save_uploaded_video(filename: str, data_bytes: bytes) -> Path:
    """Backward-compatible wrapper for bytes-based callers / unit tests."""
    import io

    return save_uploaded_stream(filename, io.BytesIO(data_bytes))


def _fourcc_to_str(code: int) -> str:
    try:
        chars = [chr((code >> (8 * i)) & 0xFF) for i in range(4)]
        s = "".join(chars).strip()
        return s if all(32 <= ord(c) < 127 for c in s) else hex(code)
    except Exception:
        return ""


def probe_video(video_path: Path) -> VideoMetadata:
    path = Path(video_path)
    if not path.is_file():
        return VideoMetadata(path, path.name, 0, 0, 0.0, 0, 0.0, 0.0, is_valid=False, error="File does not exist.")
    size_mb = path.stat().st_size / (1024 * 1024)
    mime = mimetypes.guess_type(str(path))[0] or ""
    if path.stat().st_size < 100:
        return VideoMetadata(
            path, path.name, 0, 0, 0.0, 0, 0.0, round(size_mb, 3), mime, "",
            False, "Video file appears corrupt or empty.",
        )

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return VideoMetadata(
                path, path.name, 0, 0, 0.0, 0, 0.0, round(size_mb, 2), mime, "",
                False, "OpenCV could not open video container/codec.",
            )
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        codec = _fourcc_to_str(fourcc_int)
        ret, frame = cap.read()
        if not ret or frame is None or w <= 0 or h <= 0:
            return VideoMetadata(
                path, path.name, w, h, fps, n_frames, 0.0, round(size_mb, 2), mime, codec,
                False, "No decodable frames found in video.",
            )
        if fps <= 0.1 or fps > 240.0:
            fps = 25.0
        dur = (n_frames / fps) if n_frames > 0 else 0.0
        return VideoMetadata(path, path.name, w, h, round(fps, 2), n_frames, round(dur, 2), round(size_mb, 2), mime, codec, True)
    finally:
        cap.release()


def read_preview_frame(video_path: Path, frame_pos_ratio: float = 0.1) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return None
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n > 2:
            target = max(0, min(n - 1, int(n * float(np.clip(frame_pos_ratio, 0.0, 0.95)))))
            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ret, frame = cap.read()
        return frame if ret and frame is not None else None
    finally:
        cap.release()


def create_video_writer(output_path: Path, width: int, height: int, fps: float) -> Tuple[cv2.VideoWriter, str]:
    """Create reliable intermediate MP4 writer (transcoded to H.264 afterward when FFmpeg exists)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for fourcc_name in ("mp4v", "avc1"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
        writer = cv2.VideoWriter(str(output_path), fourcc, max(1.0, fps), (width, height))
        if writer.isOpened():
            return writer, fourcc_name
        writer.release()
    raise RuntimeError(f"Could not open MP4 VideoWriter for {output_path}")


def ensure_browser_playable_mp4(
    src_path: Path,
    dst_path: Path,
    max_width: int = 960,
    crf: int = 24,
) -> Tuple[bool, str]:
    """Transcode any readable video into browser-compatible H.264 (`avc1`, `yuv420p`, `+faststart`).

    Returns `(success, codec_description)`. Falls back gracefully to copying `src_path`
    if FFmpeg is unavailable.
    """
    src_path = Path(src_path)
    dst_path = Path(dst_path)
    if not src_path.is_file():
        return (False, "source_missing")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_exe()
    if not ffmpeg:
        if src_path.resolve() != dst_path.resolve():
            shutil.copy2(src_path, dst_path)
        return (dst_path.is_file(), "mp4v (ffmpeg unavailable — inline browser playback may vary)")

    tmp_out = dst_path.with_suffix(".h264tmp.mp4")
    # Scale even dimensions capped to max_width for crisp fast browser playback
    vf = f"scale='min({max_width},trunc(iw/2)*2)':-2"
    cmd = [
        ffmpeg, "-y", "-i", str(src_path),
        "-vf", vf,
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        str(tmp_out),
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
        if proc.returncode == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 500:
            tmp_out.replace(dst_path)
            return (True, "h264/yuv420p (faststart)")
        logger.warning("FFmpeg transcode failed (%s): %s", proc.returncode, proc.stderr.decode("utf-8", "ignore")[-300:])
    except Exception as exc:
        logger.warning("FFmpeg transcode exception: %s", exc)
    finally:
        tmp_out.unlink(missing_ok=True)

    if src_path.resolve() != dst_path.resolve():
        shutil.copy2(src_path, dst_path)
    return (dst_path.is_file(), "mp4v_fallback")
