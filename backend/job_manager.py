"""Thread-safe background job manager with duplicate-job prevention & real stage telemetry.

IMPORTANT: Worker threads NEVER invoke Streamlit UI functions directly. They only
mutate locked status snapshots polled by the UI via `st.fragment` or refresh loop.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)


@dataclass
class JobSnapshot:
    job_id: str
    job_name: str
    status: str = "idle"  # idle | running | completed | cancelled | failed
    stage: str = "Idle"
    progress: float = 0.0
    processed_frames: int = 0
    total_frames: int = 0
    current_fps: float = 0.0
    elapsed_s: float = 0.0
    eta_s: Optional[float] = None
    active_tracks: int = 0
    candidate_conflicts: int = 0
    camera_motion_flagged: bool = False
    backend_name: str = ""
    analysis_id: Optional[str] = None
    error_message: str = ""
    latest_frame_path: str = ""
    started_at: float = 0.0
    finished_at: float = 0.0
    result: Optional[Dict[str, Any]] = None


class AnalysisJobManager:
    """Process-local thread-safe coordinator preventing duplicate concurrent CPU runs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._snapshot = JobSnapshot(job_id="", job_name="")

    def is_running(self) -> bool:
        with self._lock:
            return self._snapshot.status == "running" and self._thread is not None and self._thread.is_alive()

    def get_snapshot(self) -> JobSnapshot:
        with self._lock:
            # Return shallow copy to keep readers safe
            data = dict(self._snapshot.__dict__)
            return JobSnapshot(**data)

    def should_stop(self) -> bool:
        return self._stop_event.is_set()

    def request_cancel(self) -> bool:
        with self._lock:
            if self._snapshot.status == "running":
                self._stop_event.set()
                self._snapshot.stage = "Cancelling after current frame..."
                return True
            return False

    def update(self, **kwargs) -> None:
        with self._lock:
            for k, v in kwargs.items():
                if hasattr(self._snapshot, k):
                    setattr(self._snapshot, k, v)
            if self._snapshot.status == "running" and self._snapshot.started_at > 0:
                elapsed = max(0.01, time.perf_counter() - self._snapshot.started_at)
                self._snapshot.elapsed_s = round(elapsed, 1)
                done = self._snapshot.processed_frames
                tot = self._snapshot.total_frames
                if done >= 3 and tot > done:
                    fps = done / elapsed
                    self._snapshot.current_fps = round(fps, 2)
                    self._snapshot.eta_s = round((tot - done) / max(fps, 0.1), 1)
                elif done >= 1:
                    self._snapshot.current_fps = round(done / elapsed, 2)
                    self._snapshot.eta_s = None

    def start_job(
        self,
        job_name: str,
        worker_fn: Callable[["AnalysisJobManager", threading.Event], Dict[str, Any]],
    ) -> Optional[str]:
        with self._lock:
            if self._snapshot.status == "running" and self._thread is not None and self._thread.is_alive():
                return None  # Duplicate job prevented
            self._stop_event = threading.Event()
            jid = f"job_{uuid.uuid4().hex[:8]}"
            self._snapshot = JobSnapshot(
                job_id=jid,
                job_name=job_name,
                status="running",
                stage="Validating video input",
                started_at=time.perf_counter(),
            )

            def _runner() -> None:
                try:
                    res = worker_fn(self, self._stop_event)
                    with self._lock:
                        cancelled = self._stop_event.is_set() or (res and res.get("status") == "stopped")
                        self._snapshot.status = "cancelled" if cancelled else "completed"
                        self._snapshot.stage = "Cancelled by user" if cancelled else "Completed"
                        self._snapshot.progress = 1.0 if not cancelled else self._snapshot.progress
                        self._snapshot.finished_at = time.perf_counter()
                        self._snapshot.elapsed_s = round(
                            max(0.01, self._snapshot.finished_at - self._snapshot.started_at), 2
                        )
                        self._snapshot.eta_s = 0.0
                        self._snapshot.result = res
                        if isinstance(res, dict):
                            self._snapshot.analysis_id = res.get("analysis_id")
                except Exception as exc:
                    logger.exception("Background job %s failed", jid)
                    with self._lock:
                        self._snapshot.status = "failed"
                        self._snapshot.stage = "Failed"
                        self._snapshot.error_message = str(exc)
                        self._snapshot.finished_at = time.perf_counter()

            self._thread = threading.Thread(target=_runner, name=f"cr-{jid}", daemon=True)
            self._thread.start()
            return jid

    def clear(self) -> None:
        with self._lock:
            if self._snapshot.status != "running":
                self._snapshot = JobSnapshot(job_id="", job_name="")
