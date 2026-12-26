"""Lightweight session state & cooperative stop flag management."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RunControl:
    stop_event: threading.Event = field(default_factory=threading.Event)
    is_running: bool = False
    current_analysis_id: Optional[str] = None

    def request_stop(self) -> None:
        self.stop_event.set()

    def reset(self) -> None:
        self.stop_event.clear()
        self.is_running = False
        self.current_analysis_id = None

    def should_stop(self) -> bool:
        return self.stop_event.is_set()
