"""Post-Encroachment Time (PET) calculator for localized crossing cells.

Mathematical assumptions & false-positive safeguards:
- Uses a localized `10×8` spatial grid (NOT a wide full-road ROI polygon) so unrelated
  road users sharing a wide region do not produce artificial `PET = 0.0 s`.
- Tracks exact cell entry/exit timestamps per traversal interval (`t_in`, `t_out`).
- Rejects permanently stationary/parked objects (dwell > `max_stationary_dwell_s`
  unless explicitly moving/waiting pedestrian) from creating artificial `PET = 0.0 s`
  conflicts against every passing vehicle.
- Valid only on static cameras (moving cameras downgrade observation quality upstream).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class ZoneOccupancy:
    track_id: int
    class_name: str
    enter_time_s: float
    last_time_s: float
    exit_time_s: Optional[float] = None
    still_inside: bool = True


class CrossingPETCalculator:
    """Tracks localized conflict-cell occupancy intervals and computes pairwise PET."""

    def __init__(
        self,
        pet_threshold_s: float = 3.5,
        grid_cols: int = 10,
        grid_rows: int = 8,
        max_stationary_dwell_s: float = 4.5,
        reentry_gap_s: float = 0.8,
    ) -> None:
        self.pet_threshold_s = float(pet_threshold_s)
        self.grid_cols = int(grid_cols)
        self.grid_rows = int(grid_rows)
        self.max_stationary_dwell_s = float(max_stationary_dwell_s)
        self.reentry_gap_s = float(reentry_gap_s)
        self.roi_records: Dict[int, ZoneOccupancy] = {}
        # cell -> list of [track_id, class_name, t_in, t_out]
        self.cell_history: Dict[Tuple[int, int], List[List]] = {}
        self._last_cell_by_track: Dict[int, Tuple[int, int]] = {}

    def reset(self) -> None:
        self.roi_records.clear()
        self.cell_history.clear()
        self._last_cell_by_track.clear()

    def update(
        self,
        track_id: int,
        class_name: str,
        timestamp_s: float,
        in_roi: bool,
        x_norm: float,
        y_norm: float,
    ) -> None:
        # 1. Track global ROI occupancy metadata (for exposure/analytics, NOT raw PET trigger)
        rec = self.roi_records.get(track_id)
        if in_roi:
            if rec is None:
                self.roi_records[track_id] = ZoneOccupancy(
                    track_id=track_id,
                    class_name=class_name,
                    enter_time_s=timestamp_s,
                    last_time_s=timestamp_s,
                    still_inside=True,
                )
            else:
                rec.last_time_s = timestamp_s
                rec.still_inside = True
                rec.exit_time_s = None
        else:
            if rec is not None and rec.still_inside:
                rec.still_inside = False
                rec.exit_time_s = timestamp_s

        # 2. Localized conflict-cell traversal interval tracking
        cx = int(np.clip(x_norm * self.grid_cols, 0, self.grid_cols - 1))
        cy = int(np.clip(y_norm * self.grid_rows, 0, self.grid_rows - 1))
        cell = (cx, cy)

        # Close out previous cell cleanly at departure timestamp if track moved to a new cell
        prev_cell = self._last_cell_by_track.get(track_id)
        if prev_cell is not None and prev_cell != cell:
            prev_entries = self.cell_history.get(prev_cell, [])
            for entry in reversed(prev_entries):
                if entry[0] == track_id:
                    entry[3] = max(entry[3], timestamp_s)
                    break

        entries = self.cell_history.setdefault(cell, [])
        updated_existing = False
        for entry in reversed(entries):
            if entry[0] == track_id and (timestamp_s - entry[3]) <= self.reentry_gap_s:
                entry[3] = timestamp_s
                updated_existing = True
                break
        if not updated_existing:
            entries.append([track_id, class_name, timestamp_s, timestamp_s])
            if len(entries) > 30:
                del entries[:-30]
        self._last_cell_by_track[track_id] = cell

    def get_pair_pet_s(
        self,
        track_a_id: int,
        track_b_id: int,
        now_s: float,
        ignore_long_dwell: bool = True,
        allow_simultaneous_zero: bool = True,
    ) -> Optional[float]:
        """Compute minimum valid PET (s) across shared localized conflict cells.

        If `ignore_long_dwell=True`, cells occupied continuously longer than
        `max_stationary_dwell_s` by a vehicle are skipped to suppress parked-truck PET=0.0 artifacts.
        """
        candidates: List[float] = []
        for entries in self.cell_history.values():
            ea = [e for e in entries if e[0] == track_a_id]
            eb = [e for e in entries if e[0] == track_b_id]
            if not ea or not eb:
                continue
            for _, cls_a, a_in, a_out in ea:
                if ignore_long_dwell and cls_a != "pedestrian" and (a_out - a_in) > self.max_stationary_dwell_s:
                    continue
                for _, cls_b, b_in, b_out in eb:
                    if ignore_long_dwell and cls_b != "pedestrian" and (b_out - b_in) > self.max_stationary_dwell_s:
                        continue
                    val = _interval_pet(a_in, a_out, b_in, b_out)
                    if val is None:
                        continue
                    if val == 0.0 and not allow_simultaneous_zero:
                        continue
                    if 0.0 <= val <= self.pet_threshold_s:
                        candidates.append(val)
        return min(candidates) if candidates else None


def _interval_pet(a_in: float, a_out: float, b_in: float, b_out: float) -> Optional[float]:
    """Temporal separation between two occupancy intervals [a_in, a_out] and [b_in, b_out].

    Returns 0.0 if intervals overlap (simultaneous cell occupancy).
    """
    if a_out < b_in:
        return float(b_in - a_out)
    if b_out < a_in:
        return float(a_in - b_out)
    return 0.0
