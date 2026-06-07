"""Parking slot management and occupancy logic.

This module owns everything about *parking slots*:
    * loading / saving slot polygons from a JSON config file,
    * deciding whether a slot is occupied given the current vehicle detections,
    * producing aggregate statistics (totals, percentages).

A slot is considered **occupied** when, for any detected vehicle:
    1. the Intersection-over-Union (IoU) between the vehicle box and the slot's
       axis-aligned bounding rectangle exceeds ``iou_threshold``, OR
    2. (optionally) the vehicle's center point falls inside the slot polygon.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from detector import Detection

logger = logging.getLogger(__name__)

Point = Tuple[float, float]


def compute_iou(
    box_a: Sequence[float], box_b: Sequence[float]
) -> float:
    """Compute IoU between two axis-aligned boxes ``(x1, y1, x2, y2)``.

    Returns ``0.0`` when the boxes do not overlap or have zero area.
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return float(inter_area / union) if union > 0 else 0.0


@dataclass
class ParkingSlot:
    """A single parking slot defined by a polygon of corner points."""

    id: int
    points: List[Point]
    occupied: bool = False
    iou: float = 0.0
    _np_points: Optional[np.ndarray] = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._np_points = np.array(self.points, dtype=np.int32)

    @property
    def polygon(self) -> np.ndarray:
        """Return slot corners as an ``int32`` numpy array for OpenCV."""
        if self._np_points is None:
            self._np_points = np.array(self.points, dtype=np.int32)
        return self._np_points

    @property
    def bounding_rect(self) -> Tuple[float, float, float, float]:
        """Axis-aligned bounding rectangle ``(x1, y1, x2, y2)`` of the polygon."""
        pts = self.polygon
        x1, y1 = pts[:, 0].min(), pts[:, 1].min()
        x2, y2 = pts[:, 0].max(), pts[:, 1].max()
        return (float(x1), float(y1), float(x2), float(y2))

    def contains_point(self, point: Point) -> bool:
        """Return True if ``point`` lies inside (or on) the slot polygon."""
        return cv2.pointPolygonTest(self.polygon, (float(point[0]), float(point[1])), False) >= 0

    def to_dict(self) -> dict:
        """Serialise the slot configuration (geometry only)."""
        return {"id": self.id, "points": [[int(x), int(y)] for x, y in self.points]}


class ParkingManager:
    """Manage a collection of parking slots and their occupancy state.

    Args:
        config_path: Path to the JSON slot configuration file.
        iou_threshold: Minimum IoU for a vehicle to mark a slot occupied.
        use_center_test: Also mark a slot occupied if a vehicle center is inside.
    """

    def __init__(
        self,
        config_path: str = "config/parking_slots.json",
        iou_threshold: float = 0.25,
        use_center_test: bool = True,
    ) -> None:
        self.config_path = config_path
        self.iou_threshold = iou_threshold
        self.use_center_test = use_center_test
        self.slots: List[ParkingSlot] = []
        self.load()

    # ------------------------------------------------------------------ I/O
    def load(self) -> None:
        """Load parking slots from :attr:`config_path` (no-op if missing)."""
        if not os.path.isfile(self.config_path):
            logger.warning("Slot config '%s' not found; starting empty.", self.config_path)
            self.slots = []
            return
        try:
            with open(self.config_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            self.slots = [
                ParkingSlot(id=int(s["id"]), points=[tuple(p) for p in s["points"]])
                for s in data.get("slots", [])
            ]
            logger.info("Loaded %d parking slots from '%s'.", len(self.slots), self.config_path)
        except (json.JSONDecodeError, KeyError, TypeError):
            logger.exception("Failed to parse slot config '%s'.", self.config_path)
            self.slots = []

    def save(self, slots: Optional[List[dict]] = None) -> None:
        """Persist slots to :attr:`config_path`.

        Args:
            slots: Optional list of ``{"id", "points"}`` dicts. When provided it
                replaces the in-memory slots before saving.
        """
        if slots is not None:
            self.slots = [
                ParkingSlot(id=int(s["id"]), points=[tuple(p) for p in s["points"]])
                for s in slots
            ]
        os.makedirs(os.path.dirname(self.config_path) or ".", exist_ok=True)
        payload = {
            "meta": {"description": "Parking slot configuration generated by the editor."},
            "slots": [s.to_dict() for s in self.slots],
        }
        with open(self.config_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        logger.info("Saved %d parking slots to '%s'.", len(self.slots), self.config_path)

    # -------------------------------------------------------------- occupancy
    def update(self, detections: List[Detection]) -> None:
        """Recompute occupancy for every slot from current ``detections``."""
        for slot in self.slots:
            slot_rect = slot.bounding_rect
            best_iou = 0.0
            occupied = False
            for det in detections:
                iou = compute_iou(slot_rect, det.bbox)
                if iou > best_iou:
                    best_iou = iou
                if iou >= self.iou_threshold:
                    occupied = True
                    break
                if self.use_center_test and slot.contains_point(det.center):
                    occupied = True
                    break
            slot.occupied = occupied
            slot.iou = round(best_iou, 3)

    # ------------------------------------------------------------- statistics
    @property
    def total(self) -> int:
        """Total number of configured slots."""
        return len(self.slots)

    @property
    def occupied_count(self) -> int:
        """Number of currently occupied slots."""
        return sum(1 for s in self.slots if s.occupied)

    @property
    def available_count(self) -> int:
        """Number of currently available slots."""
        return self.total - self.occupied_count

    @property
    def occupancy_percentage(self) -> float:
        """Occupancy as a percentage in ``[0, 100]``."""
        return round((self.occupied_count / self.total) * 100.0, 1) if self.total else 0.0

    def stats(self) -> Dict[str, float]:
        """Return aggregate statistics as a JSON-friendly dict."""
        return {
            "total": self.total,
            "occupied": self.occupied_count,
            "available": self.available_count,
            "occupancy_percentage": self.occupancy_percentage,
        }
