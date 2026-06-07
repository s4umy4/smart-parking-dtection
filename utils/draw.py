"""Drawing helpers for rendering detections, slots and the HUD overlay.

All functions draw *in place* on a BGR frame (the OpenCV convention) and return
the same frame for convenient chaining.
"""

from __future__ import annotations

from typing import List, Sequence

import cv2
import numpy as np

# BGR colors
GREEN = (0, 200, 0)
RED = (0, 0, 230)
YELLOW = (0, 215, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
PANEL = (25, 25, 25)


def draw_slots(frame: np.ndarray, slots: Sequence, show_id: bool = True) -> np.ndarray:
    """Draw parking slots: green polygon for free, red for occupied.

    Args:
        frame: BGR image to draw on.
        slots: Iterable of ``ParkingSlot`` objects.
        show_id: Whether to label each slot with its id.
    """
    overlay = frame.copy()
    for slot in slots:
        color = RED if slot.occupied else GREEN
        pts = slot.polygon.reshape((-1, 1, 2))
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
        if show_id:
            cx = int(np.mean(slot.polygon[:, 0]))
            cy = int(np.mean(slot.polygon[:, 1]))
            label = str(slot.id)
            cv2.putText(frame, label, (cx - 8, cy + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2, cv2.LINE_AA)
    # Blend the translucent fill back onto the frame.
    cv2.addWeighted(overlay, 0.30, frame, 0.70, 0, frame)
    return frame


def draw_detections(frame: np.ndarray, detections: List, color=YELLOW) -> np.ndarray:
    """Draw vehicle bounding boxes with class label and confidence."""
    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det.bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{det.class_name} {det.confidence:.2f}"
        cv2.putText(frame, label, (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return frame


def draw_hud(
    frame: np.ndarray,
    total: int,
    occupied: int,
    available: int,
    percentage: float,
    fps: float,
) -> np.ndarray:
    """Render a compact stats panel in the top-left corner of the frame."""
    h, w = frame.shape[:2]
    panel_w, panel_h = 250, 130
    sub = frame[10:10 + panel_h, 10:10 + panel_w].copy()
    box = np.full_like(sub, PANEL)
    cv2.addWeighted(box, 0.6, sub, 0.4, 0, sub)
    frame[10:10 + panel_h, 10:10 + panel_w] = sub

    x, y = 22, 38
    cv2.putText(frame, "PARKING STATUS", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2, cv2.LINE_AA)
    lines = [
        (f"Total:     {total}", WHITE),
        (f"Occupied:  {occupied}", RED),
        (f"Available: {available}", GREEN),
        (f"Usage:     {percentage:.1f}%", YELLOW),
        (f"FPS:       {fps:.1f}", WHITE),
    ]
    for i, (text, color) in enumerate(lines):
        cv2.putText(frame, text, (x, y + 22 + i * 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return frame


def encode_jpeg(frame: np.ndarray, quality: int = 80) -> bytes:
    """Encode a BGR frame to JPEG bytes for MJPEG streaming."""
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    ok, buf = cv2.imencode(".jpg", frame, params)
    return buf.tobytes() if ok else b""
