"""Vehicle detection module built on top of YOLOv8 (Ultralytics).

This module exposes:
    * ``Detection``  - a light-weight dataclass describing a single detected box.
    * ``VehicleDetector`` - an OOP wrapper around the YOLOv8 model that filters
      predictions down to vehicle classes (car, motorcycle, bus, truck).

The detector is intentionally decoupled from parking logic so it can be reused
or swapped (e.g. for a different model) without touching the rest of the system.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    from ultralytics import YOLO
except ImportError:  # pragma: no cover - handled gracefully at runtime
    YOLO = None  # type: ignore


@dataclass
class Detection:
    """A single detected object.

    Attributes:
        x1, y1, x2, y2: Bounding box corners in pixel coordinates.
        confidence: Model confidence score in the range ``[0, 1]``.
        class_id: COCO class id.
        class_name: Human readable class name.
    """

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        """Return the box as ``(x1, y1, x2, y2)``."""
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def center(self) -> Tuple[float, float]:
        """Return the box center as ``(cx, cy)``."""
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def to_dict(self) -> dict:
        """Serialise the detection to a JSON-friendly dict."""
        return {
            "bbox": [self.x1, self.y1, self.x2, self.y2],
            "confidence": self.confidence,
            "class_id": self.class_id,
            "class_name": self.class_name,
        }


class VehicleDetector:
    """Detect vehicles in an image using a YOLOv8 model.

    Args:
        model_path: Path to a ``.pt`` weights file. If the file does not exist,
            the Ultralytics package will attempt to download the named model
            (e.g. ``yolov8n.pt``).
        confidence: Minimum confidence threshold for keeping a detection.
        vehicle_classes: COCO class ids treated as vehicles. Defaults to
            car (2), motorcycle (3), bus (5) and truck (7).
        device: Optional torch device string (``"cpu"``, ``"cuda:0"`` ...).
    """

    #: Default COCO vehicle class id -> name mapping.
    DEFAULT_VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.30,
        vehicle_classes: Optional[Sequence[int]] = None,
        device: Optional[str] = None,
    ) -> None:
        if YOLO is None:
            raise ImportError(
                "The 'ultralytics' package is required. Install it with "
                "'pip install ultralytics'."
            )

        # Fall back to the auto-downloadable model name if the local file
        # is missing so first-run users are not blocked.
        resolved_path = model_path
        if not os.path.isfile(model_path):
            logger.warning(
                "Model file '%s' not found; falling back to auto-download of "
                "'yolov8n.pt'.",
                model_path,
            )
            resolved_path = "yolov8n.pt"

        logger.info("Loading YOLOv8 model from '%s'...", resolved_path)
        self.model = YOLO(resolved_path)
        if device:
            try:
                self.model.to(device)
            except Exception:  # pragma: no cover - device may be unavailable
                logger.exception("Could not move model to device '%s'.", device)

        self.confidence = confidence
        self.vehicle_classes = dict(self.DEFAULT_VEHICLE_CLASSES)
        if vehicle_classes is not None:
            self.vehicle_classes = {
                cid: self.DEFAULT_VEHICLE_CLASSES.get(cid, str(cid))
                for cid in vehicle_classes
            }
        logger.info("VehicleDetector ready (classes=%s).", list(self.vehicle_classes))

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run inference on a single BGR frame.

        Args:
            frame: Image as a ``numpy`` array in BGR (OpenCV) order.

        Returns:
            A list of :class:`Detection` objects restricted to vehicle classes.
        """
        if frame is None or frame.size == 0:
            return []

        try:
            results = self.model(frame, verbose=False, conf=self.confidence)
        except Exception:  # pragma: no cover - inference failure is non-fatal
            logger.exception("YOLOv8 inference failed.")
            return []

        detections: List[Detection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                class_id = int(box.cls[0])
                if class_id not in self.vehicle_classes:
                    continue
                conf = float(box.conf[0])
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
                detections.append(
                    Detection(
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        confidence=conf,
                        class_id=class_id,
                        class_name=self.vehicle_classes[class_id],
                    )
                )
        return detections
