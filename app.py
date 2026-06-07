"""Flask backend for the Smart Parking Detection System.

Responsibilities:
    * Orchestrate the detector, parking manager and video processor inside a
      single background processing thread (``ParkingSystem``).
    * Serve the dashboard (``/``) and an MJPEG video stream (``/video_feed``).
    * Expose a small JSON/REST API for stats, history, slot editing, source
      switching, video upload, snapshots and CSV export.

Run with:  ``python app.py``  then open http://127.0.0.1:5000
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import threading
import time
from collections import deque
from datetime import datetime
from typing import Deque, Dict, List, Optional, Union

import cv2
from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    send_file,
    send_from_directory,
)
from werkzeug.utils import secure_filename

from detector import VehicleDetector
from parking_manager import ParkingManager
from utils import draw
from utils.video_processor import VideoProcessor

# --------------------------------------------------------------------------- #
# Configuration & logging
# --------------------------------------------------------------------------- #
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SETTINGS_PATH = os.path.join(BASE_DIR, "config", "settings.json")
SLOTS_PATH = os.path.join(BASE_DIR, "config", "parking_slots.json")
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
DATA_DIR = os.path.join(BASE_DIR, "data")
ALLOWED_VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


def load_settings() -> Dict:
    """Load runtime settings, falling back to sensible defaults."""
    defaults = {
        "model_path": "models/yolov8n.pt",
        "confidence_threshold": 0.30,
        "iou_threshold": 0.25,
        "use_center_test": True,
        "vehicle_classes": [2, 3, 5, 7],
        "default_source": "0",
        "process_width": 1280,
        "process_height": 720,
        "history_max_points": 500,
        "log_level": "INFO",
    }
    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as fh:
            defaults.update(json.load(fh))
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    return defaults


SETTINGS = load_settings()

logging.basicConfig(
    level=getattr(logging, SETTINGS.get("log_level", "INFO"), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("smart_parking")


# --------------------------------------------------------------------------- #
# Core orchestrator
# --------------------------------------------------------------------------- #
class ParkingSystem:
    """Owns the detection pipeline and the latest annotated frame + stats.

    A single background thread grabs frames, runs detection, updates occupancy,
    renders the overlay and records a rolling history of statistics.
    """

    def __init__(self, settings: Dict) -> None:
        self.settings = settings
        self.detector = VehicleDetector(
            model_path=os.path.join(BASE_DIR, settings["model_path"]),
            confidence=settings["confidence_threshold"],
            vehicle_classes=settings["vehicle_classes"],
        )
        self.manager = ParkingManager(
            config_path=SLOTS_PATH,
            iou_threshold=settings["iou_threshold"],
            use_center_test=settings["use_center_test"],
        )
        self.target_size = (settings["process_width"], settings["process_height"])

        self._video: Optional[VideoProcessor] = None
        self._source: Union[int, str] = settings["default_source"]
        self._lock = threading.Lock()
        self._annotated: Optional["cv2.Mat"] = None
        self._raw: Optional["cv2.Mat"] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None

        self.fps = 0.0
        self.show_detections = True
        self.history: Deque[Dict] = deque(maxlen=settings["history_max_points"])
        self.error: Optional[str] = None

    # ------------------------------------------------------------- lifecycle
    def set_source(self, source: Union[int, str]) -> None:
        """Switch the input source and (re)start the processing pipeline."""
        logger.info("Switching source to %r.", source)
        self.stop()
        self._source = source
        self.error = None
        self.start()

    def start(self) -> None:
        """Open the video source and launch the processing thread."""
        try:
            self._video = VideoProcessor(
                self._source, loop_file=True, target_size=self.target_size
            ).start()
        except RuntimeError as exc:
            self.error = str(exc)
            logger.error("Failed to start source: %s", exc)
            return
        self._running = True
        self._thread = threading.Thread(target=self._process_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop processing and release the current source."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._video is not None:
            self._video.stop()
            self._video = None

    # --------------------------------------------------------------- pipeline
    def _process_loop(self) -> None:
        """Background loop: grab -> detect -> update -> render."""
        assert self._video is not None
        prev = time.time()
        while self._running:
            frame = self._video.read()
            if frame is None:
                if not self._video.is_running:
                    self.error = "Video source ended or is unavailable."
                    break
                time.sleep(0.01)
                continue

            detections = self.detector.detect(frame)
            self.manager.update(detections)

            annotated = frame.copy()
            draw.draw_slots(annotated, self.manager.slots)
            if self.show_detections:
                draw.draw_detections(annotated, detections)

            now = time.time()
            dt = now - prev
            prev = now
            inst_fps = 1.0 / dt if dt > 0 else 0.0
            self.fps = 0.9 * self.fps + 0.1 * inst_fps  # smoothed

            stats = self.manager.stats()
            draw.draw_hud(
                annotated,
                stats["total"],
                stats["occupied"],
                stats["available"],
                stats["occupancy_percentage"],
                self.fps,
            )

            with self._lock:
                self._annotated = annotated
                self._raw = frame
            self._record_history(stats)

    def _record_history(self, stats: Dict, interval: float = 2.0) -> None:
        """Append a stats sample to history at most every ``interval`` seconds."""
        now = time.time()
        if self.history and (now - self.history[-1]["_t"]) < interval:
            return
        self.history.append(
            {
                "_t": now,
                "time": datetime.now().strftime("%H:%M:%S"),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                **stats,
            }
        )

    # ----------------------------------------------------------------- access
    def get_annotated_jpeg(self) -> Optional[bytes]:
        """Return the latest annotated frame encoded as JPEG bytes."""
        with self._lock:
            frame = None if self._annotated is None else self._annotated.copy()
        return draw.encode_jpeg(frame) if frame is not None else None

    def get_raw_frame(self):
        """Return a copy of the latest raw (un-annotated) frame."""
        with self._lock:
            return None if self._raw is None else self._raw.copy()

    def reload_slots(self) -> None:
        """Reload slot definitions from disk (after the editor saves)."""
        self.manager.load()


# Instantiate the global system and start the default source.
system = ParkingSystem(SETTINGS)
system.start()


# --------------------------------------------------------------------------- #
# Flask app & routes
# --------------------------------------------------------------------------- #
app = Flask(__name__)


@app.route("/")
def index() -> str:
    """Render the dashboard page."""
    return render_template("index.html")


def _mjpeg_generator():
    """Yield multipart MJPEG chunks of the annotated stream."""
    boundary = b"--frame\r\n"
    while True:
        jpeg = system.get_annotated_jpeg()
        if jpeg is None:
            time.sleep(0.05)
            continue
        yield boundary + b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
        time.sleep(0.03)  # ~30 fps cap for the stream


@app.route("/video_feed")
def video_feed() -> Response:
    """MJPEG video stream of the annotated frames."""
    return Response(
        _mjpeg_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/stats")
def api_stats() -> Response:
    """Return current occupancy statistics and FPS as JSON."""
    stats = system.manager.stats()
    stats.update({"fps": round(system.fps, 1), "error": system.error})
    return jsonify(stats)


@app.route("/api/slots", methods=["GET", "POST"])
def api_slots() -> Response:
    """GET current slots, or POST a new list to save and reload them.

    POST body: ``{"slots": [{"id": 1, "points": [[x,y], ...]}, ...]}``
    """
    if request.method == "GET":
        return jsonify({"slots": [s.to_dict() for s in system.manager.slots]})

    data = request.get_json(silent=True) or {}
    slots = data.get("slots")
    if not isinstance(slots, list):
        return jsonify({"error": "Expected a 'slots' list."}), 400
    try:
        system.manager.save(slots)
        system.reload_slots()
    except Exception as exc:  # pragma: no cover
        logger.exception("Failed to save slots.")
        return jsonify({"error": str(exc)}), 500
    return jsonify({"status": "ok", "count": len(system.manager.slots)})


@app.route("/api/source", methods=["POST"])
def api_source() -> Response:
    """Switch the active video source.

    POST body: ``{"type": "webcam"|"ip"|"file", "value": "<index|url|filename>"}``
    """
    data = request.get_json(silent=True) or {}
    src_type = data.get("type")
    value = data.get("value", "")

    if src_type == "webcam":
        source: Union[int, str] = str(value or "0")
    elif src_type == "ip":
        if not value:
            return jsonify({"error": "Missing IP/RTSP URL."}), 400
        source = value
    elif src_type == "file":
        path = os.path.join(UPLOAD_DIR, secure_filename(value))
        if not os.path.isfile(path):
            return jsonify({"error": f"File not found: {value}"}), 404
        source = path
    else:
        return jsonify({"error": "Invalid source type."}), 400

    system.set_source(source)
    return jsonify({"status": "ok", "error": system.error})


@app.route("/api/upload", methods=["POST"])
def api_upload() -> Response:
    """Upload a video file and switch to it as the active source."""
    if "file" not in request.files:
        return jsonify({"error": "No file part."}), 400
    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "No file selected."}), 400

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_VIDEO_EXT:
        return jsonify({"error": f"Unsupported extension '{ext}'."}), 400

    filename = secure_filename(file.filename)
    path = os.path.join(UPLOAD_DIR, filename)
    file.save(path)
    logger.info("Uploaded video saved to %s", path)
    system.set_source(path)
    return jsonify({"status": "ok", "filename": filename, "error": system.error})


@app.route("/api/snapshot", methods=["POST"])
def api_snapshot() -> Response:
    """Save the current annotated frame to disk and return its URL."""
    jpeg = system.get_annotated_jpeg()
    if jpeg is None:
        return jsonify({"error": "No frame available."}), 503
    name = f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    path = os.path.join(UPLOAD_DIR, name)
    with open(path, "wb") as fh:
        fh.write(jpeg)
    return jsonify({"status": "ok", "url": f"/static/uploads/{name}", "filename": name})


@app.route("/api/raw_frame")
def api_raw_frame() -> Response:
    """Return the latest raw (un-annotated) frame as a JPEG image.

    Used by the slot editor as a still background to click corners on.
    """
    frame = system.get_raw_frame()
    if frame is None:
        return jsonify({"error": "No frame available."}), 503
    jpeg = draw.encode_jpeg(frame, quality=90)
    return Response(jpeg, mimetype="image/jpeg")


@app.route("/api/history")
def api_history() -> Response:
    """Return the rolling occupancy history (for the dashboard graph)."""
    return jsonify(
        {
            "history": [
                {k: v for k, v in item.items() if k != "_t"}
                for item in system.history
            ]
        }
    )


@app.route("/api/export_csv")
def api_export_csv() -> Response:
    """Export the occupancy history as a downloadable CSV file."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["timestamp", "total", "occupied", "available", "occupancy_percentage"])
    for item in system.history:
        writer.writerow(
            [
                item.get("timestamp", ""),
                item.get("total", 0),
                item.get("occupied", 0),
                item.get("available", 0),
                item.get("occupancy_percentage", 0),
            ]
        )
    mem = io.BytesIO(buffer.getvalue().encode("utf-8"))
    mem.seek(0)
    fname = f"occupancy_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return send_file(mem, mimetype="text/csv", as_attachment=True, download_name=fname)


@app.route("/static/uploads/<path:filename>")
def uploaded_file(filename: str):
    """Serve uploaded media (snapshots, videos)."""
    return send_from_directory(UPLOAD_DIR, filename)


@app.route("/api/toggle_detections", methods=["POST"])
def api_toggle_detections() -> Response:
    """Toggle drawing of vehicle bounding boxes on the stream."""
    system.show_detections = not system.show_detections
    return jsonify({"show_detections": system.show_detections})


if __name__ == "__main__":
    # threaded=True is required so the MJPEG stream and API can be served
    # concurrently. use_reloader=False prevents the model loading twice.
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True, use_reloader=False)
