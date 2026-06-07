# Smart Parking Detection System

A real-time, web-based parking occupancy detector built with **Python, OpenCV
and YOLOv8**. It detects vehicles in a live webcam, CCTV/IP camera stream, or an
uploaded video file, maps them onto user-defined parking slots, and shows a
modern dashboard with live occupancy, an interactive slot editor, an occupancy
gauge, a historical graph, snapshots, and CSV export.

---

## Features

- **Multiple sources** — webcam, RTSP/HTTP IP camera, or uploaded video file.
- **Real-time detection** — YOLOv8 (Ultralytics) restricted to vehicle classes
  (car, motorcycle, bus, truck).
- **Slot definition** — JSON config file **and** an in-browser click-to-define
  slot editor (4 corners per slot, polygon-based).
- **Occupancy logic** — IoU between vehicle boxes and slots (configurable
  threshold, default `0.25`) **OR** vehicle-center-inside-polygon test.
- **Visual overlay** — green polygon for available, red for occupied, vehicle
  boxes, and an on-frame HUD.
- **Dashboard** — total / occupied / available counts, occupancy percentage
  gauge, live FPS, responsive layout, and **dark mode**.
- **Extras** — snapshot capture, CSV export of occupancy history, and a live
  historical occupancy graph (Chart.js).
- **Quality** — modular OOP design, type hints, docstrings, logging and error
  handling throughout.

---

## Project Structure

```
smart-parking-detection/
│
├── app.py                  # Flask backend, REST API, MJPEG stream, orchestrator
├── detector.py             # VehicleDetector (YOLOv8 wrapper) + Detection dataclass
├── parking_manager.py      # ParkingSlot / ParkingManager: IoU + occupancy logic
├── requirements.txt
├── README.md
│
├── models/
│   └── yolov8n.pt          # auto-downloaded on first run if missing
│
├── config/
│   ├── parking_slots.json  # sample slot polygons
│   └── settings.json       # runtime settings (thresholds, source, etc.)
│
├── static/
│   ├── css/style.css
│   ├── js/app.js
│   └── uploads/            # uploaded videos + snapshots
│
├── templates/
│   └── index.html          # dashboard + slot editor UI
│
├── utils/
│   ├── draw.py             # drawing helpers (slots, boxes, HUD, JPEG encode)
│   └── video_processor.py  # threaded VideoCapture wrapper
│
└── data/                   # reserved for exports/logs
```

---

## Module Overview

| Module | Responsibility |
| --- | --- |
| `detector.py` | Loads YOLOv8 and returns filtered vehicle `Detection` objects. |
| `parking_manager.py` | Loads/saves slot polygons; computes IoU + center tests; aggregates stats. |
| `utils/video_processor.py` | Threaded, low-latency frame grabbing for webcam / IP / file. |
| `utils/draw.py` | Renders slots, detections, the HUD, and JPEG-encodes frames. |
| `app.py` | `ParkingSystem` orchestrator + Flask routes/API + MJPEG streaming. |
| `templates` + `static` | Responsive dashboard, occupancy gauge, history chart, slot editor. |

---

## Setup Instructions

### 1. Prerequisites
- Python **3.11+**
- A webcam (optional), an IP camera URL, or a sample video file.

### 2. Install

```bash
cd smart-parking-detection
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

> The first run downloads `yolov8n.pt` (~6 MB) automatically if it is not
> present in `models/`.

### 3. Run

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

### 4. Use it
1. Pick a source (webcam index, IP/RTSP URL, or upload a video).
2. Click **Open Editor**, click the 4 corners of each parking slot, then
   **Save Slots** (writes `config/parking_slots.json`).
3. Watch live occupancy, capture snapshots, and export CSV.

---

## Configuration

Edit `config/settings.json`:

| Key | Default | Description |
| --- | --- | --- |
| `model_path` | `models/yolov8n.pt` | YOLOv8 weights path. |
| `confidence_threshold` | `0.30` | Min detection confidence. |
| `iou_threshold` | `0.25` | Min IoU to mark a slot occupied. |
| `use_center_test` | `true` | Also occupy if vehicle center is inside a slot. |
| `vehicle_classes` | `[2,3,5,7]` | COCO ids: car, motorcycle, bus, truck. |
| `default_source` | `"0"` | Initial source (webcam index / path / URL). |
| `process_width/height` | `1280 / 720` | Frames are resized to this. |

`config/parking_slots.json` defines slots as polygons:

```json
{
  "slots": [
    { "id": 1, "points": [[80, 200], [230, 200], [230, 360], [80, 360]] }
  ]
}
```

---

## API Documentation

The backend uses **Flask**. All endpoints return JSON unless noted.

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Dashboard HTML page. |
| `GET` | `/video_feed` | MJPEG stream of annotated frames (`multipart/x-mixed-replace`). |
| `GET` | `/api/stats` | Current `total`, `occupied`, `available`, `occupancy_percentage`, `fps`, `error`. |
| `GET` | `/api/slots` | List configured slots. |
| `POST` | `/api/slots` | Save slots. Body: `{"slots":[{"id":1,"points":[[x,y],...]}]}`. |
| `POST` | `/api/source` | Switch source. Body: `{"type":"webcam|ip|file","value":"..."}`. |
| `POST` | `/api/upload` | Upload a video (multipart `file`) and play it. |
| `POST` | `/api/snapshot` | Save current annotated frame; returns `{url}`. |
| `GET` | `/api/raw_frame` | Latest raw frame as JPEG (used by the editor). |
| `GET` | `/api/history` | Rolling occupancy history for the graph. |
| `GET` | `/api/export_csv` | Download occupancy history as CSV. |
| `POST` | `/api/toggle_detections` | Toggle vehicle box overlay. |

### Example

```bash
curl http://127.0.0.1:5000/api/stats
# {"total":12,"occupied":5,"available":7,"occupancy_percentage":41.7,"fps":18.3,"error":null}
```

---

## Parking Slot Logic

For each slot, every detected vehicle is tested:

1. **IoU** between the vehicle box and the slot's axis-aligned bounding
   rectangle. If `IoU >= iou_threshold` → **occupied**.
2. Otherwise, if `use_center_test` is on and the vehicle **center** lies inside
   the slot polygon → **occupied**.
3. If no vehicle matches → **available**.

---

## Screenshots

> Add your own screenshots here after running the app.

| Dashboard | Slot Editor |
| --- | --- |
| `![Dashboard](static/uploads/your-dashboard.png)` | `![Editor](static/uploads/your-editor.png)` |

Use the **📸 Snapshot** button to capture the live annotated feed; the saved
image lands in `static/uploads/`.

---

## Troubleshooting

- **Webcam not opening**: try a different index (`0`, `1`, …) or close other
  apps using the camera.
- **Slow / low FPS**: use a GPU build of PyTorch, lower `process_width/height`,
  or use a lighter video.
- **Slots misaligned**: re-run the editor — slot coordinates are stored in the
  processed frame resolution (`process_width × process_height`).

---

## Tech Stack

Python 3.11+ · Flask · OpenCV · NumPy · Ultralytics YOLOv8 · Chart.js
