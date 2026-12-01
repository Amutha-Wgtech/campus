# Retail Monitoring AI Inference System — Technical Documentation

## 1. System Overview

This system provides an end-to-end Computer Vision inference pipeline tailored for retail security and analytics. It seamlessly combines:
1. **Automated Face Blurring**: Prior to any analytics processing, faces are detected using a lightweight face detection PyTorch model (`face_yolov8n.pt`) and blurred using Gaussian blur to guarantee customer and staff privacy.
2. **YOLOv9 Person Detection & Tracking**: Using `yolov9c.pt` with ByteTrack to track individuals continuously with stable track IDs across video frames.
3. **Cashier vs Customer Classification**: Differentiates female cashiers wearing **blue coats** behind checkout desks from foreground customers using HSV color filtering and spatial counter desk ROI boundaries. Customers in front of counters are strictly classified as `Customer` and never as staff.
4. **Retail Monitoring Modules**:
   - **Use Case 1 (Shoplifting Detection)**: Analyzes shopper pose trajectories (arm reach towards shelf followed by concealment at waistband/pocket) using `yolov8n-pose.pt` and `pose_features.py` over the full 30.0s video.
   - **Use Case 2 (Queue Management)**: Monitors checkout lines in real time over the full 50.0s video and raises an alert whenever a customer waits for more than **30 seconds**.
   - **Use Case 3 (Billing Counter Monitoring)**: Monitors cashier zones over the full 50.0s video and flags an alert whenever no staff member is present at an active checkout counter (e.g. Counter 3).
   - **Use Case 4 (Total Occupancy Monitoring)**: Computes live headcount of shoppers and customers across the store floor in real time over the full 38.8s video, providing continuous people counting without arbitrary capacity limits or alert popups.
5. **Alert Snapshots & Evidence Archiving**: Automatically captures and saves high-resolution annotated JPEG frames into `alerts/` whenever a shoplifting or queue/billing alert triggers, with all incident metadata recorded in `alerts/alerts_summary.json`.
6. **Full-Length Video Processing**: Every video is processed completely from start to finish without truncation.

---

## 2. Directory & File Structure

```
Retail_inference/
├── requirements.txt            # Python dependencies (PyTorch, Ultralytics, OpenCV, Lapx, etc.)
├── face_yolov8n.pt             # Pretrained YOLOv8 face detection weights
├── yolov9c.pt                  # Pretrained YOLOv9 person detection weights
├── yolov8n-pose.pt             # Pretrained YOLOv8 pose keypoint weights
│
├── face_blur.py                # Standalone face detection & Gaussian blurring module
├── retail_inference.py         # Unified multi-usecase runner & pipeline orchestrator
│
├── shoplifting_detection.py    # Use Case 1: Pose-based suspicious shoplifting detection plugin
├── billing_station.py          # Use Case 3: Cashier staff presence & unattended counter plugin
├── queue_management.py         # Use Case 2: Customer queue dwell & 30s wait alert plugin
├── occupancy_count.py          # Use Case 4: Real-time area headcount & capacity limit plugin
├── pose_features.py            # Keypoint smoothing, vector normalization & concealment scoring
│
├── engine/                     # Core runtime utilities supporting retail plugins
│   ├── __init__.py             # Engine package initialization
│   ├── alerts.py               # Asynchronous alert dispatcher & event storage
│   ├── logging_setup.py        # Centralized structured logging
│   ├── plugins.py              # Plugin interface definitions
│   ├── pose_features.py        # Re-export wrapper for root pose_features
│   ├── retail_common.py        # PeopleView tracker, HUD overlays, bounding box drawing
│   ├── retail_counts.py        # Incident logging & minute-level analytics aggregation
│   ├── roi.py                  # Geometric utilities, point-in-polygon & bounding box normalizers
│   ├── use_cases.py            # Canonical use case name identifiers
│   └── util.py                 # Environment variable configuration helpers
│
├── data/                       # Input video feeds
│   ├── usecase1.mp4            # Supermarket aisle clip (750 frames, 30.0s)
│   ├── usecase-2 billing .mp4  # Checkout counters clip (1200 frames, 50.0s)
│   └── usecase-4 shop.mp4      # Store floor clip (1163 frames, 38.8s)
│
├── alerts/                     # Evidence frame snapshots saved when alerts trigger
│   ├── alerts_summary.json     # Complete structured JSON event log
│   ├── usecase1_shoplifting_frame*.jpg
│   ├── usecase2_queue_wait_frame*.jpg
│   └── usecase3_billing_unattended_*.jpg
│
└── outputs/                    # Full-length separate output videos per use case
    ├── usecase1_shoplifting.mp4        # Use Case 1 (750 frames, 30.00s)
    ├── usecase2_queue_management.mp4  # Use Case 2 (1200 frames, 50.00s)
    ├── usecase3_billing_counter.mp4   # Use Case 3 (1200 frames, 50.00s)
    └── usecase4_occupancy.mp4         # Use Case 4 (1163 frames, 38.77s)
```

---

## 3. Comprehensive File-by-File Breakdown

### 3.1. `requirements.txt`
- **Purpose**: Declares all Python packages needed to run face blurring, YOLOv9 tracking, and retail analytics.
- **Key Dependencies**:
  - `torch>=2.0.0`, `torchvision>=0.15.0`: Deep learning backend with CUDA acceleration.
  - `ultralytics>=8.2.0`: YOLOv9, YOLOv8-Face, and YOLO-Pose framework.
  - `opencv-python>=4.8.0`: Video I/O, image transformations, drawing overlays, and Gaussian blur.
  - `lapx>=0.5.11`: Fast linear assignment solver for ByteTrack object tracking.
  - `shapely>=2.0.0` & `scipy>=1.10.0`: Spatial geometry and numerical utilities.

### 3.2. `face_blur.py`
- **Purpose**: Detects human faces in video frames and applies an adaptive Gaussian blur to obscure identities while preserving scene context.
- **Core Components**:
  - `FaceBlurrer(model_path, conf_threshold, blur_kernel_size)`: Loads `face_yolov8n.pt` and executes fast face bounding box inference.
  - `blur_faces(frame, faces)`: Extracts each detected face bounding box, applies adaptive Gaussian blur `(kw, kh)` proportional to face dimensions, and replaces the face ROI in the frame.
  - `blur_video(input_path, output_path)`: Batch CLI utility to convert any raw video into a privacy-compliant face-blurred video.

### 3.3. `retail_inference.py`
- **Purpose**: The main orchestrator connecting Face Blurring, YOLOv9 Person Tracking, and the 4 Retail Monitoring use cases into a single executable pipeline.
- **Key Methods**:
  - `run_shoplifting(video_path, output_path)`: Blurs faces, tracks skeletal keypoints with `yolov8n-pose.pt`, evaluates reach-and-conceal gestures, and raises real-time shoplifting detected alerts.
  - `run_billing_and_queue(video_path, output_path, max_wait_seconds=30.0)`: Blurs faces, tracks people with YOLOv9, calculates customer queue dwell time (alerting at >30s), and checks cashier presence across checkout counters (alerting when unattended).
  - `run_occupancy(video_path, output_path)`: Blurs faces, tracks live store headcount using YOLOv9 with high-resolution tracking (`imgsz=960, conf=0.15`) ensuring no shoppers are missed.
  - `draw_alert_banner(...)` & `draw_panel(...)`: Renders high-visibility alert headers and translucent HUD telemetry.

### 3.4. `shoplifting_detection.py` (Use Case 1)
- **Purpose**: Shoplifting detection using pose temporal windows and geometric rule gating.
- **Detection Logic**:
  - **Clean Normal Observation**: Normal shoppers (and customers inspecting merchandise) are marked with standard green bounding boxes `Person #{tid}` and HUD `Status: Normal`. No false alarms or clutter tags are displayed during browsing.
  - **Pocket Placement / Concealment Trigger**: Only when the wrist holding the product lowers down into the pocket/waistband area ($y_{\text{wrist}} \ge y_{\text{hip}} - 0.35 \cdot h_{\text{torso}}$) and sustains pocket insertion/closure for $\ge 0.5\text{s}$ (12 frames) with the second hand assisting at the jacket/pocket, the system confirms theft and triggers `ALERT: SHOPLIFTING DETECTED!`.
  - **Dynamic Exit De-alerting**: As soon as the shoplifter exits the camera field of view, the alert banner is immediately cleared, and the telemetry status seamlessly reverts to `Status: Normal` (Green).
  - **Overlapping Box Deduplication**: Filters out secondary duplicate upper-body/head boxes using IoU and containment suppression (`iou_thresh=0.35, contain_thresh=0.55`), preventing any single person from being counted twice.
  - Upon confirmed pocket concealment, raises a `shoplifting_detected` alert with bounding box, HUD telemetry, and high-resolution snapshot images.
  - Includes a standalone CLI entrypoint (`if __name__ == "__main__":`).

### 3.5. `pose_features.py`
- **Purpose**: Standalone mathematical functions for pose vector smoothing and concealment score computation.
- **Key Functions**:
  - `visible_frac(kp)`: Measures confident joint visibility. Occluded joints behind counters are rejected.
  - `clean_xy(kp)`: Interpolates missing joints and applies a rolling median filter to eliminate detector jitter.
  - `normalize_window(kp)`: Computes scale- and translation-invariant torso coordinates.
  - `concealment_score(kp, fps, shelf_zone, min_hold, body_zone_top)`: Core heuristic that detects when an arm extends towards a shelf and subsequent wrist settles at waistband/pocket height for $\ge$ `min_hold` duration.

### 3.6. `queue_management.py` (Use Case 2)
- **Purpose**: Monitors customer queues, line length, and individual waiting times.
- **Detection Logic**:
  - Checks customer entry into designated queue zones using foot points and lower-body overlap.
  - Maintains individual timers for each customer from the moment they enter the queue.
  - Triggers a `queue_person_wait_long` alert when wait duration exceeds **30 seconds** (`QUEUE_PERSON_WAIT_STEP_SECONDS = 30.0`).
  - Supports edge-triggered queue cleared and headcount capacity breaches.
  - Includes a standalone CLI entrypoint (`if __name__ == "__main__":`).

### 3.7. `billing_station.py` & `run_billing_counter` (Use Case 3)
- **Purpose**: Billing counter monitoring for cashier presence, unattended checkout stations, and customer wait times.
- **Detection Logic**:
  - Monitors defined Cashier Zones (`cashier_1`, `cashier_2`, `cashier_3`) and corresponding customer queue corridors (`customer_1`, `customer_2`, `customer_3`).
  - **Staff Gating**: Only flags an unattended counter if customers are actively waiting in queue at that specific counter. Empty / inactive counters are cleanly marked as `Closed / Inactive` without raising false unattended alerts.
  - **15-Second Customer Wait Threshold**: When a customer waits at an unattended counter for $> 15.0\text{s}$ (`unattended_seconds=15.0`), the system triggers high-severity alert `ALERT: NO STAFF PRESENT AT {COUNTER} (CUSTOMER #{tid} WAITING > 15s)!`.
  - **Persistent In-Frame Alert Retention**: The alert banner, red counter highlight, and customer alert bounding box persist continuously on every frame while the waiting customer remains in the camera frame, automatically clearing only once the customer exits or leaves the frame.
  - **Full HUD Counts**: Renders real-time `Total Customers`, `Staff Present`, and `Waiting at Unattended Counter` headcount breakdown in the upper HUD panel.
  - When cashier returns, counter status updates to `Staff Present` (Green) and waiting timers reset.

### 3.8. `occupancy_count.py` (Use Case 4)
- **Purpose**: Live people counting within defined zones and store-wide capacity alerting.
- **Detection Logic**:
  - Uses `PeopleView` to track all confirmed persons and prevent flicker from 1-frame detector dropouts.
  - Compares stable accepted count against zone `max_people` limit.
  - Emits `occupancy_count` alerts whenever the count changes or when capacity limit is breached.
  - Includes a standalone CLI entrypoint (`if __name__ == "__main__":`).

### 3.9. `engine/` Modules
- **`engine/alerts.py`**: Thread-safe alert queue and `send_detection_to_django` function for dispatching structured incident alerts.
- **`engine/logging_setup.py`**: Configures console logging with timestamps and severity levels.
- **`engine/util.py`**: Reads float and integer settings from environment variables with fallback defaults.
- **`engine/use_cases.py`**: Canonical string normalizer mapping inputs like "shoplifting", "queue", "billing", "occupancy" to uniform constants.
- **`engine/roi.py`**: Implements Ray Casting (`_point_in_polygon`), coordinate normalization, and bounding box parsing.
- **`engine/retail_common.py`**: Core rendering library (`draw_zone`, `draw_person`, `draw_panel`) and host-side tracker (`PeopleView`, `TrackedPerson`).
- **`engine/retail_counts.py`**: Analytics incident state tracker (`IncidentLog`) and sampling interface (`MinuteSampler`).
- **`engine/plugins.py`**: Defines base interface `FramePlugin`.
- **`engine/pose_features.py`**: Re-exports `pose_features` so existing plugin imports remain fully functional.

---

## 4. How to Run

### Run All 4 Use Cases Together:
```bash
python3 retail_inference.py --usecase all
```

### Run Individual Use Cases (Generates Separate Output Videos):
- **Use Case 1 (Shoplifting Detection)** -> `outputs/usecase1_shoplifting.mp4`:
  ```bash
  python3 retail_inference.py --usecase 1
  # or standalone:
  python3 shoplifting_detection.py
  ```

- **Use Case 2 (Queue Management — Wait > 30s Alert)** -> `outputs/usecase2_queue_management.mp4`:
  ```bash
  python3 retail_inference.py --usecase 2
  # or standalone:
  python3 queue_management.py
  ```

- **Use Case 3 (Billing Counter Monitoring — Staff Presence Alert)** -> `outputs/usecase3_billing_counter.mp4`:
  ```bash
  python3 retail_inference.py --usecase 3
  # or standalone:
  python3 billing_station.py
  ```

- **Use Case 4 (Total Occupancy Monitoring)** -> `outputs/usecase4_occupancy.mp4`:
  ```bash
  python3 retail_inference.py --usecase 4
  # or standalone:
  python3 occupancy_count.py
  ```

### Run Face Blurring Standalone:
```bash
python3 face_blur.py --input "data/usecase1.mp4" --output "outputs/usecase1_blurred.mp4"
```

---

## 5. Model Weights Details

| Model File | Model Architecture | Source / Origin | Task |
| :--- | :--- | :--- | :--- |
| `face_yolov8n.pt` | YOLOv8n-Face | HuggingFace / ADetailer Face | Real-time face detection & blurring |
| `yolov9c.pt` | YOLOv9-Compact | Ultralytics Official Release | High-accuracy person detection & tracking |
| `yolov8n-pose.pt` | YOLOv8n-Pose | Ultralytics Official Release | 17-point COCO human pose keypoint estimation |
