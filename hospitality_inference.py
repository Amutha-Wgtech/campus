"""Unified Hospitality Monitoring Inference Pipeline.

This script executes the 3 hospitality monitoring use cases with:
1. Automated Face Detection & Blurring using a dedicated YOLO face model.
2. YOLOv9 Person Detection & Tracking with ByteTrack.
3. Real-time use case logic:
   - Use Case 1: Reception Counter
   - Use Case 2: Restaurant
   - Use Case 3: Corridor (Hallway)

Run:
    python3 hospitality_inference.py --usecase all
    python3 hospitality_inference.py --usecase 1
    python3 hospitality_inference.py --usecase 2
    python3 hospitality_inference.py --usecase 3
"""

import os
import sys
import time
import json
import argparse
import cv2
import numpy as np
from ultralytics import YOLO

from face_blur import FaceBlurrer
from engine.logging_setup import logger
from engine.alerts import send_detection_to_django, get_recent_alerts
from engine.retail_common import GREEN, RED, AMBER, WHITE, DARK, draw_panel

TEAL   = (200, 180, 0)
PURPLE = (200, 0, 200)
CYAN   = (255, 200, 0)
GOLD   = (0, 185, 255)   # BGR – hotel staff label colour
GRAY   = (128, 128, 128)

# --- UC1: Reception Zones (Azure Grand: data/hospitality/Reception.mp4) ---
# The camera faces the counter from the lounge. The counter is on the right,
# the service position is immediately in front of it, and the queue extends
# left into the open floor.
DEFAULT_RECEPTION_ZONES = [
    {
        "id": "reception_staff",
        "name": "Staff Area",
        "type": "rectangle",
        "coordinates": {"x1": 0.65, "y1": 0.25, "x2": 0.75, "y2": 0.60},
    },
    {
        "id": "service_desk",
        "name": "Reception Desk",
        "type": "rectangle",
        "coordinates": {"x1": 0.40, "y1": 0.30, "x2": 0.68, "y2": 0.78},
    },
    {
        "id": "queue_waiting",
        "name": "Queue Line / Waiting",
        "type": "rectangle",
        "coordinates": {"x1": 0.10, "y1": 0.22, "x2": 0.45, "y2": 0.92},
    },
    {
        "id": "sofa_skipped",
        "name": "[SKIPPED] Sofa Area",
        "type": "rectangle",
        "coordinates": {"x1": 0.00, "y1": 0.12, "x2": 0.28, "y2": 0.78},
    },
]

# Reception zones for data/receptiion.mp4 (Frontal lobby CCTV: staff counter right, desk center-right, queue center-left)
# Explicitly NO sofa zone as requested by user.
RECEPTIION_ZONES = [
    {
        "id": "reception_staff",
        "name": "Staff Area",
        "type": "rectangle",
        "coordinates": {"x1": 0.77, "y1": 0.08, "x2": 0.99, "y2": 0.55},
    },
    {
        "id": "service_desk",
        "name": "Reception Desk",
        "type": "rectangle",
        "coordinates": {"x1": 0.58, "y1": 0.15, "x2": 0.78, "y2": 0.85},
    },
    {
        "id": "queue_waiting",
        "name": "Queue Line / Waiting",
        "type": "rectangle",
        "coordinates": {"x1": 0.28, "y1": 0.15, "x2": 0.58, "y2": 0.88},
    },
]

# Legacy reception zones (Azure Grand stock footage: data/old/Reception.mp4)
LEGACY_RECEPTION_ZONES = [
    {
        "id": "service_desk",
        "name": "Reception Desk",
        "type": "rectangle",
        "coordinates": {"x1": 0.34, "y1": 0.25, "x2": 0.58, "y2": 0.95},
    },
    {
        "id": "reception_staff",
        "name": "Staff Area",
        "type": "rectangle",
        "coordinates": {"x1": 0.58, "y1": 0.25, "x2": 0.85, "y2": 0.65},
    },
    {
        "id": "queue_waiting",
        "name": "Waiting Area / Queue",
        "type": "rectangle",
        "coordinates": {"x1": 0.03, "y1": 0.25, "x2": 0.34, "y2": 0.85},
    },
]

# --- UC2: Restaurant Zones (New CCTV: Restarunt.mp4) ---
# 9 tables mapped: 5 on the right dining side, 4 on the left (through glass divider).
# Table 8 is the small table at the very top-left of the camera view; keep it in
# the map even when it is empty so the HUD always reports all nine tables.
DEFAULT_RESTAURANT_ZONES = [
    {"id": "table_1", "name": "Table 1 (Center Dining)",  "type": "rectangle", "seats": 4,
     "coordinates": {"x1": 0.58, "y1": 0.52, "x2": 0.82, "y2": 0.82}},
    {"id": "table_2", "name": "Table 2 (Right Wall)",     "type": "rectangle", "seats": 2,
     "coordinates": {"x1": 0.85, "y1": 0.62, "x2": 0.99, "y2": 0.88}},
    {"id": "table_3", "name": "Table 3 (Window Right)",   "type": "rectangle", "seats": 4,
     "coordinates": {"x1": 0.74, "y1": 0.34, "x2": 0.92, "y2": 0.54}},
    {"id": "table_4", "name": "Table 4 (Window Center)",  "type": "rectangle", "seats": 4,
     "coordinates": {"x1": 0.53, "y1": 0.34, "x2": 0.73, "y2": 0.54}},
    {"id": "table_5", "name": "Table 5 (Foreground)",     "type": "rectangle", "seats": 4,
     "coordinates": {"x1": 0.60, "y1": 0.82, "x2": 0.88, "y2": 1.00}},
    {"id": "table_6", "name": "Table 6 (Left Center)",    "type": "rectangle", "seats": 6,
     "coordinates": {"x1": 0.14, "y1": 0.24, "x2": 0.44, "y2": 0.52}},
    {"id": "table_7", "name": "Table 7 (Left Back)",      "type": "rectangle", "seats": 6,
     "coordinates": {"x1": 0.18, "y1": 0.05, "x2": 0.44, "y2": 0.24}},
    {"id": "table_8", "name": "Table 8 (Top Left)",      "type": "rectangle", "seats": 2,
     "coordinates": {"x1": 0.01, "y1": 0.02, "x2": 0.14, "y2": 0.18}},
    {"id": "table_9", "name": "Table 9 (Left Front)",     "type": "rectangle", "seats": 4,
     "coordinates": {"x1": 0.14, "y1": 0.52, "x2": 0.38, "y2": 0.78}},
]

# Restaurant staff zone — the service area near the right wall where the waiter stands
RESTAURANT_STAFF_ZONE = {
    "id": "restaurant_staff",
    "name": "Staff / Service Area",
    "type": "rectangle",
    # Service aisle along the right wall. Appearance checks below are still
    # required, because customers can occasionally sit beside this aisle.
    "coordinates": {"x1": 0.88, "y1": 0.25, "x2": 1.00, "y2": 1.00},
}

# Legacy restaurant zones (Azure Grand stock footage: data/old/restarunt.mp4)
LEGACY_RESTAURANT_ZONES = [
    {"id": "table_1", "name": "Table 1 (Front Left)",    "type": "rectangle", "seats": 4,
     "coordinates": {"x1": 0.01, "y1": 0.62, "x2": 0.38, "y2": 0.98}},
    {"id": "table_2", "name": "Table 2 (Center Dining)",  "type": "rectangle", "seats": 6,
     "coordinates": {"x1": 0.38, "y1": 0.35, "x2": 0.60, "y2": 0.82}},
    {"id": "table_3", "name": "Table 3 (Front Right)",   "type": "rectangle", "seats": 4,
     "coordinates": {"x1": 0.60, "y1": 0.62, "x2": 0.99, "y2": 0.98}},
    {"id": "table_4", "name": "Table 4 (Back Left)",     "type": "rectangle", "seats": 6,
     "coordinates": {"x1": 0.10, "y1": 0.32, "x2": 0.38, "y2": 0.62}},
    {"id": "table_5", "name": "Table 5 (Back Right)",    "type": "rectangle", "seats": 4,
     "coordinates": {"x1": 0.65, "y1": 0.56, "x2": 0.90, "y2": 0.62}},
]

# --- UC3: Corridor Zones ---
DEFAULT_CORRIDOR_ZONES = [
    {
        "id": "corridor_main",
        "name": "Main Corridor",
        "type": "rectangle",
        "coordinates": {"x1": 0.02, "y1": 0.02, "x2": 0.98, "y2": 0.98},
    },
]

# Cart drop zone outside room door (right hallway wall)
CORRIDOR_CART_ZONE = {
    "id": "corridor_cart_zone",
    "name": "Outside Room (Cart Zone)",
    "type": "rectangle",
    "coordinates": {"x1": 0.60, "y1": 0.50, "x2": 0.95, "y2": 1.00},
}


def draw_alert_banner(frame, text, color=None):
    if color is None:
        color = RED
    h, w = frame.shape[:2]
    banner_h = max(54, int(h * 0.055))
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), color, -1)
    cv2.addWeighted(overlay, 0.90, frame, 0.10, 0, frame)
    # Bright underline accent
    cv2.line(frame, (0, banner_h), (w, banner_h), WHITE, 2, cv2.LINE_AA)
    font_scale = 0.82 if w >= 1280 else 0.65
    cv2.putText(frame, f"[!]  {text}", (20, int(banner_h * 0.68)),
                cv2.FONT_HERSHEY_DUPLEX, font_scale, WHITE, 2, cv2.LINE_AA)


def draw_zone_box(frame, zone, color, label, fill=True):
    h, w = frame.shape[:2]
    coords = zone.get("coordinates", {})
    x1 = int(coords.get("x1", 0) * w)
    y1 = int(coords.get("y1", 0) * h)
    x2 = int(coords.get("x2", 1) * w)
    y2 = int(coords.get("y2", 1) * h)
    if fill:
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(frame, (x1, max(0, y1 - th - 6)),
                  (x1 + tw + 6, max(th + 6, y1)), color, -1)
    cv2.putText(frame, label, (x1 + 3, max(th + 2, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)


def blur_normalized_region(frame, coordinates, sigma=51):
    """Blur a fixed camera region used for non-person identifying signage."""
    h, w = frame.shape[:2]
    x1 = max(0, min(w, int(coordinates["x1"] * w)))
    y1 = max(0, min(h, int(coordinates["y1"] * h)))
    x2 = max(x1, min(w, int(coordinates["x2"] * w)))
    y2 = max(y1, min(h, int(coordinates["y2"] * h)))
    if x2 > x1 and y2 > y1:
        region = frame[y1:y2, x1:x2]
        frame[y1:y2, x1:x2] = cv2.GaussianBlur(region, (sigma, sigma), 0)


def point_in_rect(px, py, coords):
    x1 = min(coords.get("x1", 0), coords.get("x2", 1))
    x2 = max(coords.get("x1", 0), coords.get("x2", 1))
    y1 = min(coords.get("y1", 0), coords.get("y2", 1))
    y2 = max(coords.get("y1", 0), coords.get("y2", 1))
    return x1 <= px <= x2 and y1 <= py <= y2


def is_standing_person(box, frame_width: int, frame_height: int) -> bool:
    """Approximate standing posture from the tracked person bounding box.

    Seated guests occupy a shorter, wider silhouette in this reception camera.
    The height and aspect-ratio gates keep them in the total headcount without
    starting a queue wait timer.
    """
    x1, y1, x2, y2 = box
    box_height = max(0, y2 - y1) / max(frame_height, 1)
    box_width = max(1, x2 - x1)
    aspect_ratio = max(0, y2 - y1) / box_width
    return box_height >= 0.22 and aspect_ratio >= 1.15


def box_iou(box_a, box_b):
    """Return intersection-over-union for pixel-space bounding boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def box_overlap_ratio(box_a, box_b):
    """Return intersection divided by the area of the smaller box."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    intersection = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0, min(ay2, by2) - max(ay1, by1)
    )
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    smaller_area = min(area_a, area_b)
    return intersection / smaller_area if smaller_area else 0.0


def are_duplicate_person_boxes(box_a, box_b):
    """Detect near-identical, heavily overlapping boxes for one person."""
    if box_overlap_ratio(box_a, box_b) < 0.85:
        return False
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    center_a = ((ax1 + ax2) / 2.0, (ay1 + ay2) / 2.0)
    center_b = ((bx1 + bx2) / 2.0, (by1 + by2) / 2.0)
    min_height = min(ay2 - ay1, by2 - by1)
    return np.hypot(center_a[0] - center_b[0],
                    center_a[1] - center_b[1]) <= max(12, min_height * 0.4)


def is_in_sofa_area(cx: float, cy: float, fx: float, fy: float,
                    sofa_coords: dict = None, box=None,
                    frame_width: int = 1, frame_height: int = 1) -> bool:
    """Check if a detection falls inside the sofa lounge / waiting couch area."""
    if not sofa_coords:
        return False
    if (point_in_rect(cx, cy, sofa_coords) or
            point_in_rect(fx, fy, sofa_coords)):
        return True
    if box:
        x1, y1, x2, y2 = box
        bx1, by1 = x1 / max(frame_width, 1), y1 / max(frame_height, 1)
        bx2, by2 = x2 / max(frame_width, 1), y2 / max(frame_height, 1)
        sx1 = sofa_coords.get("x1", 0)
        sy1 = sofa_coords.get("y1", 0)
        sx2 = sofa_coords.get("x2", 1)
        sy2 = sofa_coords.get("y2", 1)
        return bx1 < sx2 and bx2 > sx1 and by1 < sy2 and by2 > sy1
    return False


def is_hotel_staff(crop: np.ndarray, center: tuple, foot: tuple,
                   staff_coords: dict = None, is_legacy: bool = False) -> bool:
    """Classify a person as hotel reception staff.

    Args:
        crop:         BGR crop of the bounding box.
        center:       Normalized (cx, cy) center of the bounding box.
        foot:         Normalized (fx, fy) bottom of the bounding box.
        staff_coords: Optional coordinate dict for staff zone.
        is_legacy:    Whether this is the legacy stock video.
    """
    cx, cy = center
    fx, fy = foot

    # 1. Staff zone spatial check (behind reception desk counter)
    if staff_coords:
        return point_in_rect(cx, cy, staff_coords) or point_in_rect(fx, fy, staff_coords)

    # 2. Position check for receptionist behind counter (legacy stock video only):
    if is_legacy:
        if 0.55 <= cx <= 0.88 and 0.22 <= cy <= 0.65 and fy <= 0.68:
            return True
        if crop is not None and crop.size > 0:
            h = crop.shape[0]
            torso = crop[h // 3:, :]
            if torso.size > 0:
                hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
                mask_navy = cv2.inRange(hsv, np.array([90, 30, 20]), np.array([135, 255, 220]))
                ratio = float(np.mean(mask_navy > 0))
                if ratio > 0.15 and cx >= 0.50 and fy <= 0.70:
                    return True

    return False


def save_alert_snapshot(frame, alerts_dir, filename, record):
    os.makedirs(alerts_dir, exist_ok=True)
    filepath = os.path.join(alerts_dir, filename)
    cv2.imwrite(filepath, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    record["snapshot_path"] = filepath
    summary_path = os.path.join(alerts_dir, "alerts_summary.json")
    summary = []
    if os.path.exists(summary_path):
        try:
            with open(summary_path, "r") as f:
                summary = json.load(f)
        except Exception:
            summary = []
    summary.append(record)
    try:
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
    except Exception as e:
        logger.warning(f"Could not update alerts_summary.json: {e}")
    logger.info(f"[ALERT SNAPSHOT SAVED] -> {filepath}")
    return filepath


class HospitalityInferencePipeline:
    def __init__(self, face_model_path="face_yolov8n.pt",
                 person_model_path="yolov9c.pt"):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        logger.info("Loading Face Blurrer ...")
        self.face_blurrer = FaceBlurrer(os.path.join(base_dir, face_model_path))
        person_path = os.path.join(base_dir, person_model_path)
        self.person_model = YOLO(person_path)

    def run_reception(self, video_path,
                      output_path="outputs/hospitality_uc1_reception.mp4",
                      alerts_dir="alerts", zones=None,
                      desk_wait_threshold=15.0, max_frames=None):
        """Hospitality UC1: Reception Counter."""
        logger.info(f"--- Running Hospitality UC1: Reception Counter on {video_path} ---")
        if zones is None:
            if "receptiion" in video_path.lower():
                zones = RECEPTIION_ZONES
            elif "old" in video_path.lower():
                zones = LEGACY_RECEPTION_ZONES
            else:
                zones = DEFAULT_RECEPTION_ZONES

        desk_zone    = next((z for z in zones if "desk" in z["id"] or "service" in z.get("name", "").lower()), zones[0])
        staff_zone   = next((z for z in zones if "staff" in z["id"] or "staff" in z.get("name", "").lower()), None)
        waiting_zone = next((z for z in zones if "wait" in z["id"] or "queue" in z.get("name", "").lower()), zones[-1])
        sofa_zone    = next((z for z in zones if "sofa" in z["id"] or "sofa" in z.get("name", "").lower()), None)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total_frames = min(total_frames, max_frames)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        os.makedirs(alerts_dir, exist_ok=True)
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"),
                              fps, (width, height))

        person_in_desk          = {}
        person_entered_wait     = {}
        person_wait_duration    = {}
        person_left_queue_frame = {}
        person_last_seen        = {}
        person_last_box         = {}
        person_last_waiting     = {}
        left_queue_unattended   = {}
        unattended_departures   = []
        guests_served           = set()
        served_track_ids        = set()
        served_identity_by_track = {}
        wait_alerted_tracks     = set()
        guests_left_no_service  = set()
        last_alert_saved        = {}
        alert_events            = []
        frame_idx               = 0
        active_banner           = ""
        banner_until            = 0.0

        def record_wait_alert(track_id, waited, served_at_desk=False):
            if track_id in wait_alerted_tracks:
                return
            wait_alerted_tracks.add(track_id)
            last_alert_saved[f"wait_{track_id}"] = frame_idx
            pending_snapshots.append((
                f"reception_customer_wait_over_15s_frame{frame_idx}_track{track_id}.jpg",
                {
                    "usecase": "uc1_reception_unattended",
                    "frame_idx": frame_idx,
                    "timestamp_sec": round(now, 2),
                    "alert_title": f"Customer Waiting More Than 15 Sec - Guest #{track_id}",
                    "metadata": {
                        "track_id": track_id,
                        "wait_seconds": round(waited, 1),
                        "threshold": desk_wait_threshold,
                        "served_at_desk": served_at_desk,
                        "severity": "High",
                    },
                }
            ))
            send_detection_to_django(
                run_id="hospitality_uc1_reception",
                detection_data={"class_name": "customer_waiting_over_15s", "confidence": 1.0},
                model_name="reception_monitor",
                camera_id="CAM_Reception",
                alert_title=f"Customer Waiting More Than 15 Sec - Guest #{track_id} ({waited:.0f}s)",
                extra_metadata={
                    "track_id": track_id,
                    "wait_seconds": round(waited, 1),
                    "served_at_desk": served_at_desk,
                    "severity": "High",
                },
            )
            alert_events.append({
                "time": now,
                "track_id": track_id,
                "event": (
                    "customer_waited_over_15s_before_service"
                    if served_at_desk else "customer_waiting_over_15s"
                ),
                "wait_sec": round(waited, 1),
            })

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            now = frame_idx / fps
            pending_snapshots = []

            frame = self.face_blurrer.blur_faces(frame)
            # Apply static wall branding blur only for legacy Azure Grand Mumbai video where logo is on right wall
            if "old" in video_path.lower() or "azure" in video_path.lower():
                blur_normalized_region(
                    frame,
                    {"x1": 0.75, "y1": 0.06, "x2": 0.98, "y2": 0.43},
                )
            results = self.person_model.track(
                frame, classes=[0], persist=True,
                tracker="bytetrack.yaml", verbose=False)

            people = []
            staff_coords = staff_zone["coordinates"] if staff_zone else None
            sofa_coords  = sofa_zone["coordinates"] if sofa_zone else None
            if results and len(results[0].boxes):
                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    tid    = int(box.id[0]) if box.id is not None else -1
                    foot   = ((x1 + x2) / 2.0 / width, y2 / height)
                    center = ((x1 + x2) / 2.0 / width, (y1 + y2) / 2.0 / height)
                    crop = frame[max(0, y1):min(height, y2),
                                 max(0, x1):min(width, x2)]
                    in_sofa = is_in_sofa_area(
                        center[0], center[1], foot[0], foot[1], sofa_coords,
                        box=(x1, y1, x2, y2), frame_width=width, frame_height=height) if sofa_coords else False
                    staff  = (not in_sofa) and is_hotel_staff(crop, center, foot, staff_coords)
                    people.append({"track_id": tid, "box": (x1, y1, x2, y2),
                                   "foot": foot, "center": center,
                                   "is_staff": staff, "in_sofa": in_sofa,
                                   "is_standing": is_standing_person(
                                       (x1, y1, x2, y2), width, height)})

            current_tids = {p["track_id"] for p in people if not p["in_sofa"]}
            at_desk    = []   # guests being served (non-staff in desk zone)
            staff_desk = []   # reception staff behind the counter
            in_waiting = []   # guests waiting in queue near desk
            sofa_count = 0

            for p in people:
                tid = p["track_id"]
                person_last_box[tid] = p["box"]
                if not p["in_sofa"]:
                    person_last_seen[tid] = now
                if p["is_staff"]:
                    staff_desk.append(p)
                    continue

                # User requirement: Skip the sofa area only in reception and queue near reception
                if p["in_sofa"]:
                    sofa_count += 1
                    # Explicitly skipped: DO NOT track in waiting, DO NOT trigger alerts
                    continue

                at_d = (point_in_rect(p["foot"][0],   p["foot"][1],   desk_zone["coordinates"]) or
                        point_in_rect(p["center"][0],  p["center"][1], desk_zone["coordinates"]))
                in_w = (point_in_rect(p["foot"][0],   p["foot"][1],   waiting_zone["coordinates"]) or
                        point_in_rect(p["center"][0],  p["center"][1], waiting_zone["coordinates"]))
                served_wait_start = person_entered_wait.get(tid)
                if tid in person_entered_wait and not in_w:
                    wait_coords = waiting_zone["coordinates"]
                    expanded_wait_coords = {
                        "x1": wait_coords["x1"] - 0.025,
                        "y1": wait_coords["y1"] - 0.025,
                        "x2": wait_coords["x2"] + 0.025,
                        "y2": wait_coords["y2"] + 0.025,
                    }
                    in_w = (
                        point_in_rect(p["foot"][0], p["foot"][1], expanded_wait_coords) or
                        point_in_rect(p["center"][0], p["center"][1], expanded_wait_coords)
                    )
                if in_w and tid not in person_entered_wait and tid not in served_track_ids:
                    prior_waiters = []
                    for waiting_tid in person_entered_wait:
                        if waiting_tid in current_tids or waiting_tid in served_track_ids:
                            continue
                        old_box = person_last_box.get(waiting_tid)
                        if old_box is None or now - person_last_seen.get(waiting_tid, -1.0) > 1.5:
                            continue
                        old_center = (
                            (old_box[0] + old_box[2]) / (2.0 * width),
                            (old_box[1] + old_box[3]) / (2.0 * height),
                        )
                        old_height = max(old_box[3] - old_box[1], 1)
                        new_height = max(p["box"][3] - p["box"][1], 1)
                        close_position = np.hypot(
                            p["center"][0] - old_center[0],
                            p["center"][1] - old_center[1],
                        ) <= 0.045
                        similar_size = 0.70 <= new_height / old_height <= 1.40
                        if box_iou(p["box"], old_box) >= 0.35 or close_position and similar_size:
                            prior_waiters.append((float(np.hypot(
                                p["center"][0] - old_center[0],
                                p["center"][1] - old_center[1],
                            )), waiting_tid))
                    if prior_waiters:
                        _, previous_tid = min(prior_waiters)
                        person_entered_wait[tid] = person_entered_wait.pop(previous_tid)
                        person_wait_duration.pop(tid, None)
                        person_wait_duration.pop(previous_tid, None)
                        person_left_queue_frame.pop(previous_tid, None)
                        person_last_waiting.pop(previous_tid, None)
                        left_queue_unattended.pop(previous_tid, None)
                        if previous_tid in wait_alerted_tracks:
                            wait_alerted_tracks.add(tid)
                if at_d:
                    # Attach a fresh tracker ID to a recent waiting guest who
                    # moved into the desk ROI. This prevents the old ID's wait
                    # timer from continuing after the guest is served.
                    canonical_id = served_identity_by_track.get(tid)
                    if canonical_id is None:
                        px, py = p["center"]
                        candidates = []
                        for waiting_tid in person_entered_wait:
                            if waiting_tid == tid or waiting_tid in current_tids:
                                continue
                            if waiting_tid in served_track_ids:
                                continue
                            last_seen = person_last_seen.get(waiting_tid, -1.0)
                            old_box = person_last_box.get(waiting_tid)
                            if old_box is None or now - last_seen > 2.0:
                                continue
                            ox1, oy1, ox2, oy2 = old_box
                            old_height = max(oy2 - oy1, 1)
                            new_height = max(p["box"][3] - p["box"][1], 1)
                            height_ratio = new_height / old_height
                            old_cx = (ox1 + ox2) / (2.0 * width)
                            old_cy = (oy1 + oy2) / (2.0 * height)
                            distance = np.hypot(px - old_cx, py - old_cy)
                            if distance <= 0.16 and 0.65 <= height_ratio <= 1.55:
                                candidates.append((distance, waiting_tid))
                        if candidates:
                            _, previous_tid = min(candidates)
                            served_wait_start = person_entered_wait.get(previous_tid)
                            canonical_id = served_identity_by_track.get(
                                previous_tid, previous_tid)
                            served_track_ids.add(previous_tid)
                            served_identity_by_track[previous_tid] = canonical_id
                            person_entered_wait.pop(previous_tid, None)
                            person_wait_duration.pop(previous_tid, None)
                            person_left_queue_frame.pop(previous_tid, None)
                            left_queue_unattended.pop(previous_tid, None)
                            guests_left_no_service.discard(previous_tid)

                    if canonical_id is None:
                        canonical_id = tid
                    if (served_wait_start is not None and
                            now - served_wait_start >= desk_wait_threshold):
                        had_wait_alert = canonical_id in wait_alerted_tracks
                        record_wait_alert(
                            canonical_id,
                            now - served_wait_start,
                            served_at_desk=True,
                        )
                        if not had_wait_alert:
                            active_banner = (
                                f"ALERT: CUSTOMER WAITED >15s BEFORE SERVICE - "
                                f"Guest #{canonical_id} ({now - served_wait_start:.0f}s)"
                            )
                            banner_until = now + 4.0
                    at_desk.append(p)
                    person_in_desk[canonical_id] = True
                    served_track_ids.add(tid)
                    served_identity_by_track[tid] = canonical_id
                    guests_served.add(canonical_id)
                    person_entered_wait.pop(tid, None)
                    person_wait_duration.pop(tid, None)
                    person_left_queue_frame.pop(tid, None)
                    left_queue_unattended.pop(tid, None)
                    guests_left_no_service.discard(tid)
                    person_last_seen[tid] = now
                    person_last_waiting.pop(tid, None)
                elif (in_w and (p["is_standing"] or tid in person_entered_wait)
                      and tid not in served_track_ids):
                    in_waiting.append(p)
                    person_entered_wait.setdefault(tid, now)
                    person_wait_duration[tid] = now - person_entered_wait[tid]
                    person_left_queue_frame.pop(tid, None)
                    person_last_seen[tid] = now
                    person_last_waiting[tid] = p.copy()
                elif tid in served_track_ids:
                    person_last_seen[tid] = now
                elif tid in person_entered_wait:
                    person_last_waiting.pop(tid, None)
                    person_last_seen[tid] = now

            for tid, last_waiting in person_last_waiting.items():
                if tid in current_tids or tid in served_track_ids:
                    continue
                missing_for = now - person_last_seen.get(tid, now)
                if 0 < missing_for <= 0.75 and tid in person_entered_wait:
                    overlaps_live_person = any(
                        person["track_id"] != tid
                        and not person["is_staff"]
                        and not person["in_sofa"]
                        and box_overlap_ratio(
                            last_waiting["box"], person["box"]
                        ) >= 0.65
                        for person in people
                    )
                    if overlaps_live_person:
                        continue
                    stale_person = last_waiting.copy()
                    stale_person["is_stale"] = True
                    in_waiting.append(stale_person)

            in_waiting_tids = {p["track_id"] for p in in_waiting}
            at_desk_tids    = {p["track_id"] for p in at_desk}

            # 1. Alert & Track: Customer waited > 15s in queue, then left queue ROI without reaching desk
            for tid, enter_t in list(person_entered_wait.items()):
                if tid in served_track_ids or tid in at_desk_tids:
                    person_left_queue_frame.pop(tid, None)
                    continue

                wait_sec = person_wait_duration.get(tid, now - enter_t)
                if wait_sec >= desk_wait_threshold:
                    if tid not in in_waiting_tids:
                        person_left_queue_frame.setdefault(tid, frame_idx)
                        frames_outside = frame_idx - person_left_queue_frame[tid]
                        # Ignore brief detector gaps; only a sustained absence
                        # or a continuously visible exit confirms departure.
                        missing_for = now - person_last_seen.get(tid, enter_t)
                        confirmed_left = (
                            tid in current_tids and frames_outside >= 8
                        ) or (
                            tid not in current_tids and missing_for >= 3.0
                        )
                        if confirmed_left:
                            if tid not in left_queue_unattended:
                                last_box = person_last_box.get(tid)
                                duplicate = next(
                                    (event for event in reversed(unattended_departures)
                                     if now - event["time"] <= 5.0
                                     and last_box is not None
                                     and box_iou(last_box, event["box"]) >= 0.60),
                                    None,
                                )
                                left_queue_unattended[tid] = wait_sec
                                if duplicate is not None:
                                    duplicate["time"] = now
                                    duplicate["box"] = last_box
                                    logger.info(
                                        f"Deduplicated unattended departure for track {tid} "
                                        "against a recent overlapping track"
                                    )
                                else:
                                    guests_left_no_service.add(tid)
                                    if last_box is not None:
                                        unattended_departures.append(
                                            {"time": now, "box": last_box}
                                        )
                                    active_banner = (
                                        f"ALERT: CUSTOMER LEFT QUEUE UNATTENDED - Guest #{tid} "
                                        f"(waited {wait_sec:.0f}s without service)"
                                    )
                                    banner_until = now + 4.0
                                    if frame_idx - last_alert_saved.get(f"left_{tid}", -999) >= 60:
                                        last_alert_saved[f"left_{tid}"] = frame_idx
                                        pending_snapshots.append((
                                            f"reception_guest_left_unattended_frame{frame_idx}_track{tid}.jpg",
                                            {
                                                "usecase": "uc1_reception_left_unattended",
                                                "frame_idx": frame_idx,
                                                "timestamp_sec": round(now, 2),
                                                "alert_title": f"Customer Left Queue Unattended - Guest #{tid}",
                                                "metadata": {"track_id": tid,
                                                             "wait_seconds": round(wait_sec, 1),
                                                             "threshold": desk_wait_threshold,
                                                             "severity": "High"},
                                            }
                                        ))
                                        send_detection_to_django(
                                            run_id="hospitality_uc1_reception",
                                            detection_data={"class_name": "customer_left_unattended",
                                                            "confidence": 1.0},
                                            model_name="reception_monitor",
                                            camera_id="CAM_Reception",
                                            alert_title=f"Customer Left Queue Unattended - Guest #{tid} ({wait_sec:.0f}s)",
                                            extra_metadata={"track_id": tid,
                                                            "wait_seconds": round(wait_sec, 1),
                                                            "severity": "High"})
                                        alert_events.append({"time": now, "track_id": tid,
                                                             "event": "left_without_service",
                                                             "wait_sec": round(wait_sec, 1)})
                    else:
                        person_left_queue_frame.pop(tid, None)

            # 2. Alert: Customer Waiting More Than 15 Sec in Queue
            queue_count = len(in_waiting)
            unattended_waiting = []
            for p in in_waiting:
                tid = p["track_id"]
                waited = now - person_entered_wait.get(tid, now)
                person_wait_duration[tid] = waited
                if waited >= desk_wait_threshold:
                    unattended_waiting.append((tid, waited))
                    if not p.get("is_stale"):
                        record_wait_alert(tid, waited)

            # Active alert banner
            if unattended_waiting:
                max_tid, max_wait = max(unattended_waiting, key=lambda x: x[1])
                active_banner = f"ALERT: CUSTOMER WAITING MORE THAN 15 SEC - Guest #{max_tid} ({max_wait:.0f}s without staff service)"
                banner_until  = max(banner_until, now + 1.5)
            elif any(p["track_id"] in left_queue_unattended for p in people if not p["is_staff"]):
                vis_left = [p["track_id"] for p in people if p["track_id"] in left_queue_unattended and not p["is_staff"] and p["track_id"] not in at_desk_tids]
                if vis_left:
                    u_tid = vis_left[0]
                    u_wait = left_queue_unattended[u_tid]
                    active_banner = f"ALERT: CUSTOMER LEFT QUEUE UNATTENDED - Guest #{u_tid} (waited {u_wait:.0f}s without service)"
                    banner_until = max(banner_until, now + 1.5)

            # ── Draw zones ────────────────────────────────────────────────
            if staff_zone:
                staff_label = f"Staff Area | Staff: {len(staff_desk)}"
                draw_zone_box(frame, staff_zone, GOLD, staff_label, fill=(len(staff_desk) > 0))
            desk_label = f"Reception Desk | Guests: {len(at_desk)}"
            draw_zone_box(frame, desk_zone, CYAN, desk_label, fill=(len(at_desk) > 0))
            wait_color = RED if unattended_waiting else (AMBER if queue_count else GREEN)
            wait_label = f"Queue Near Desk | Waiting: {queue_count}"
            draw_zone_box(frame, waiting_zone, wait_color, wait_label,
                          fill=(queue_count > 0))
            if sofa_zone:
                draw_zone_box(frame, sofa_zone, GRAY, "[SKIPPED] Sofa Area", fill=False)

            # Reception staff — gold label, bold border
            for p in staff_desk:
                x1, y1, x2, y2 = p["box"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), GOLD, 3, cv2.LINE_AA)
                cv2.putText(frame, f"Staff #{p['track_id']} [RECEPTION STAFF]",
                            (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, GOLD, 2, cv2.LINE_AA)

            # Guests at desk — cyan label
            for p in at_desk:
                x1, y1, x2, y2 = p["box"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), CYAN, 2, cv2.LINE_AA)
                cv2.putText(frame, f"Guest #{p['track_id']} [AT DESK]",
                            (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, CYAN, 2, cv2.LINE_AA)

            # Guests in waiting area — green → amber → red based on unattended wait
            for p in in_waiting:
                tid = p["track_id"]
                waited = now - person_entered_wait.get(tid, now)
                x1, y1, x2, y2 = p["box"]
                is_unattended = waited >= desk_wait_threshold
                col = RED if is_unattended else (AMBER if waited >= desk_wait_threshold * 0.6 else GREEN)
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
                if is_unattended:
                    lbl = f"Guest #{tid} [ALERT: WAITING > 15s ({waited:.0f}s)]"
                else:
                    lbl = f"Guest #{tid} [Wait: {waited:.0f}s]"
                if p.get("is_stale"):
                    lbl += " [tracking]"
                cv2.putText(frame, lbl,
                            (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)

            # Track customers who left queue unattended while still visible in frame
            in_waiting_set = {p["track_id"] for p in in_waiting}
            for p in people:
                tid = p["track_id"]
                if tid in left_queue_unattended and tid not in at_desk_tids and tid not in in_waiting_set and not p["is_staff"]:
                    x1, y1, x2, y2 = p["box"]
                    w_sec = left_queue_unattended[tid]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), RED, 3, cv2.LINE_AA)
                    lbl = f"Guest #{tid} [ALERT: UNATTENDED - Left Queue ({w_sec:.0f}s)]"
                    cv2.putText(frame, lbl,
                                (x1, max(20, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 2, cv2.LINE_AA)

            if now < banner_until:
                draw_alert_banner(frame, active_banner, RED)

            # Determine overall reception status
            if unattended_waiting:
                status_text = "CUSTOMER WAITING >15s!"
                status_col  = RED
            elif any(p["track_id"] in left_queue_unattended for p in people if not p["is_staff"]) or guests_left_no_service:
                status_text = "CUSTOMER LEFT UNATTENDED!"
                status_col  = RED
            else:
                status_text = "Normal"
                status_col  = GREEN

            reception_total = len(people)
            seated_customers = sum(
                1 for p in people
                if not p["is_staff"] and not p["is_standing"]
            )
            top = 68 if now < banner_until else 15
            hud = [
                ("UC1: RECEPTION COUNTER MONITORING", WHITE),
                (f"Total People: {reception_total}", WHITE),
                (f"Reception Staff: {len(staff_desk)}", GOLD),
                (f"Guests at Desk: {len(at_desk)}", CYAN),
                (f"Queue Near Desk: {queue_count}",
                 RED if unattended_waiting else (AMBER if queue_count else GREEN)),
            ]
            if sofa_zone is not None:
                hud.append((f"Seated Customers (not waiting): {seated_customers}", GRAY))
            hud.extend([
                (f"Guests Served: {len(guests_served)}", GREEN),
                (f"Left Unattended: {len(guests_left_no_service)}",
                 RED if guests_left_no_service else WHITE),
            ])
            if sofa_zone is not None:
                hud.append(("Sofa Area: SKIPPED (Excluded)", GRAY))
            hud.extend([
                (f"Unattended Limit: {desk_wait_threshold:.0f}s", WHITE),
                (f"Status: {status_text}", status_col),
            ])
            draw_panel(frame, hud, top_offset=top)

            # Save annotated snapshots containing banner and panel
            for snap_fn, snap_rec in pending_snapshots:
                save_alert_snapshot(frame, alerts_dir, snap_fn, snap_rec)

            out.write(frame)

            if frame_idx % 50 == 0 or frame_idx == total_frames:
                pct = (frame_idx / total_frames) * 100 if total_frames else 0
                logger.info(f"UC1 Reception: {frame_idx}/{total_frames} ({pct:.1f}%)")
            if max_frames and frame_idx >= max_frames:
                break

        cap.release()
        out.release()
        logger.info(f"Finished UC1 Reception. Output: {output_path}")
        return alert_events

    def _is_restaurant_staff(self, crop: np.ndarray, center: tuple,
                              foot: tuple, box: tuple, frame_h: int,
                              is_legacy: bool = False) -> bool:
        """Detect restaurant staff (white shirt with tie, standing/moving).

        Heuristics:
        1. Position-based: person in the restaurant staff/service zone (right wall)
        2. Appearance-based: white/light shirt in upper torso + relatively tall
           bounding box (standing, not seated)
        3. Movement: staff tends to move around; seated customers stay still
        """
        cx, cy = center
        fx, fy = foot
        x1, y1, x2, y2 = box
        bh_norm = (y2 - y1) / frame_h  # normalized bounding-box height

        # Staff zone check (right wall service area)
        staff_coords = RESTAURANT_STAFF_ZONE["coordinates"]
        in_staff_zone = point_in_rect(cx, cy, staff_coords) or point_in_rect(fx, fy, staff_coords)

        if is_legacy:
            return False  # No staff detection for legacy video

        # Check for white/light shirt: bright upper-torso with low saturation.
        # A white shirt alone is not enough: seated customers also wear white.
        is_white_shirt = False
        has_tie = False
        if crop is not None and crop.size > 0:
            ch = crop.shape[0]
            cw = crop.shape[1]
            # Include the collar and upper torso, where the tie is visible.
            torso = crop[int(ch * 0.12):int(ch * 0.58), :]
            if torso.size > 0:
                hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
                # White/light shirt: low saturation (< 60), high value (> 140)
                mask_white = cv2.inRange(hsv, np.array([0, 0, 140]),
                                         np.array([180, 60, 255]))
                white_ratio = float(np.mean(mask_white > 0))
                is_white_shirt = white_ratio > 0.30

                # Tie cue: a narrow dark vertical strip below the collar.
                # Use the centre 35% of the torso so table edges/backgrounds
                # do not turn a white-shirt customer into staff.
                tx1, tx2 = int(cw * 0.42), int(cw * 0.58)
                tie_region = torso[:, tx1:tx2]
                if tie_region.size > 0:
                    tie_hsv = cv2.cvtColor(tie_region, cv2.COLOR_BGR2HSV)
                    dark = cv2.inRange(tie_hsv, np.array([0, 0, 0]),
                                       np.array([180, 180, 105]))
                    dark_mask = dark > 0
                    dark_ratio = float(np.mean(dark_mask))
                    # A tie must form a vertical run through the centre, not
                    # just be any dark pixels from a chair/table/background.
                    row_support = np.mean(dark_mask, axis=1)
                    vertical_support = float(np.mean(row_support > 0.08))
                    side_left = mask_white[:, max(0, int(cw * 0.20)):int(cw * 0.40)]
                    side_right = mask_white[:, int(cw * 0.60):min(cw, int(cw * 0.80))]
                    shirt_on_sides = float(np.mean(np.concatenate((side_left, side_right), axis=1)))
                    has_tie = (0.015 <= dark_ratio <= 0.55
                               and vertical_support >= 0.12
                               and shirt_on_sides >= 0.20)

        # Tall bounding box = standing person (staff moves around, not seated)
        is_standing = bh_norm > 0.22

        # Decision logic: a service-area position or standing height alone is
        # never enough. This prevents a white-shirt customer without a tie from
        # being boxed as staff.
        if not (is_white_shirt and has_tie and is_standing):
            return False
        if in_staff_zone or (cx > 0.70 and fy > 0.45):
            return True

        return False

    def run_restaurant(self, video_path,
                       output_path="outputs/hospitality_uc2_restaurant.mp4",
                       alerts_dir="alerts", table_zones=None,
                       sit_still_seconds=10.0,
                       long_session_minutes=0.25, max_frames=None):
        """Hospitality UC2: Restaurant."""
        logger.info(f"--- Running Hospitality UC2: Restaurant on {video_path} ---")
        is_legacy = "old" in video_path.lower()
        if table_zones is None:
            if is_legacy:
                table_zones = LEGACY_RESTAURANT_ZONES
            else:
                table_zones = DEFAULT_RESTAURANT_ZONES
        # A customer must wait 15 seconds before an unattended-table alert.
        unattended_thresh_sec = (long_session_minutes * 60.0) if long_session_minutes else 30.0
        logger.info(
            f"Restaurant unattended-table alert threshold: {unattended_thresh_sec:.0f}s"
        )

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total_frames = min(total_frames, max_frames)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        os.makedirs(alerts_dir, exist_ok=True)
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"),
                              fps, (width, height))

        table_state = {
            tz["id"]: {"members": {}, "session_start": None,
                       "alerted_unattended": False, "service_resolved": False,
                       "occupied": False}
            for tz in table_zones
        }
        person_positions  = {}
        last_alert_saved  = {}
        alert_events      = []
        frame_idx         = 0
        active_banner     = ""
        banner_until      = 0.0
        # ByteTrack IDs can change after an occlusion. Keep an application-level
        # customer identity so one person is not counted twice when that happens.
        next_customer_id = 1
        track_to_customer = {}
        customer_registry = {}
        staff_track_ids   = set()  # IDs consistently identified as staff

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            now = frame_idx / fps
            pending_snapshots = []

            frame = self.face_blurrer.blur_faces(frame)
            results = self.person_model.track(
                frame, classes=[0], persist=True,
                tracker="bytetrack.yaml", verbose=False,
                conf=0.30)   # slightly lower threshold for seated persons

            people = []
            staff_in_frame = []
            if results and len(results[0].boxes):
                tracked_boxes = sorted(
                    results[0].boxes,
                    key=lambda box: float(box.conf[0]) if box.conf is not None else 0.0,
                    reverse=True,
                )
                unique_boxes = []
                for box in tracked_boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    person_box = (x1, y1, x2, y2)
                    duplicate_index = next(
                        (index for index, (_, prior_box) in enumerate(unique_boxes)
                         if are_duplicate_person_boxes(person_box, prior_box)),
                        None,
                    )
                    if duplicate_index is None:
                        unique_boxes.append((box, person_box))
                    else:
                        prior_box = unique_boxes[duplicate_index][1]
                        current_area = (x2 - x1) * (y2 - y1)
                        prior_area = ((prior_box[2] - prior_box[0]) *
                                      (prior_box[3] - prior_box[1]))
                        if current_area > prior_area:
                            unique_boxes[duplicate_index] = (box, person_box)

                for box, person_box in unique_boxes:
                    x1, y1, x2, y2 = person_box
                    tid    = int(box.id[0]) if box.id is not None else -1
                    foot   = ((x1 + x2) / 2.0 / width, y2 / height)
                    center = ((x1 + x2) / 2.0 / width, (y1 + y2) / 2.0 / height)
                    cx_px  = (x1 + x2) / 2.0
                    cy_px  = (y1 + y2) / 2.0
                    crop   = frame[max(0, y1):min(height, y2),
                                   max(0, x1):min(width, x2)]

                    # Staff detection
                    is_staff = self._is_restaurant_staff(
                        crop, center, foot, (x1, y1, x2, y2), height, is_legacy)

                    # Track staff IDs across frames (sticky: once staff, stay staff)
                    if is_staff:
                        staff_track_ids.add(tid)
                    elif tid in staff_track_ids:
                        is_staff = True  # previously identified as staff

                    if is_staff:
                        staff_in_frame.append({"track_id": tid, "box": (x1, y1, x2, y2),
                                               "foot": foot, "center": center})
                        continue  # staff excluded from customer tracking

                    hist = person_positions.setdefault(tid, [])
                    hist.append((now, cx_px, cy_px))
                    hist[:] = [(t, x, y) for t, x, y in hist if now - t <= 30.0]
                    people.append({"track_id": tid, "box": (x1, y1, x2, y2),
                                   "foot": foot, "center": center,
                                   "cx_px": cx_px, "cy_px": cy_px})

            def likely_table_id(person):
                """Return the closest table containing this person's position."""
                x1, y1, x2, y2 = person["box"]
                box_width = max(x2 - x1, 1)
                box_height = max(y2 - y1, 1)
                candidates = []
                for zone in table_zones:
                    coords = zone["coordinates"]
                    if is_legacy:
                        if zone["id"] != "table_2" and (
                            box_height / box_width > 1.9
                            or y2 / max(height, 1) < 0.78
                        ):
                            continue
                        inside = point_in_rect(
                            person["center"][0], person["center"][1], coords)
                        px, py = person["center"]
                    else:
                        inside = (
                            point_in_rect(person["foot"][0], person["foot"][1], coords)
                            or point_in_rect(person["center"][0],
                                             person["center"][1], coords)
                        )
                        px, py = person["foot"]
                    if inside:
                        tcx = (coords["x1"] + coords["x2"]) / 2.0
                        tcy = (coords["y1"] + coords["y2"]) / 2.0
                        dist = np.hypot(px - tcx, py - tcy)
                        candidates.append((dist, zone["id"]))
                return min(candidates)[1] if candidates else None

            # Resolve a stable customer number before table assignment. Matching
            # is constrained by time, table, and image distance; this prevents a
            # new tracker ID for the same seated person becoming a new customer.
            matched_customer_ids = set()
            for p in people:
                tid = p["track_id"]
                table_hint = likely_table_id(p)
                customer_id = track_to_customer.get(tid)
                if customer_id not in customer_registry:
                    customer_id = None
                if customer_id in matched_customer_ids:
                    customer_id = None
                if customer_id is None:
                    best = None
                    for cid, prior in customer_registry.items():
                        if cid in matched_customer_ids:
                            continue
                        if now - prior["last_seen"] > 8.0:
                            continue
                        if table_hint and prior["table_id"] and table_hint != prior["table_id"]:
                            continue
                        distance = np.hypot(p["cx_px"] - prior["cx_px"],
                                            p["cy_px"] - prior["cy_px"])
                        # The per-frame matched set prevents two visible diners
                        # from sharing an ID; the wider radius handles a seated
                        # person's box shifting after a tracker re-acquisition.
                        if distance <= max(width, height) * 0.10 and (best is None or distance < best[0]):
                            best = (distance, cid)
                    if best is not None:
                        customer_id = best[1]
                    else:
                        customer_id = next_customer_id
                        next_customer_id += 1
                track_to_customer[tid] = customer_id
                customer_registry[customer_id] = {
                    "cx_px": p["cx_px"], "cy_px": p["cy_px"],
                    "last_seen": now, "table_id": table_hint,
                }
                p["customer_id"] = customer_id
                p["table_hint"] = table_hint
                matched_customer_ids.add(customer_id)

            # Expire aliases, but retain the historical identity count.
            track_to_customer = {
                tid: cid for tid, cid in track_to_customer.items()
                if cid in customer_registry and now - customer_registry[cid]["last_seen"] <= 8.0
            }
            total_customers_in_room = len(people)
            total_unique_customers = len({p["customer_id"] for p in people})

            # Assign each detected customer to the single closest table zone
            # A person can only appear at ONE table (no double counting)
            table_customers = {tz["id"]: [] for tz in table_zones}
            assigned_customer_ids = set()  # prevent same customer from appearing in multiple tables
            for p in people:
                customer_id = p["customer_id"]
                if customer_id in assigned_customer_ids:
                    continue  # already assigned to a table
                if p["table_hint"] is not None:
                    table_customers[p["table_hint"]].append(p)
                    assigned_customer_ids.add(customer_id)

            unattended_tables = []
            for tz in table_zones:
                zid    = tz["id"]
                zname  = tz["name"]
                coords = tz["coordinates"]
                zst    = table_state[zid]
                in_zone = table_customers[zid]

                for p in in_zone:
                    customer_id = p["customer_id"]
                    if customer_id not in zst["members"]:
                        zst["members"][customer_id] = {"entered": now, "last_seen": now}
                    else:
                        zst["members"][customer_id]["last_seen"] = now

                member_hold_seconds = (
                    2.0 if is_legacy and zid == "table_2" else 8.0
                )
                gone = [tid for tid, m in zst["members"].items()
                        if now - m["last_seen"] > member_hold_seconds]
                for customer_id in gone:
                    del zst["members"][customer_id]

                # If one or more person is in the table zone (or held in members buffer), mark table as occupied
                occupied = len(zst["members"]) >= 1

                if occupied and zst["session_start"] is None:
                    zst["session_start"] = now
                elif not occupied and zst["session_start"] is not None:
                    dur_min = (now - zst["session_start"]) / 60.0
                    logger.info(f"[{zid}] Table cleared. Session: {dur_min:.1f}min")
                    zst["session_start"] = None
                    zst["alerted_unattended"] = False
                    zst["service_resolved"] = False

                # A verified staff member at the table resolves the pending
                # service alert. Keep the table occupied because the customer
                # is still dining; only the unattended condition is released.
                table_x1 = max(0.0, coords["x1"] - 0.08)
                table_y1 = max(0.0, coords["y1"] - 0.08)
                table_x2 = min(1.0, coords["x2"] + 0.08)
                table_y2 = min(1.0, coords["y2"] + 0.08)
                staff_attending = any(
                    point_in_rect(p["foot"][0], p["foot"][1],
                                  {"x1": table_x1, "y1": table_y1,
                                   "x2": table_x2, "y2": table_y2})
                    for p in staff_in_frame
                )
                if occupied and staff_attending:
                    if zst.get("alerted_unattended", False):
                        logger.info(f"[{zid}] Staff attended table; releasing unattended alert")
                    zst["alerted_unattended"] = False
                    zst["service_resolved"] = True

                session_sec = ((now - zst["session_start"])
                               if zst["session_start"] else 0.0)
                dur_str = f"{session_sec:.0f}s" if session_sec < 60 else f"{session_sec/60.0:.1f}m"

                # Alert: Customers waiting at table without staff attending
                is_unattended = (occupied and not staff_attending
                                  and not zst.get("service_resolved", False)
                                  and session_sec >= unattended_thresh_sec)
                if is_unattended:
                    unattended_tables.append((zname, dur_str, zid))
                    if not zst.get("alerted_unattended", False) or (frame_idx - last_alert_saved.get(zid, -999) >= 120):
                        zst["alerted_unattended"] = True
                        last_alert_saved[zid] = frame_idx
                        pending_snapshots.append((
                            f"restaurant_{zid}_unattended_table_frame{frame_idx}.jpg",
                            {
                                "usecase": "uc2_restaurant_unattended_table",
                                "frame_idx": frame_idx,
                                "timestamp_sec": round(now, 2),
                                "alert_title": f"{zname}: Table Unattended - Waiting for Staff",
                                "metadata": {"table": zid,
                                             "table_name": zname,
                                             "wait_seconds": round(session_sec, 1),
                                             "threshold_seconds": unattended_thresh_sec,
                                             "severity": "High"},
                            }
                        ))
                        send_detection_to_django(
                            run_id="hospitality_uc2_restaurant",
                            detection_data={"class_name": "table_unattended", "confidence": 1.0},
                            model_name="restaurant_monitor",
                            # Keep the analytics camera key aligned with the
                            # hospitality dashboard and the restaurant video.
                            camera_id="CAM-06",
                            alert_title=f"Table Unattended - {zname} ({dur_str})",
                            extra_metadata={"table": zid,
                                            "wait_seconds": round(session_sec, 1),
                                            "severity": "High"})
                        alert_events.append({"time": now, "table": zid,
                                             "event": "table_unattended",
                                             "wait_sec": round(session_sec, 1)})

                zst["occupied"] = occupied

                # Show table bounding box only when customer(s) are seated at the table
                if occupied:
                    col   = RED if is_unattended else TEAL
                    cust_cnt = len(in_zone) if in_zone else len(zst["members"])
                    label = (f"{zname}: {'ALERT: TABLE UNATTENDED' if is_unattended else 'OCCUPIED'} "
                             f"({cust_cnt} {'customer' if cust_cnt == 1 else 'customers'}) [Wait: {dur_str}]")
                    draw_zone_box(frame, tz, col, label, fill=False)

            # Draw restaurant staff — gold label, bold border
            for p in staff_in_frame:
                x1, y1, x2, y2 = p["box"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), GOLD, 3, cv2.LINE_AA)
                cv2.putText(frame, f"Staff #{p['track_id']} [RESTAURANT STAFF]",
                            (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, GOLD, 2, cv2.LINE_AA)

            # Draw customers — white label
            for p in people:
                x1, y1, x2, y2 = p["box"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), WHITE, 2, cv2.LINE_AA)
                cv2.putText(frame, f"Customer #{p['customer_id']}",
                            (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, WHITE, 1, cv2.LINE_AA)

            # Active alert banner for unattended tables
            if unattended_tables:
                active_banner = f"ALERT: TABLE UNATTENDED - {unattended_tables[0][0]} waiting for staff service ({unattended_tables[0][1]})"
                banner_until  = max(banner_until, now + 1.5)

            if now < banner_until:
                draw_alert_banner(frame, active_banner, RED)


            # Determine overall restaurant status
            if unattended_tables:
                rest_status = "TABLE UNATTENDED!"
                rest_col    = RED
            else:
                rest_status = "Normal"
                rest_col    = GREEN

            occupied_tables = sum(1 for z in table_state.values() if z["occupied"])
            vacant_tables   = len(table_zones) - occupied_tables
            top = 68 if now < banner_until else 15
            limit_str = f"{unattended_thresh_sec:.0f}s" if unattended_thresh_sec < 60 else f"{unattended_thresh_sec/60:.1f}m"
            hud = [
                ("UC2: RESTAURANT MONITORING", WHITE),
                (f"Customers in Room: {total_customers_in_room}", WHITE),
                (f"Restaurant Staff: {len(staff_in_frame)}", GOLD),
                (f"Unique Customers in Room: {total_unique_customers}", CYAN),
                (f"Tables Occupied: {occupied_tables} / {len(table_zones)}",
                 RED if unattended_tables else TEAL),
                (f"Tables Vacant:   {vacant_tables}", GREEN),
                (f"Unattended Limit: {limit_str}", WHITE),
                (f"Status: {rest_status}", rest_col),
            ]
            draw_panel(frame, hud, top_offset=top)

            # Save annotated snapshots containing banner and panel
            for snap_fn, snap_rec in pending_snapshots:
                save_alert_snapshot(frame, alerts_dir, snap_fn, snap_rec)

            out.write(frame)

            if frame_idx % 50 == 0 or frame_idx == total_frames:
                pct = (frame_idx / total_frames) * 100 if total_frames else 0
                logger.info(f"UC2 Restaurant: {frame_idx}/{total_frames} ({pct:.1f}%)")
            if max_frames and frame_idx >= max_frames:
                break

        cap.release()
        out.release()
        logger.info(f"Finished UC2 Restaurant. Output: {output_path}")
        return alert_events

    def run_corridor(self, video_path,
                     output_path="outputs/hospitality_uc3_corridor.mp4",
                     alerts_dir="alerts", zones=None,
                     crowding_threshold=None, cart_alert_seconds=15.0,
                     max_frames=None):
        """Hospitality UC3: Corridor / Hallway Occupancy & Cart Monitoring."""
        logger.info(f"--- Running Hospitality UC3: Corridor on {video_path} ---")
        zones = zones or DEFAULT_CORRIDOR_ZONES
        main_zone = zones[0]

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total_frames = min(total_frames, max_frames)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        os.makedirs(alerts_dir, exist_ok=True)
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"),
                              fps, (width, height))

        last_alert_saved = {}
        alert_events     = []
        frame_idx        = 0
        active_banner    = ""
        banner_until     = 0.0
        peak_count       = 0

        # Occupancy tracking
        seen_track_ids   = set()
        active_track_ids = set()
        person_last_seen = {}
        total_entered    = 0
        total_exited     = 0

        # Room service cart tracking outside room
        cart_start_time  = None
        last_cart_seen   = -10.0
        cart_duration    = 0.0
        cart_coords      = CORRIDOR_CART_ZONE["coordinates"]
        # Classes: 0=person, 28=suitcase, 39=bottle, 41=cup, 45=bowl, 60=dining table
        corridor_classes = [0, 28, 39, 41, 45, 60]

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            now = frame_idx / fps

            frame = self.face_blurrer.blur_faces(frame)
            results = self.person_model.track(
                frame, classes=corridor_classes, persist=True,
                tracker="bytetrack.yaml", verbose=False)

            current_people_boxes = []
            cart_item_boxes      = []
            current_ids          = set()

            if results and len(results[0].boxes):
                for box in results[0].boxes:
                    cid = int(box.cls[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    cx = (x1 + x2) / 2.0 / width
                    cy = (y1 + y2) / 2.0 / height

                    if cid == 0:
                        tid = int(box.id[0]) if box.id is not None else 0
                        current_people_boxes.append((x1, y1, x2, y2, tid))
                        if tid > 0:
                            current_ids.add(tid)
                            person_last_seen[tid] = now
                            if tid not in seen_track_ids:
                                seen_track_ids.add(tid)
                                total_entered += 1
                    elif cid in {28, 39, 41, 45, 60}:
                        # Detect items inside the cart drop zone outside room
                        if (cart_coords["x1"] <= cx <= cart_coords["x2"] and
                            cart_coords["y1"] <= cy <= cart_coords["y2"]):
                            cart_item_boxes.append((x1, y1, x2, y2))

            # Continuous occupancy updates: check for exits
            for tid in list(active_track_ids):
                if tid not in current_ids:
                    # If person not detected for more than 1.0 second
                    if now - person_last_seen.get(tid, now) >= 1.0:
                        active_track_ids.remove(tid)
                        total_exited += 1
            active_track_ids.update(current_ids)
            live_occupancy = len(current_ids)
            if live_occupancy > peak_count:
                peak_count = live_occupancy

            # Continuous Cart Detection outside room
            cart_detected = len(cart_item_boxes) > 0
            if cart_detected:
                if cart_start_time is None:
                    cart_start_time = now
                last_cart_seen = now
                cart_duration = now - cart_start_time
            else:
                if now - last_cart_seen > 1.2:
                    cart_start_time = None
                    cart_duration = 0.0
                else:
                    cart_duration = now - cart_start_time if cart_start_time else 0.0

            cart_alert = cart_duration >= cart_alert_seconds
            crowded    = bool(crowding_threshold and live_occupancy >= crowding_threshold)

            # Trigger cart alert if left outside room > 15 continuous seconds
            if cart_alert:
                active_banner = (f"ALERT: ROOM SERVICE CART LEFT OUTSIDE ROOM - "
                                 f"Parked >15s ({cart_duration:.0f}s continuous)")
                banner_until = max(banner_until, now + 1.5)
                if frame_idx - last_alert_saved.get("cart_outside", -999) >= 90:
                    last_alert_saved["cart_outside"] = frame_idx
                    save_alert_snapshot(
                        frame=frame, alerts_dir=alerts_dir,
                        filename=f"corridor_cart_outside_frame{frame_idx}.jpg",
                        record={
                            "usecase": "uc3_corridor_cart_outside",
                            "frame_idx": frame_idx,
                            "timestamp_sec": round(now, 2),
                            "alert_title": "Room Service Cart Left Outside Room",
                            "metadata": {"parked_seconds": round(cart_duration, 1),
                                         "threshold": cart_alert_seconds,
                                         "severity": "High"},
                        })
                    send_detection_to_django(
                        run_id="hospitality_uc3_corridor",
                        detection_data={"class_name": "cart_outside_room",
                                        "confidence": 1.0},
                        model_name="corridor_monitor",
                        camera_id="CAM_Corridor",
                        alert_title=f"Room Service Cart Left Outside Room - Parked {cart_duration:.0f}s",
                        extra_metadata={"parked_seconds": round(cart_duration, 1),
                                        "threshold": cart_alert_seconds,
                                        "severity": "High"})
                    alert_events.append({"time": now, "event": "cart_outside_room",
                                         "parked_sec": round(cart_duration, 1)})
            elif crowded:
                active_banner = (f"ALERT: CORRIDOR CROWDED - "
                                 f"{live_occupancy} people (limit {crowding_threshold})")
                banner_until  = max(banner_until, now + 1.5)

            # ── Drawing ──────────────────────────────────────────────────
            # 1. Main corridor zone
            corridor_color = (0, 180, 180)
            corridor_label = f"Corridor | Live Occupancy: {live_occupancy}"
            draw_zone_box(frame, main_zone, corridor_color, corridor_label, fill=False)

            # 2. People boxes
            for x1, y1, x2, y2, tid in current_people_boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2, cv2.LINE_AA)
                cv2.putText(frame, f"Person #{tid} [Corridor]",
                            (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 2, cv2.LINE_AA)

            # 3. Room service cart box & indicator
            if cart_duration > 0.5:
                if cart_item_boxes:
                    min_x = min(b[0] for b in cart_item_boxes)
                    min_y = min(b[1] for b in cart_item_boxes)
                    max_x = max(b[2] for b in cart_item_boxes)
                    max_y = max(b[3] for b in cart_item_boxes)
                    cb_x1 = max(0, min(min_x - 30, int(0.66 * width)))
                    cb_y1 = max(0, min_y - 25)
                    cb_x2 = min(width - 1, max(max_x + 30, int(0.88 * width)))
                    cb_y2 = min(height - 1, int(0.96 * height))
                else:
                    cb_x1 = int(0.66 * width)
                    cb_y1 = int(0.55 * height)
                    cb_x2 = int(0.88 * width)
                    cb_y2 = int(0.96 * height)

                cart_col = RED if cart_alert else AMBER
                cart_thick = 3 if cart_alert else 2
                cv2.rectangle(frame, (cb_x1, cb_y1), (cb_x2, cb_y2), cart_col, cart_thick, cv2.LINE_AA)
                if cart_alert:
                    cart_lbl = f"Room Service Cart [ALERT: OUTSIDE ROOM > 15s ({cart_duration:.0f}s)]"
                else:
                    cart_lbl = f"Room Service Cart [Parked: {cart_duration:.0f}s / {cart_alert_seconds:.0f}s]"
                cv2.putText(frame, cart_lbl,
                            (cb_x1, max(25, cb_y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, cart_col, 2, cv2.LINE_AA)

            # 4. Alert Banner
            if now < banner_until:
                draw_alert_banner(frame, active_banner, RED)

            # 5. Status & HUD
            if cart_alert:
                cart_status_str = f"ALERT (>15s: {cart_duration:.0f}s)"
                cart_status_col = RED
                overall_status_str = "CART LEFT OUTSIDE ROOM!"
                overall_status_col = RED
            elif cart_duration > 0.5:
                cart_status_str = f"Parked ({cart_duration:.0f}s / {cart_alert_seconds:.0f}s)"
                cart_status_col = AMBER
                overall_status_str = "Normal"
                overall_status_col = GREEN
            else:
                cart_status_str = "Clear / None"
                cart_status_col = GREEN
                overall_status_str = "CORRIDOR CROWDED!" if crowded else "Normal"
                overall_status_col = RED if crowded else GREEN

            top = 68 if now < banner_until else 15
            hud = [
                ("UC3: CORRIDOR OCCUPANCY & CART MONITORING", WHITE),
                (f"Live Occupancy: {live_occupancy}", GREEN if live_occupancy < 5 else RED),
                (f"Total Entered: {total_entered}", WHITE),
                (f"Total Exited: {total_exited}", WHITE),
                (f"Peak Occupancy: {peak_count}", AMBER),
                (f"Room Service Cart: {cart_status_str}", cart_status_col),
                (f"Status: {overall_status_str}", overall_status_col),
            ]
            draw_panel(frame, hud, top_offset=top)
            out.write(frame)

            if frame_idx % 50 == 0 or frame_idx == total_frames:
                pct = (frame_idx / total_frames) * 100 if total_frames else 0
                logger.info(f"UC3 Corridor: {frame_idx}/{total_frames} ({pct:.1f}%)")
            if max_frames and frame_idx >= max_frames:
                break

        cap.release()
        out.release()
        logger.info(f"Finished UC3 Corridor. Output: {output_path}")
        return alert_events


def find_hospitality_video(data_dir, keywords):
    """Find a video file in data_dir, data/hospitality, or data matching keywords."""
    candidate_dirs = [
        data_dir,
        os.path.join(data_dir, "hospitality"),
        "data/hospitality",
        "data",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "hospitality"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"),
    ]
    seen = set()
    for d in candidate_dirs:
        abs_d = os.path.abspath(d)
        if abs_d in seen or not os.path.isdir(abs_d):
            continue
        seen.add(abs_d)
        try:
            entries = sorted(os.listdir(abs_d))
        except Exception:
            continue
        for kw in keywords:
            for f in entries:
                f_norm = f.strip().lower()
                if kw.lower() in f_norm and f_norm.endswith(".mp4"):
                    return os.path.join(abs_d, f)
    return None


def draw_reception_rois(video_path, output_path):
    """Interactively draw and save reception ROIs as normalized rectangles."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video for ROI drawing: {video_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sample_pos = min(150, max(0, total_frames // 4))
    cap.set(cv2.CAP_PROP_POS_FRAMES, sample_pos)
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Cannot read frame for ROI drawing: {video_path}")

    # Reception ROIs without sofa area (sofa is excluded)
    roi_specs = [
        ("Staff Area", "reception_staff", GOLD),
        ("Reception Desk", "service_desk", CYAN),
        ("Queue / Waiting Area", "queue_waiting", GREEN),
    ]
    height, width = frame.shape[:2]
    zones = []
    display_frame = frame.copy()

    logger.info("Starting interactive ROI drawing...")
    logger.info("Drag a box for each zone, then press ENTER or SPACE to confirm. Press 'c' to skip.")

    for label, zone_id, color in roi_specs:
        prompt_img = display_frame.copy()
        banner_text = f"Draw [{label}] - Drag box, press ENTER/SPACE to confirm, 'c' to skip"
        cv2.rectangle(prompt_img, (0, 0), (width, 50), (20, 20, 20), -1)
        cv2.putText(prompt_img, banner_text,
                    (20, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)

        win_title = f"Draw ROI: {label}"
        cv2.namedWindow(win_title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_title, min(1280, width), min(720, height))
        
        rect = cv2.selectROI(win_title, prompt_img, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow(win_title)
        
        x, y, roi_w, roi_h = rect
        if roi_w > 10 and roi_h > 10:
            norm_coords = {
                "x1": round(x / width, 4),
                "y1": round(y / height, 4),
                "x2": round((x + roi_w) / width, 4),
                "y2": round((y + roi_h) / height, 4),
            }
            zones.append({
                "id": zone_id,
                "name": label,
                "type": "rectangle",
                "coordinates": norm_coords,
            })
            cv2.rectangle(display_frame, (x, y), (x + roi_w, y + roi_h), color, 2)
            cv2.putText(display_frame, label, (x, max(25, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
            logger.info(f"Defined {label}: {norm_coords}")
        else:
            logger.info(f"Skipped ROI for {label}")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(zones, f, indent=2)
    logger.info(f"Reception ROIs saved to {output_path}")
    return zones


def load_reception_rois(path):
    with open(path, "r") as f:
        zones = json.load(f)
    if not isinstance(zones, list) or not all(
        isinstance(z, dict) and "id" in z and "coordinates" in z for z in zones
    ):
        raise ValueError(f"Invalid reception ROI file: {path}")
    return zones


def load_restaurant_rois(path, default_zones):
    zones = load_reception_rois(path)
    expected_ids = {zone["id"] for zone in default_zones}
    if len(zones) != len(expected_ids) or {zone["id"] for zone in zones} != expected_ids:
        raise ValueError(f"Restaurant ROI file must define these tables: {sorted(expected_ids)}")
    for zone in zones:
        coords = zone["coordinates"]
        try:
            x1, y1, x2, y2 = (float(coords[key]) for key in ("x1", "y1", "x2", "y2"))
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Invalid coordinates for {zone['id']} in {path}") from None
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError(f"Invalid normalized rectangle for {zone['id']} in {path}")
    return zones


def draw_restaurant_rois(video_path, output_path, base_zones):
    """Interactively draw table ROIs and save normalized coordinates."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video for ROI drawing: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sample_pos = min(150, max(0, total_frames // 4))
    cap.set(cv2.CAP_PROP_POS_FRAMES, sample_pos)
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Cannot read frame for ROI drawing: {video_path}")

    height, width = frame.shape[:2]
    zones = [
        {**zone, "coordinates": dict(zone["coordinates"])}
        for zone in base_zones
    ]
    colors = [GREEN, RED, AMBER, CYAN, GOLD, TEAL, PURPLE, WHITE, GRAY]

    logger.info("Starting interactive restaurant table ROI drawing...")
    logger.info("Draw each table's seating area and exclude walkways. Press 'c' to keep its current ROI.")

    for index, zone in enumerate(zones):
        color = colors[index % len(colors)]
        prompt_img = frame.copy()
        for shown_index, shown_zone in enumerate(zones):
            coords = shown_zone["coordinates"]
            x1, y1 = int(coords["x1"] * width), int(coords["y1"] * height)
            x2, y2 = int(coords["x2"] * width), int(coords["y2"] * height)
            shown_color = colors[shown_index % len(colors)]
            cv2.rectangle(prompt_img, (x1, y1), (x2, y2), shown_color, 2)
            cv2.putText(
                prompt_img, shown_zone["name"], (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, shown_color, 2, cv2.LINE_AA,
            )

        banner_text = f"Draw {zone['name']} seating ROI; exclude walkway (c = keep current)"
        cv2.rectangle(prompt_img, (0, 0), (width, 48), (20, 20, 20), -1)
        cv2.putText(
            prompt_img, banner_text, (16, 32),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA,
        )

        win_title = f"Draw Restaurant ROI: {zone['name']}"
        cv2.namedWindow(win_title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_title, min(1280, width), min(720, height))
        rect = cv2.selectROI(win_title, prompt_img, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow(win_title)

        x, y, roi_width, roi_height = rect
        if roi_width > 10 and roi_height > 10:
            zone["coordinates"] = {
                "x1": round(x / width, 4),
                "y1": round(y / height, 4),
                "x2": round((x + roi_width) / width, 4),
                "y2": round((y + roi_height) / height, 4),
            }
            logger.info(f"Defined {zone['name']}: {zone['coordinates']}")
        else:
            logger.info(f"Kept current ROI for {zone['name']}: {zone['coordinates']}")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(zones, f, indent=2)
    logger.info(f"Restaurant table ROIs saved to {output_path}")
    return zones


def main():
    parser = argparse.ArgumentParser(
        description="Hospitality AI Monitoring - Face-Blurred Video Inference (3 Use Cases)")
    parser.add_argument("--usecase", choices=["1", "2", "3", "all"], default="all",
                        help="1=Reception, 2=Restaurant, 3=Corridor, all=run all")
    parser.add_argument("--input",                 default=None,
                        help="Direct path to input video file (overrides automatic discovery)")
    parser.add_argument("--output",                default=None,
                        help="Direct path to output video file")
    parser.add_argument("--face_model",            default="face_yolov8n.pt")
    parser.add_argument("--person_model",          default="yolov9c.pt")
    parser.add_argument("--max_frames",            type=int,   default=None)
    parser.add_argument("--data_dir",              default="data/hospitality")
    parser.add_argument("--output_dir",            default="outputs")
    parser.add_argument("--alerts_dir",            default="alerts")
    parser.add_argument("--desk_wait_seconds",     type=float, default=15.0,
                        help="Standing queue customer alert delay in seconds (default: 15.0)")
    parser.add_argument("--reception_roi_file",    default=None,
                        help="JSON file containing normalized reception ROIs")
    parser.add_argument("--draw_rois", action="store_true",
                        help="Interactively draw reception ROIs and save them")
    parser.add_argument("--restaurant_roi_file", default=None,
                        help="JSON file containing normalized restaurant table ROIs")
    parser.add_argument("--draw_restaurant_rois", action="store_true",
                        help="Interactively draw restaurant table ROIs and save them")
    parser.add_argument("--sit_still_seconds",     type=float, default=10.0)
    parser.add_argument("--long_session_minutes",  type=float, default=0.25,
                        help="Restaurant unattended alert delay in minutes (default: 0.25 = 15s)")
    parser.add_argument("--corridor_crowd",        type=int,   default=None)
    parser.add_argument("--cart_alert_seconds",    type=float, default=15.0,
                        help="Continuous cart outside room alert threshold in seconds (default: 15.0)")
    args = parser.parse_args()

    pipeline = HospitalityInferencePipeline(
        face_model_path=args.face_model,
        person_model_path=args.person_model,
    )

    data_dir   = os.path.abspath(args.data_dir)
    out_dir    = os.path.abspath(args.output_dir)
    alerts_dir = os.path.abspath(args.alerts_dir)
    os.makedirs(out_dir,    exist_ok=True)
    os.makedirs(alerts_dir, exist_ok=True)

    v1 = args.input if (args.input and args.usecase in ("1", "all")) else find_hospitality_video(data_dir, ["receptiion", "reception"])
    v2 = args.input if (args.input and args.usecase == "2") else find_hospitality_video(data_dir, ["restarunt", "restaurant"])
    v3 = args.input if (args.input and args.usecase == "3") else find_hospitality_video(data_dir, ["cooridor", "corridor"])

    if args.usecase in ("1", "all"):
        if v1 and os.path.exists(v1):
            reception_zones = None
            if args.draw_rois:
                roi_path = args.reception_roi_file or os.path.join(
                    os.path.dirname(os.path.abspath(v1)), "reception_rois.json")
                reception_zones = draw_reception_rois(v1, roi_path)
            elif args.reception_roi_file:
                reception_zones = load_reception_rois(args.reception_roi_file)
            else:
                default_roi_file = os.path.join(os.path.dirname(os.path.abspath(v1)), "reception_rois.json")
                if os.path.exists(default_roi_file):
                    logger.info(f"Using custom reception ROIs from {default_roi_file}")
                    reception_zones = load_reception_rois(default_roi_file)
            
            if args.output and args.usecase == "1":
                out_path_v1 = args.output
            else:
                out_name_v1 = "hospitality_uc1_receptiion.mp4" if "receptiion" in os.path.basename(v1).lower() else "hospitality_uc1_reception.mp4"
                out_path_v1 = os.path.join(out_dir, out_name_v1)
            pipeline.run_reception(v1,
                out_path_v1,
                alerts_dir=alerts_dir,
                zones=reception_zones,
                desk_wait_threshold=args.desk_wait_seconds,
                max_frames=args.max_frames)
        else:
            logger.error(f"Reception video not found in {data_dir}")

    if args.usecase in ("2", "all"):
        if v2 and os.path.exists(v2):
            default_table_zones = (
                LEGACY_RESTAURANT_ZONES if "old" in v2.lower()
                else DEFAULT_RESTAURANT_ZONES
            )
            roi_path = args.restaurant_roi_file or os.path.join(
                os.path.dirname(os.path.abspath(v2)), "restaurant_rois.json")
            restaurant_zones = None
            if args.draw_restaurant_rois:
                base_zones = (
                    load_restaurant_rois(roi_path, default_table_zones)
                    if os.path.exists(roi_path) else default_table_zones
                )
                restaurant_zones = draw_restaurant_rois(
                    v2, roi_path, base_zones)
            elif args.restaurant_roi_file:
                restaurant_zones = load_restaurant_rois(
                    roi_path, default_table_zones)
            elif os.path.exists(roi_path):
                restaurant_zones = load_restaurant_rois(
                    roi_path, default_table_zones)

            pipeline.run_restaurant(v2,
                os.path.join(out_dir, "hospitality_uc2_restaurant.mp4"),
                alerts_dir=alerts_dir,
                table_zones=restaurant_zones,
                sit_still_seconds=args.sit_still_seconds,
                long_session_minutes=args.long_session_minutes,
                max_frames=args.max_frames)
        else:
            logger.error(f"Restaurant video not found in {data_dir}")

    if args.usecase in ("3", "all"):
        if v3 and os.path.exists(v3):
            if args.output and args.usecase == "3":
                out_path_v3 = args.output
            else:
                out_name_v3 = "hospitality_uc3_cooridor.mp4" if "cooridor" in os.path.basename(v3).lower() else "hospitality_uc3_corridor.mp4"
                out_path_v3 = os.path.join(out_dir, out_name_v3)
            pipeline.run_corridor(v3,
                out_path_v3,
                alerts_dir=alerts_dir,
                crowding_threshold=args.corridor_crowd,
                cart_alert_seconds=args.cart_alert_seconds,
                max_frames=args.max_frames)
        else:
            logger.error(f"Corridor video not found in {data_dir}")

    logger.info("Hospitality inference pipeline execution complete!")
    logger.info(f"Output videos -> {out_dir}")
    logger.info(f"Alert snapshots -> {alerts_dir}")


if __name__ == "__main__":
    main()
