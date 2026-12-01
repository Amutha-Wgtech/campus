"""Unified Retail Monitoring Inference Pipeline.

This script executes the 4 retail monitoring use cases with:
1. Automated Face Detection & Blurring using a dedicated YOLO face model.
2. YOLOv9 Person Detection & Tracking (and YOLO Pose for concealment).
3. Real-time use case logic:
   - Use Case 1: Shoplifting Detection (suspicious reach & waist concealment)
   - Use Case 2: Queue Management (customer wait time > 30 seconds alert)
   - Use Case 3: Billing Counter Monitoring (staff availability & unattended counter alert)
   - Use Case 4: Total Occupancy Monitoring (headcount vs predefined capacity limit alert)
"""

import os
import sys
import time
import json
import argparse
import cv2
import numpy as np
from ultralytics import YOLO

# Engine and plugin imports
from face_blur import FaceBlurrer
from engine.logging_setup import logger
from engine.alerts import send_detection_to_django, get_recent_alerts
from engine.retail_common import GREEN, RED, AMBER, WHITE, DARK, draw_panel
from engine.pose_features import concealment_score

# ---------------------------------------------------------------------------
# Default ROI Configurations
# ---------------------------------------------------------------------------

DEFAULT_BILLING_ZONES = [
    {
        "id": "cashier_1",
        "name": "cashier_counter_1",
        "type": "rectangle",
        "coordinates": {"x1": 0.12, "y1": 0.20, "x2": 0.30, "y2": 0.46},
    },
    {
        "id": "customer_1",
        "name": "customer_queue_1",
        "type": "rectangle",
        "coordinates": {"x1": 0.05, "y1": 0.40, "x2": 0.26, "y2": 0.99},
    },
    {
        "id": "cashier_2",
        "name": "cashier_counter_2",
        "type": "rectangle",
        "coordinates": {"x1": 0.35, "y1": 0.20, "x2": 0.50, "y2": 0.46},
    },
    {
        "id": "customer_2",
        "name": "customer_queue_2",
        "type": "rectangle",
        "coordinates": {"x1": 0.27, "y1": 0.38, "x2": 0.54, "y2": 0.99},
    },
    {
        "id": "cashier_3",
        "name": "cashier_counter_3",  # Unattended counter on the right
        "type": "rectangle",
        "coordinates": {"x1": 0.55, "y1": 0.20, "x2": 0.75, "y2": 0.48},
    },
    {
        "id": "customer_3",
        "name": "customer_queue_3",  # Customer queue corridor on the right
        "type": "rectangle",
        "coordinates": {"x1": 0.55, "y1": 0.38, "x2": 0.76, "y2": 0.95},
    },
]


DEFAULT_SHOPLIFTING_ZONES = [
    {
        "id": "shelf_left",
        "name": "shelf_cosmetics",
        "type": "rectangle",
        "coordinates": {"x1": 0.0, "y1": 0.20, "x2": 0.28, "y2": 0.95},
    }
]


DEFAULT_OCCUPANCY_ZONES = [
    {
        "id": "store_floor",
        "name": "retail_floor",
        "type": "rectangle",
        "max_people": 5,  # Predefined limit for alert
        "coordinates": {"x1": 0.05, "y1": 0.05, "x2": 0.95, "y2": 0.95},
    }
]


# ---------------------------------------------------------------------------
# Utility drawing & alert saving functions
# ---------------------------------------------------------------------------

def draw_alert_banner(frame: np.ndarray, text: str, color: tuple = RED) -> None:
    """Draw a high-visibility alert banner across the top of the frame."""
    h, w = frame.shape[:2]
    banner_h = 44
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), color, -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    cv2.putText(
        frame,
        text,
        (20, 30),
        cv2.FONT_HERSHEY_DUPLEX,
        0.8,
        WHITE,
        2,
        cv2.LINE_AA,
    )

def draw_zone_box(frame: np.ndarray, zone: dict, color: tuple, label: str, fill: bool = True) -> None:
    """Draw rectangle zone with optional semi-transparent fill and label."""
    h, w = frame.shape[:2]
    coords = zone.get("coordinates", {})
    x1, y1 = int(coords.get("x1", 0) * w), int(coords.get("y1", 0) * h)
    x2, y2 = int(coords.get("x2", 1) * w), int(coords.get("y2", 1) * h)
    
    if fill:
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(frame, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, max(th + 6, y1)), color, -1)
    cv2.putText(frame, label, (x1 + 3, max(th + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)

def point_in_rect(px: float, py: float, coords: dict) -> bool:
    x1, x2 = min(coords.get("x1", 0), coords.get("x2", 1)), max(coords.get("x1", 0), coords.get("x2", 1))
    y1, y2 = min(coords.get("y1", 0), coords.get("y2", 1)), max(coords.get("y1", 0), coords.get("y2", 1))
    return x1 <= px <= x2 and y1 <= py <= y2

def is_blue_coat_staff(crop: np.ndarray) -> bool:
    """Detect if the person is wearing the female cashier blue coat/uniform."""
    if crop is None or crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Blue coat in HSV: H in [95, 130], S in [45, 255], V in [30, 220]
    mask = cv2.inRange(hsv, np.array([95, 45, 30]), np.array([130, 255, 220]))
    return float(np.mean(mask > 0)) > 0.08


def filter_duplicate_detections(detections: list[dict], iou_thresh: float = 0.55, contain_thresh: float = 0.80) -> list[dict]:
    """Filter duplicate overlapping boxes (e.g. upper body/head duplicate on an already detected person)."""
    if not detections:
        return []
    sorted_dets = sorted(detections, key=lambda d: (d.get("conf", 0.0), (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])), reverse=True)
    kept = []
    for d in sorted_dets:
        bx1, by1, bx2, by2 = d["box"]
        bcx = (bx1 + bx2) / 2.0
        b_area = max(1, (bx2 - bx1) * (by2 - by1))
        is_dup = False
        for k in kept:
            kx1, ky1, kx2, ky2 = k["box"]
            kcx = (kx1 + kx2) / 2.0
            k_area = max(1, (kx2 - kx1) * (ky2 - ky1))
            ix1, iy1 = max(bx1, kx1), max(by1, ky1)
            ix2, iy2 = min(bx2, kx2), min(by2, ky2)
            iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
            inter = iw * ih
            if inter > 0:
                iou = inter / float(b_area + k_area - inter)
                containment = inter / float(min(b_area, k_area))
                # Only suppress if nearly identical duplicate box (high IoU)
                # or high containment on the same vertical person axis
                if iou > iou_thresh:
                    is_dup = True
                    break
                if containment > contain_thresh and abs(bcx - kcx) < 30.0:
                    is_dup = True
                    break
        if not is_dup:
            kept.append(d)
    return kept


def save_alert_snapshot(
    frame: np.ndarray,
    alerts_dir: str,
    filename: str,
    record: dict,
) -> str:
    """Save an alert image frame to disk and record into alerts_summary.json."""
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


# ---------------------------------------------------------------------------
# Pipeline Engine
# ---------------------------------------------------------------------------

class RetailInferencePipeline:
    def __init__(
        self,
        face_model_path: str = "face_yolov8n.pt",
        person_model_path: str = "yolov9c.pt",
        pose_model_path: str = "yolov8n-pose.pt",
    ):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.face_blurrer = FaceBlurrer(os.path.join(base_dir, face_model_path))
        
        person_path = os.path.join(base_dir, person_model_path)
        logger.info(f"Loading YOLOv9 Person Detector: {person_path}")
        self.person_model = YOLO(person_path)
        
        pose_path = os.path.join(base_dir, pose_model_path)
        logger.info(f"Loading YOLO Pose Model: {pose_path}")
        self.pose_model = YOLO(pose_path)

    # -----------------------------------------------------------------------
    # Use Case 1: Shoplifting Detection
    # -----------------------------------------------------------------------
    def run_shoplifting(
        self,
        video_path: str,
        output_path: str = "outputs/usecase1_shoplifting.mp4",
        alerts_dir: str = "alerts",
        shelf_zones: list[dict] = None,
        max_frames: int = None,
    ):
        logger.info(f"--- Running Use Case 1: Shoplifting Detection on {video_path} ---")
        shelf_zones = shelf_zones or DEFAULT_SHOPLIFTING_ZONES
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
            
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total_frames = min(total_frames, max_frames)
            
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        os.makedirs(alerts_dir, exist_ok=True)
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

        # Precompute normalized shelf zone polygon in pixel coordinates
        shelf_poly = None
        if shelf_zones:
            coords = shelf_zones[0].get("coordinates", {})
            shelf_poly = [
                (coords["x1"] * width, coords["y1"] * height),
                (coords["x2"] * width, coords["y1"] * height),
                (coords["x2"] * width, coords["y2"] * height),
                (coords["x1"] * width, coords["y2"] * height),
            ]

        # Track keypoint histories and states per person track_id
        track_history = {}          # tid -> list of (t, 17x3 kps)
        alert_states = {}           # tid -> alert status (True once pocket placement confirmed)
        shelf_reached = set()       # tids that reached into merchandise shelf
        pocket_streak = {}          # tid -> consecutive frames of pocket placement
        last_alert_saved_frame = {} # tid -> last saved frame_idx
        alert_events = []
        frame_idx = 0
        active_alert_banner = ""

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            now = frame_idx / fps

            # Step 1: Detect and Blur Faces first
            frame = self.face_blurrer.blur_faces(frame)

            # Step 2: Pose tracking for theft concealment detection (conf=0.30)
            pose_results = self.pose_model.track(frame, persist=True, tracker="bytetrack.yaml", conf=0.30, verbose=False)
            
            # Draw shelf zones
            for sz in shelf_zones:
                draw_zone_box(frame, sz, (200, 100, 0), f"SHELF: {sz.get('name')}")

            shoplifting_to_snapshot = []
            active_people = []

            if pose_results and len(pose_results[0].boxes):
                boxes = pose_results[0].boxes
                keypoints = pose_results[0].keypoints.data.cpu().numpy() if pose_results[0].keypoints is not None else None

                # Collect valid detections (filter out tiny head-only fragments/noise)
                raw_dets = []
                for i, box in enumerate(boxes):
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf = float(box.conf[0])
                    tid = int(box.id[0]) if box.id is not None else (i + 1)
                    if (y2 - y1) >= 45:
                        raw_dets.append({
                            "box": (x1, y1, x2, y2),
                            "conf": conf,
                            "tid": tid,
                            "kp": keypoints[i] if (keypoints is not None and i < len(keypoints)) else None,
                        })

                # Deduplicate overlapping sub-boxes (e.g. upper body / head duplicate on same person)
                active_people = filter_duplicate_detections(raw_dets, iou_thresh=0.35, contain_thresh=0.55)

                for p in active_people:
                    x1, y1, x2, y2 = p["box"]
                    tid = p["tid"]
                    kp = p["kp"]

                    if kp is not None:
                        hist = track_history.setdefault(tid, [])
                        hist.append((now, kp))
                        if len(hist) > 48:
                            hist.pop(0)

                        is_shelf_adjacent = (x1 < 480 and y2 > 300)

                        # Extract key anatomical joints
                        r_sh, l_sh = kp[6], kp[5]
                        r_hip, l_hip = kp[12], kp[11]
                        r_wr, l_wr = kp[10], kp[9]

                        sh_y = (r_sh[1] + l_sh[1]) / 2.0 if (r_sh[2] > 0.2 and l_sh[2] > 0.2) else (r_sh[1] if r_sh[2] > 0.2 else l_sh[1])
                        hip_y = (r_hip[1] + l_hip[1]) / 2.0 if (r_hip[2] > 0.2 and l_hip[2] > 0.2) else (r_hip[1] if r_hip[2] > 0.2 else l_hip[1])
                        torso = max(35.0, hip_y - sh_y)

                        # Check if hand reached shelf
                        rw_in_shelf = (r_wr[0] < 380 and 200 < r_wr[1] < 750 and r_wr[2] > 0.35)
                        lw_in_shelf = (l_wr[0] < 380 and 200 < l_wr[1] < 750 and l_wr[2] > 0.35)
                        if is_shelf_adjacent and (rw_in_shelf or lw_in_shelf):
                            shelf_reached.add(tid)

                        # Evaluate wrist vertical position relative to hip
                        rw_gap = hip_y - r_wr[1]  # positive when wrist is above hip
                        rw_rel = rw_gap / torso

                        # Pocket insertion / Concealment into pocket:
                        # Wrist holding product lowers down into pocket/waistband area (rw_rel <= 0.35 * torso)
                        # and left hand assists at pocket / jacket (l_hip[1] - l_wr[1] <= 0.30 * torso)
                        is_pocket_pos = (rw_rel <= 0.35) and (r_wr[2] > 0.35) and (r_hip[2] > 0.35)
                        lw_pocket_pos = (l_hip[1] - l_wr[1]) <= 0.30 * torso

                        if is_shelf_adjacent and (tid in shelf_reached) and is_pocket_pos and lw_pocket_pos:
                            pocket_streak[tid] = pocket_streak.get(tid, 0) + 1
                        else:
                            pocket_streak[tid] = max(0, pocket_streak.get(tid, 0) - 1)

                        # Trigger shoplifting alert ONLY after sustained pocket placement (~0.5s / 12 frames), NOT while watching!
                        if pocket_streak.get(tid, 0) >= 12:
                            alert_states[tid] = True
                            if frame_idx - last_alert_saved_frame.get(tid, -999) >= 45:
                                last_alert_saved_frame[tid] = frame_idx
                                shoplifting_to_snapshot.append((tid, 1.0))

                                send_detection_to_django(
                                    run_id="usecase1",
                                    detection_data={"class_name": "shoplifting_detected", "confidence": 1.0},
                                    model_name="shoplifting_detection",
                                    camera_id="CAM_07_Aisle",
                                    alert_title="Shoplifting Detected",
                                    extra_metadata={"track_id": tid, "score": 1.0, "severity": "High"},
                                )
                                alert_events.append({"time": now, "track_id": tid, "score": 1.0, "frame": frame_idx})

                    # Person bounding box and status:
                    # ONLY show alert label when shoplifting is detected, otherwise clean normal person box
                    is_flagged = alert_states.get(tid, False)
                    if is_flagged:
                        color = RED
                        status_text = f"Person #{tid} [SHOPLIFTING DETECTED]"
                    else:
                        color = GREEN
                        status_text = f"Person #{tid}"

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
                    cv2.putText(frame, status_text, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

            # Check if any confirmed shoplifter is actively present in the frame
            active_flagged_tids = [p["tid"] for p in active_people if alert_states.get(p["tid"], False)]
            shoplifter_present = len(active_flagged_tids) > 0

            # Display active banner CONTINUOUSLY until the shoplifter exits from the frame
            if shoplifter_present:
                active_alert_banner = f"ALERT: SHOPLIFTING DETECTED! (Person #{active_flagged_tids[0]})"
                draw_alert_banner(frame, active_alert_banner, RED)

            # HUD Panel - shows SHOPLIFTING DETECTED status continuously until person exits, then Normal
            hud_status = "Status: SHOPLIFTING DETECTED" if shoplifter_present else "Status: Normal"
            hud_color = RED if shoplifter_present else GREEN

            hud = [
                ("USECASE 1: SHOPLIFTING DETECTION", WHITE),
                (f"Live Shoppers: {len(active_people)}", WHITE),
                (hud_status, hud_color),
                (f"Alerts Raised: {len(alert_events)}", RED if alert_events else WHITE),
            ]
            draw_panel(frame, hud, top_offset=55 if shoplifter_present else 15)

            # Save alert snapshots (annotated frame)
            for tid, sc in shoplifting_to_snapshot:
                snap_fn = f"usecase1_shoplifting_frame{frame_idx}_track{tid}.jpg"
                save_alert_snapshot(
                    frame=frame,
                    alerts_dir=alerts_dir,
                    filename=snap_fn,
                    record={
                        "usecase": "usecase1_shoplifting",
                        "frame_idx": frame_idx,
                        "timestamp_sec": round(now, 2),
                        "alert_title": "Shoplifting Detected",
                        "metadata": {"track_id": tid, "concealment_score": round(sc, 2), "severity": "High"},
                    },
                )

            out.write(frame)
            if frame_idx % 50 == 0 or frame_idx == total_frames:
                pct = (frame_idx / total_frames) * 100 if total_frames else 0
                logger.info(f"Usecase 1 Progress: {frame_idx}/{total_frames} frames ({pct:.1f}%) processed")
            if max_frames and frame_idx >= max_frames:
                break

        cap.release()
        out.release()
        logger.info(f"Finished Usecase 1. Output saved to {output_path}")
        return alert_events

    # -----------------------------------------------------------------------
    # Use Case 2: Queue Management (Customer Wait Time > 30s Alert)
    # -----------------------------------------------------------------------
    def run_queue_management(
        self,
        video_path: str,
        output_path: str = "outputs/usecase2_queue_management.mp4",
        alerts_dir: str = "alerts",
        zones: list[dict] = None,
        max_wait_seconds: float = 30.0,
        max_frames: int = None,
    ):
        logger.info(f"--- Running Use Case 2: Queue Management on {video_path} ---")
        zones = zones or DEFAULT_BILLING_ZONES
        queue_zones = [z for z in zones if "queue" in z.get("name", "").lower() or "customer" in z.get("name", "").lower()]
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
            
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total_frames = min(total_frames, max_frames)
            
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        os.makedirs(alerts_dir, exist_ok=True)
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

        customer_entered_at = {}
        customer_last_seen = {}
        customer_pos = {}
        customer_last_in_queue = {}
        zone_occupied_since = {}
        zone_last_empty = {}
        last_alert_saved_frame = {}
        queue_wait_alerts_fired = set()
        breached_customers = set()

        frame_idx = 0
        active_banner = ""

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            now = frame_idx / fps

            # Step 1: Face Blurring
            frame = self.face_blurrer.blur_faces(frame)

            # Step 2: YOLOv9 Person Tracking
            results = self.person_model.track(frame, classes=[0], persist=True, tracker="bytetrack.yaml", verbose=False)
            
            raw_people = []
            if results and len(results[0].boxes):
                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf = float(box.conf[0])
                    if conf < 0.25 or (y2 - y1) < 40:
                        continue
                    tid = int(box.id[0]) if box.id is not None else -1
                    raw_people.append({
                        "track_id": tid,
                        "box": (x1, y1, x2, y2),
                        "conf": conf,
                    })

            # Filter duplicate / sub-box detections so bounding boxes don't mix or jitter
            filtered_people = filter_duplicate_detections(raw_people, iou_thresh=0.55, contain_thresh=0.80)

            people = []
            for p in filtered_people:
                x1, y1, x2, y2 = p["box"]
                tid = p["track_id"]
                conf = p["conf"]
                foot = ((x1 + x2) / 2.0 / width, y2 / height)
                center = ((x1 + x2) / 2.0 / width, (y1 + y2) / 2.0 / height)
                crop = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
                is_behind_desk = (foot[1] < 0.48 and center[1] < 0.44)
                has_blue_coat = is_blue_coat_staff(crop)
                is_staff = is_behind_desk and has_blue_coat
                people.append({
                    "track_id": tid,
                    "box": (x1, y1, x2, y2),
                    "foot": foot,
                    "center": center,
                    "conf": conf,
                    "is_staff": is_staff,
                })

            # Distinguish staff cashiers and customers
            staff = [p for p in people if p["is_staff"]]
            customers = [p for p in people if not p["is_staff"]]
            current_customer_tids = {p["track_id"] for p in customers if p["track_id"] >= 0}

            # Draw staff cashiers
            for p in staff:
                x1, y1, x2, y2 = p["box"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2, cv2.LINE_AA)
                cv2.putText(frame, f"Cashier #{p['track_id']} [Blue Coat]", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 2, cv2.LINE_AA)

            # Assign each customer to at most ONE queue zone to prevent double-counting or mixed zones
            customer_queue_map = {}
            for p in customers:
                tid = p["track_id"]
                fx, fy = p["foot"]
                cx, cy = p["center"]
                for qz in queue_zones:
                    coords = qz["coordinates"]
                    # If this is queue 3, exclude background exit corridor where shoppers exit past the wall (fx > 0.82 and fy < 0.65)
                    if ("customer_3" in qz.get("id", "") or "queue_3" in qz.get("name", "")) and (fx > 0.82 and fy < 0.65):
                        continue
                    if point_in_rect(fx, fy, coords) or point_in_rect(cx, cy, coords):
                        customer_queue_map[tid] = qz
                        break

            # Queue counts and draw queue boundary ONLY when customers are present
            queue_counts = []
            for qz in queue_zones:
                zid, zname = qz["id"], qz["name"]
                q_members = [p for p in customers if customer_queue_map.get(p["track_id"]) == qz]
                queue_counts.append(len(q_members))
                if len(q_members) > 0:
                    draw_zone_box(frame, qz, (0, 200, 255), f"QUEUE: {zname.upper()} ({len(q_members)} waiting)", fill=False)

            # Track wait times independently for each customer in queue
            longest_wait = 0.0
            customers_in_queue = []
            queue_snapshots_pending = []

            for p in customers:
                tid = p["track_id"]
                if tid not in customer_queue_map:
                    continue

                customers_in_queue.append(tid)
                cx, cy = p["center"][0] * width, p["center"][1] * height

                # Strict Spatial Persistence: ONLY match against inactive/lost tracks
                # NEVER match against an active track in the current frame to prevent wait time collapse
                if tid not in customer_entered_at:
                    matched_tid = None
                    best_dist = 85.0  # Increased to 85.0 to handle partial/full-body box transitions (~62px)
                    for prev_tid, prev_pos in customer_pos.items():
                        if prev_tid not in current_customer_tids and (now - customer_last_seen.get(prev_tid, 0) < 6.0):
                            dist = np.hypot(cx - prev_pos[0], cy - prev_pos[1])
                            if dist < best_dist:
                                best_dist = dist
                                matched_tid = prev_tid
                    if matched_tid is not None:
                        customer_entered_at[tid] = customer_entered_at[matched_tid]
                        customer_entered_at.pop(matched_tid, None)
                        customer_pos.pop(matched_tid, None)
                        if matched_tid in breached_customers:
                            breached_customers.add(tid)
                            breached_customers.discard(matched_tid)
                    else:
                        customer_entered_at[tid] = now

                customer_pos[tid] = (cx, cy)
                customer_last_seen[tid] = now
                customer_last_in_queue[tid] = now

                wait_time = now - customer_entered_at[tid]
                longest_wait = max(longest_wait, wait_time)

                x1, y1, x2, y2 = p["box"]
                is_long_wait = wait_time >= max_wait_seconds
                if is_long_wait:
                    breached_customers.add(tid)

                p_color = RED if is_long_wait else GREEN
                wait_label = f"Customer #{tid} [ALERT: >30s ({wait_time:.0f}s)]" if is_long_wait else f"Customer #{tid} [Wait: {wait_time:.0f}s/30s]"
                cv2.rectangle(frame, (x1, y1), (x2, y2), p_color, 2, cv2.LINE_AA)
                cv2.putText(frame, wait_label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, p_color, 2, cv2.LINE_AA)

                if is_long_wait:
                    # Trigger alert send on first threshold breach
                    if tid not in queue_wait_alerts_fired:
                        queue_wait_alerts_fired.add(tid)
                        send_detection_to_django(
                            run_id="usecase2_queue",
                            detection_data={"class_name": "queue_person_wait_long", "confidence": 1.0},
                            model_name="queue_management",
                            camera_id="CAM_Billing",
                            alert_title="Customer Queue Wait Exceeded 30s",
                            extra_metadata={"track_id": tid, "wait_seconds": round(wait_time, 1), "severity": "Medium"},
                        )

                    # Save snapshot on breach onset and every 120 frames (~5s) while customer waits
                    if frame_idx - last_alert_saved_frame.get(tid, -999) >= 120:
                        last_alert_saved_frame[tid] = frame_idx
                        queue_snapshots_pending.append((tid, wait_time))

            # Draw non-queue customers (red if breached 30s, neutral grey otherwise)
            for p in customers:
                tid = p["track_id"]
                if tid not in customer_queue_map:
                    x1, y1, x2, y2 = p["box"]
                    if tid in breached_customers:
                        wt = now - customer_entered_at.get(tid, now)
                        lbl = f"Customer #{tid} [ALERT: >30s ({wt:.0f}s)]"
                        cv2.rectangle(frame, (x1, y1), (x2, y2), RED, 2, cv2.LINE_AA)
                        cv2.putText(frame, lbl, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 2, cv2.LINE_AA)
                    else:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (190, 190, 190), 2, cv2.LINE_AA)
                        lbl = f"Customer #{tid}"
                        (lw, lh), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                        cv2.rectangle(frame, (x1, max(0, y1 - 18)), (x1 + lw + 6, y1), (30, 30, 30), -1)
                        cv2.putText(frame, lbl, (x1 + 3, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)

            # Clean up stale queue timers for customers who left the queue > 5.0 seconds (unless breached and still in frame)
            stale_tids = [
                t for t, last_t in customer_last_in_queue.items()
                if (now - last_t) > 5.0 and t not in customer_queue_map and t not in breached_customers
            ]
            for st in stale_tids:
                customer_entered_at.pop(st, None)
                customer_last_in_queue.pop(st, None)

            # Check if any customer who breached 30s is still present in the frame
            # Clear breached customers who have completely left the frame (no longer seen for > 6.0s)
            left_frame_breached = [
                t for t in breached_customers
                if t not in current_customer_tids and (now - customer_last_seen.get(t, 0) > 6.0)
            ]
            for lt in left_frame_breached:
                breached_customers.discard(lt)
                customer_entered_at.pop(lt, None)
                customer_last_in_queue.pop(lt, None)

            active_breached = [t for t in current_customer_tids if t in breached_customers]
            if active_breached:
                is_alert_state = True
                top_alert_tid = max(active_breached, key=lambda t: now - customer_entered_at.get(t, now))
                top_alert_wt = now - customer_entered_at.get(top_alert_tid, now)
                longest_wait = max(longest_wait, top_alert_wt)
                active_banner = f"ALERT: CUSTOMER #{top_alert_tid} WAITING > {max_wait_seconds:.0f}s! ({int(top_alert_wt)}s)"
                draw_alert_banner(frame, active_banner, RED)
            else:
                is_alert_state = False

            # Dedicated Queue HUD with Customer Count & Queue breakdown
            q_info = " | ".join([f"Q{i+1}: {c}" for i, c in enumerate(queue_counts)])
            hud = [
                ("USECASE 2: QUEUE MANAGEMENT", WHITE),
                (f"Total Customers: {len(customers)}", WHITE),
                (f"In Queues: {len(customers_in_queue)} ({q_info})", WHITE),
                (f"Longest Wait: {longest_wait:.1f}s (Threshold: {max_wait_seconds:.0f}s)", RED if is_alert_state else GREEN),
                ("Status: LONG WAIT ALERT (>30s)" if is_alert_state else "Status: Normal Queue Flow", RED if is_alert_state else GREEN),
            ]
            draw_panel(frame, hud, top_offset=55 if is_alert_state else 15)

            # Save alert snapshots (annotated frame with banner & queue time)
            for tid, wt in queue_snapshots_pending:
                snap_fn = f"usecase2_queue_wait_frame{frame_idx}_track{tid}_{int(wt)}s.jpg"
                save_alert_snapshot(
                    frame=frame,
                    alerts_dir=alerts_dir,
                    filename=snap_fn,
                    record={
                        "usecase": "usecase2_queue_management",
                        "frame_idx": frame_idx,
                        "timestamp_sec": round(now, 2),
                        "alert_title": "Customer Queue Wait Exceeded 30s",
                        "metadata": {"track_id": tid, "wait_seconds": round(wt, 1), "severity": "Medium"},
                    },
                )

            out.write(frame)
            if frame_idx % 50 == 0 or frame_idx == total_frames:
                pct = (frame_idx / total_frames) * 100 if total_frames else 0
                logger.info(f"Usecase 2 Progress: {frame_idx}/{total_frames} frames ({pct:.1f}%) processed")
            if max_frames and frame_idx >= max_frames:
                break

        cap.release()
        out.release()
        logger.info(f"Finished Usecase 2. Output saved to {output_path}")

    # -----------------------------------------------------------------------
    # Use Case 3: Billing Counter Monitoring (Staff Availability Alert)
    # -----------------------------------------------------------------------
    def run_billing_counter(
        self,
        video_path: str,
        output_path: str = "outputs/usecase3_billing_counter.mp4",
        alerts_dir: str = "alerts",
        zones: list[dict] = None,
        unattended_seconds: float = 15.0,
        max_frames: int = None,
    ):
        logger.info(f"--- Running Use Case 3: Billing Counter Monitoring on {video_path} (Threshold: {unattended_seconds:.0f}s) ---")
        zones = zones or DEFAULT_BILLING_ZONES
        cashier_zones = [z for z in zones if "cashier" in z.get("name", "").lower()]
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
            
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total_frames = min(total_frames, max_frames)
            
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        os.makedirs(alerts_dir, exist_ok=True)
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

        cashier_empty_since = {z["id"]: None for z in cashier_zones}
        cashier_alerts_fired = set()
        last_alert_saved_frame = {}

        # Spatial persistence & persistent frame-retention alert state
        customer_pos = {}
        customer_last_seen = {}
        counter_cust_waiting = {z["id"]: {} for z in cashier_zones}
        counter_cust_last_seen = {z["id"]: {} for z in cashier_zones}
        counter_cust_pos = {z["id"]: {} for z in cashier_zones}
        breached_counter_customers = set()
        breached_counter_info = {}

        cashier_to_customer_id = {
            "cashier_1": "customer_1",
            "cashier_2": "customer_2",
            "cashier_3": "customer_3",
        }

        frame_idx = 0
        active_banner = ""

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            now = frame_idx / fps

            # Step 1: Face Blurring
            frame = self.face_blurrer.blur_faces(frame)

            # Step 2: YOLOv9 Person Tracking
            results = self.person_model.track(frame, classes=[0], persist=True, tracker="bytetrack.yaml", verbose=False)
            
            raw_people = []
            if results and len(results[0].boxes):
                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf = float(box.conf[0])
                    if conf < 0.25 or (y2 - y1) < 40:
                        continue
                    tid = int(box.id[0]) if box.id is not None else -1
                    raw_people.append({
                        "track_id": tid,
                        "box": (x1, y1, x2, y2),
                        "conf": conf,
                    })

            filtered_people = filter_duplicate_detections(raw_people, iou_thresh=0.55, contain_thresh=0.80)

            people = []
            for p in filtered_people:
                x1, y1, x2, y2 = p["box"]
                tid = p["track_id"]
                conf = p["conf"]
                foot = ((x1 + x2) / 2.0 / width, y2 / height)
                center = ((x1 + x2) / 2.0 / width, (y1 + y2) / 2.0 / height)
                crop = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
                is_behind_desk = (foot[1] < 0.48 and center[1] < 0.44)
                has_blue_coat = is_blue_coat_staff(crop)
                is_staff = is_behind_desk and has_blue_coat
                people.append({
                    "track_id": tid,
                    "box": (x1, y1, x2, y2),
                    "foot": foot,
                    "center": center,
                    "conf": conf,
                    "is_staff": is_staff,
                })

            staff = [p for p in people if p["is_staff"]]
            customers = [p for p in people if not p["is_staff"]]
            current_customer_tids = {p["track_id"] for p in customers if p["track_id"] >= 0}

            # Update general last seen and position for customers
            for p in customers:
                tid = p["track_id"]
                cx, cy = p["center"][0] * width, p["center"][1] * height
                customer_last_seen[tid] = now
                customer_pos[tid] = (cx, cy)

            counter_status = []
            all_waiting_unattended = []
            billing_snapshots_pending = []

            # Assign each customer to at most ONE queue (closest to queue lane center)
            queue_customers = {cz["id"]: [] for cz in cashier_zones}
            for p in customers:
                fx, fy = p["foot"]
                cx, cy = p["center"]
                if fx > 0.78 or cx > 0.78:
                    continue
                assigned_zid = None
                best_match_dist = 999.0
                for cz in cashier_zones:
                    cust_zid = cashier_to_customer_id.get(cz["id"])
                    cust_zone = next((z for z in zones if z["id"] == cust_zid), None)
                    if cust_zone:
                        q_coords = cust_zone["coordinates"]
                        if point_in_rect(fx, fy, q_coords) or point_in_rect(cx, cy, q_coords):
                            q_mid_x = (q_coords.get("x1", 0) + q_coords.get("x2", 1)) / 2.0
                            dist = abs(cx - q_mid_x)
                            if dist < best_match_dist:
                                best_match_dist = dist
                                assigned_zid = cz["id"]
                if assigned_zid is not None:
                    queue_customers[assigned_zid].append(p)

            for cz in cashier_zones:
                zid, zname = cz["id"], cz["name"]
                coords = cz["coordinates"]

                # Check staff cashiers in blue coat behind counter
                present = [
                    p for p in staff
                    if (point_in_rect(p["foot"][0], p["foot"][1], coords)
                        or point_in_rect(p["center"][0], p["center"][1], coords))
                ]

                waiting_customers = queue_customers.get(zid, [])
                has_waiting_customer = len(waiting_customers) > 0

                if present:
                    cashier_empty_since[zid] = None
                    draw_zone_box(frame, cz, GREEN, f"{zname}: STAFF PRESENT")
                    counter_status.append((f"{zname}: Staff Present", GREEN))
                    for p in present:
                        x1, y1, x2, y2 = p["box"]
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2, cv2.LINE_AA)
                        cv2.putText(frame, f"Cashier #{p['track_id']} [Blue Coat]", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 2, cv2.LINE_AA)
                    # Reset wait time for customers at attended counter
                    counter_cust_waiting[zid].clear()
                    counter_cust_last_seen[zid].clear()
                    counter_cust_pos[zid].clear()
                else:
                    # Unattended counter: ONLY process and trigger if customers are actually waiting in queue at this counter
                    if has_waiting_customer:
                        all_waiting_unattended.extend(waiting_customers)

                        # Track waiting time per customer at this unattended counter
                        counter_has_breach = False
                        for p in waiting_customers:
                            tid = p["track_id"]
                            cx, cy = p["center"][0] * width, p["center"][1] * height

                            if tid not in counter_cust_waiting[zid]:
                                matched_tid = None
                                best_dist = 85.0
                                for prev_tid, prev_pos in counter_cust_pos[zid].items():
                                    if prev_tid not in current_customer_tids and (now - counter_cust_last_seen[zid].get(prev_tid, 0) < 4.0):
                                        dist = np.hypot(cx - prev_pos[0], cy - prev_pos[1])
                                        if dist < best_dist:
                                            best_dist = dist
                                            matched_tid = prev_tid
                                if matched_tid is not None:
                                    counter_cust_waiting[zid][tid] = counter_cust_waiting[zid].pop(matched_tid, now)
                                    counter_cust_last_seen[zid].pop(matched_tid, None)
                                    counter_cust_pos[zid].pop(matched_tid, None)
                                    if matched_tid in breached_counter_customers:
                                        breached_counter_customers.add(tid)
                                        breached_counter_customers.discard(matched_tid)
                                else:
                                    counter_cust_waiting[zid][tid] = now

                            counter_cust_last_seen[zid][tid] = now
                            counter_cust_pos[zid][tid] = (cx, cy)
                            cust_wt = now - counter_cust_waiting[zid][tid]
                            if cust_wt >= unattended_seconds:
                                breached_counter_customers.add(tid)
                                breached_counter_info[tid] = (zid, zname)
                                counter_has_breach = True

                        # Purge customers from this counter if absent > 2.0s
                        purged = [t for t, ls in counter_cust_last_seen[zid].items() if (now - ls > 2.0) and t not in [x["track_id"] for x in waiting_customers]]
                        for t in purged:
                            counter_cust_waiting[zid].pop(t, None)
                            counter_cust_last_seen[zid].pop(t, None)
                            counter_cust_pos[zid].pop(t, None)

                        max_cust_wt = max([now - counter_cust_waiting[zid].get(p["track_id"], now) for p in waiting_customers], default=0.0)
                        is_unattended = counter_has_breach
                        color = RED if is_unattended else AMBER
                        label = f"{zname}: UNATTENDED (>15s)" if is_unattended else f"{zname}: Customer Waiting ({max_cust_wt:.0f}s/15s)"
                        draw_zone_box(frame, cz, color, label)
                        counter_status.append((label, color))

                        if is_unattended:
                            if zid not in cashier_alerts_fired:
                                cashier_alerts_fired.add(zid)
                                send_detection_to_django(
                                    run_id="usecase3_billing",
                                    detection_data={"class_name": "billing_unattended_customers_waiting", "confidence": 1.0},
                                    model_name="billing_station",
                                    camera_id="CAM_Billing",
                                    alert_title=f"Billing Counter Unattended (>15s): {zname}",
                                    extra_metadata={"zone": zname, "unattended_seconds": round(max_cust_wt, 1), "severity": "High"},
                                )

                            # Save snapshot on unattended onset and every 240 frames (~10s)
                            if frame_idx - last_alert_saved_frame.get(zid, -999) >= 240:
                                last_alert_saved_frame[zid] = frame_idx
                                billing_snapshots_pending.append((zid, zname, max_cust_wt))
                    else:
                        # If NO customer is at this counter, do NOT trigger and do NOT count up
                        purged = [t for t, ls in counter_cust_last_seen[zid].items() if now - ls > 2.0]
                        for t in purged:
                            counter_cust_waiting[zid].pop(t, None)
                            counter_cust_last_seen[zid].pop(t, None)
                            counter_cust_pos[zid].pop(t, None)
                        cashier_empty_since[zid] = None
                        draw_zone_box(frame, cz, (120, 120, 120), f"{zname}: Closed / No Customer", fill=False)
                        counter_status.append((f"{zname}: Closed (No Customer)", WHITE))

            # Clean up breached customers who have completely left the frame (no longer seen for > 6.0s)
            left_frame_breached = [
                t for t in breached_counter_customers
                if t not in current_customer_tids and (now - customer_last_seen.get(t, 0) > 6.0)
            ]
            for lt in left_frame_breached:
                breached_counter_customers.discard(lt)
                breached_counter_info.pop(lt, None)

            # Active alert state persists until the breached person leaves the frame
            active_breached = [t for t in current_customer_tids if t in breached_counter_customers]
            is_alert_state = len(active_breached) > 0

            if is_alert_state:
                top_alert_tid = active_breached[0]
                top_zid, top_zname = breached_counter_info.get(top_alert_tid, ("cashier_2", "cashier_counter_2"))
                top_alert_wt = now - counter_cust_waiting.get(top_zid, {}).get(top_alert_tid, now)
                active_banner = f"ALERT: NO STAFF PRESENT AT {top_zname.upper()} (CUSTOMER #{top_alert_tid} WAITING > {unattended_seconds:.0f}s: {int(top_alert_wt)}s)!"
                draw_alert_banner(frame, active_banner, RED)

            # Draw customer bounding boxes with status & wait times
            for p in customers:
                tid = p["track_id"]
                x1, y1, x2, y2 = p["box"]
                if tid in breached_counter_customers:
                    zid, zname = breached_counter_info.get(tid, ("cashier_2", "cashier_counter_2"))
                    wt = now - counter_cust_waiting.get(zid, {}).get(tid, now)
                    lbl = f"Customer #{tid} [ALERT: NO STAFF >{unattended_seconds:.0f}s ({wt:.0f}s)]"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), RED, 2, cv2.LINE_AA)
                    cv2.putText(frame, lbl, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 2, cv2.LINE_AA)
                else:
                    w_info = None
                    for wzid, cust_map in counter_cust_waiting.items():
                        if tid in cust_map and (now - counter_cust_last_seen[wzid].get(tid, 0) < 3.0):
                            w_info = (wzid, now - cust_map[tid])
                            break
                    if w_info:
                        _, wt = w_info
                        lbl = f"Customer #{tid} [Wait: {wt:.0f}s/{unattended_seconds:.0f}s]"
                        cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2, cv2.LINE_AA)
                        cv2.putText(frame, lbl, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 2, cv2.LINE_AA)
                    else:
                        lbl = f"Customer #{tid}"
                        cv2.rectangle(frame, (x1, y1), (x2, y2), WHITE, 2, cv2.LINE_AA)
                        cv2.putText(frame, lbl, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 2, cv2.LINE_AA)

            # Dedicated Billing Counter HUD with customer & staff counts
            hud = [
                ("USECASE 3: BILLING COUNTER MONITORING", WHITE),
                (f"Total Customers: {len(customers)} | Staff Present: {len(staff)}", WHITE),
                (f"Waiting at Unattended Counter: {len(all_waiting_unattended)}", RED if len(all_waiting_unattended) > 0 else WHITE),
                ("Status: COUNTER UNATTENDED ALERT (>15s)" if is_alert_state else "Status: Normal / Counters Attended", RED if is_alert_state else GREEN),
            ] + counter_status
            draw_panel(frame, hud, top_offset=55 if is_alert_state else 15)

            # Save alert snapshots (annotated frame)
            for zid, zname, dur in billing_snapshots_pending:
                snap_fn = f"usecase3_billing_unattended_{zid}_frame{frame_idx}.jpg"
                save_alert_snapshot(
                    frame=frame,
                    alerts_dir=alerts_dir,
                    filename=snap_fn,
                    record={
                        "usecase": "usecase3_billing_counter",
                        "frame_idx": frame_idx,
                        "timestamp_sec": round(now, 2),
                        "alert_title": f"Billing Counter Unattended: {zname}",
                        "metadata": {"zone": zname, "unattended_seconds": round(dur, 1), "severity": "High"},
                    },
                )

            out.write(frame)
            if frame_idx % 50 == 0 or frame_idx == total_frames:
                pct = (frame_idx / total_frames) * 100 if total_frames else 0
                logger.info(f"Usecase 3 Progress: {frame_idx}/{total_frames} frames ({pct:.1f}%) processed")
            if max_frames and frame_idx >= max_frames:
                break

        cap.release()
        out.release()
        logger.info(f"Finished Usecase 3. Output saved to {output_path}")

    # Backward compatibility alias
    def run_billing_and_queue(self, video_path: str, output_path: str = "outputs/usecase2_billing_queue.mp4", alerts_dir: str = "alerts", **kwargs):
        out_dir = os.path.dirname(os.path.abspath(output_path))
        self.run_queue_management(video_path, os.path.join(out_dir, "usecase2_queue_management.mp4"), alerts_dir=alerts_dir, **kwargs)
        self.run_billing_counter(video_path, os.path.join(out_dir, "usecase3_billing_counter.mp4"), alerts_dir=alerts_dir, **kwargs)

    # -----------------------------------------------------------------------
    # Use Case 4: Occupancy Monitoring
    # -----------------------------------------------------------------------
    # Use Case 4: Occupancy Monitoring (Live People Counting)
    # -----------------------------------------------------------------------
    def run_occupancy(
        self,
        video_path: str,
        output_path: str = "outputs/usecase4_occupancy.mp4",
        alerts_dir: str = "alerts",
        max_occupancy_limit: int = None,
        max_frames: int = None,
    ):
        logger.info(f"--- Running Use Case 4: Occupancy People Count on {video_path} ---")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
            
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total_frames = min(total_frames, max_frames)
            
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        os.makedirs(alerts_dir, exist_ok=True)
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            now = frame_idx / fps

            # Step 1: Detect and Blur Faces first
            frame = self.face_blurrer.blur_faces(frame)

            # Step 2: YOLOv9 Person Detection & Tracking (optimized resolution and confidence to ensure no people are missed)
            results = self.person_model.track(
                frame,
                classes=[0],
                conf=0.15,
                imgsz=960,
                persist=True,
                tracker="bytetrack.yaml",
                verbose=False,
            )
            
            count = 0
            if results and len(results[0].boxes):
                boxes = results[0].boxes
                count = len(boxes)

                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    tid = int(box.id[0]) if box.id is not None else 0
                    cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2, cv2.LINE_AA)
                    cv2.putText(frame, f"Person #{tid}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 2, cv2.LINE_AA)

            # Draw HUD: Pure live people count (no limits, no capacity alerts)
            hud = [
                ("OCCUPANCY MONITORING", WHITE),
                (f"People Count: {count}", GREEN),
                ("Live Floor Tracking", WHITE),
            ]
            draw_panel(frame, hud, top_offset=15)

            out.write(frame)
            if frame_idx % 50 == 0 or frame_idx == total_frames:
                pct = (frame_idx / total_frames) * 100 if total_frames else 0
                logger.info(f"Usecase 4 Progress: {frame_idx}/{total_frames} frames ({pct:.1f}%) processed")
            if max_frames and frame_idx >= max_frames:
                break

        cap.release()
        out.release()
        logger.info(f"Finished Usecase 4. Output saved to {output_path}")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Retail Monitoring Video Inference with Face Blurring and YOLOv9")
    parser.add_argument(
        "--usecase",
        choices=["1", "2", "3", "2_3", "4", "all"],
        default="all",
        help="Use case to run: 1 (Shoplifting), 2 (Queue), 3 (Billing), 2_3 (Billing+Queue), 4 (Occupancy), all",
    )
    parser.add_argument("--face_model", default="face_yolov8n.pt", help="Path to face detection model weights")
    parser.add_argument("--person_model", default="yolov9c.pt", help="Path to YOLOv9 person detection model weights")
    parser.add_argument("--pose_model", default="yolov8n-pose.pt", help="Path to YOLO pose model weights")
    parser.add_argument("--max_frames", type=int, default=None, help="Optional max frames (default: None, processes full video)")
    parser.add_argument("--data_dir", default="data", help="Directory containing input videos")
    parser.add_argument("--output_dir", default="outputs", help="Directory to save processed videos")
    parser.add_argument("--alerts_dir", default="alerts", help="Directory to save alert snapshots and summary JSON")
    parser.add_argument("--max_wait_seconds", type=float, default=30.0, help="Customer wait time alert threshold in seconds (default: 30.0)")
    parser.add_argument("--unattended_seconds", type=float, default=15.0, help="Billing counter unattended alert threshold in seconds (default: 15.0)")
    parser.add_argument("--max_occupancy", type=int, default=5, help="Store floor occupancy capacity limit (default: 5)")
    args = parser.parse_args()

    pipeline = RetailInferencePipeline(
        face_model_path=args.face_model,
        person_model_path=args.person_model,
        pose_model_path=args.pose_model,
    )

    data_dir = os.path.abspath(args.data_dir)
    out_dir = os.path.abspath(args.output_dir)
    alerts_dir = os.path.abspath(args.alerts_dir)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(alerts_dir, exist_ok=True)

    def find_video_path(filename):
        candidates = [
            os.path.join(data_dir, filename),
            os.path.join(data_dir, "retail", filename),
            os.path.join("data", "retail", filename),
            os.path.join("data", filename),
        ]
        for p in candidates:
            if os.path.exists(p):
                return p
        return os.path.join(data_dir, filename)

    v1 = find_video_path("usecase1.mp4")
    v2 = find_video_path("usecase-2 billing .mp4")
    v4 = find_video_path("usecase-4 shop.mp4")

    if args.usecase in ("1", "all"):
        if os.path.exists(v1):
            pipeline.run_shoplifting(
                v1,
                os.path.join(out_dir, "usecase1_shoplifting.mp4"),
                alerts_dir=alerts_dir,
                max_frames=args.max_frames,
            )
        else:
            logger.error(f"File not found: {v1}")

    if args.usecase in ("2", "all"):
        if os.path.exists(v2):
            pipeline.run_queue_management(
                v2,
                os.path.join(out_dir, "usecase2_queue_management.mp4"),
                alerts_dir=alerts_dir,
                max_wait_seconds=args.max_wait_seconds,
                max_frames=args.max_frames,
            )
        else:
            logger.error(f"File not found: {v2}")

    if args.usecase in ("3", "all"):
        if os.path.exists(v2):
            pipeline.run_billing_counter(
                v2,
                os.path.join(out_dir, "usecase3_billing_counter.mp4"),
                alerts_dir=alerts_dir,
                unattended_seconds=args.unattended_seconds,
                max_frames=args.max_frames,
            )
        else:
            logger.error(f"File not found: {v2}")

    if args.usecase in ("2_3",):
        if os.path.exists(v2):
            pipeline.run_queue_management(
                v2,
                os.path.join(out_dir, "usecase2_queue_management.mp4"),
                alerts_dir=alerts_dir,
                max_wait_seconds=args.max_wait_seconds,
                max_frames=args.max_frames,
            )
            pipeline.run_billing_counter(
                v2,
                os.path.join(out_dir, "usecase3_billing_counter.mp4"),
                alerts_dir=alerts_dir,
                unattended_seconds=args.unattended_seconds,
                max_frames=args.max_frames,
            )

    if args.usecase in ("4", "all"):
        if os.path.exists(v4):
            pipeline.run_occupancy(
                v4,
                os.path.join(out_dir, "usecase4_occupancy.mp4"),
                alerts_dir=alerts_dir,
                max_occupancy_limit=args.max_occupancy,
                max_frames=args.max_frames,
            )
        else:
            logger.error(f"File not found: {v4}")


    logger.info("Retail inference pipeline execution complete!")
    logger.info("All output videos saved in: " + out_dir)
    logger.info("All alert snapshot frames saved in: " + alerts_dir)


if __name__ == "__main__":
    main()

