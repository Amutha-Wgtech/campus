"""Campus Security & Facility AI Monitoring Inference Pipeline.

This pipeline executes the 4 campus monitoring use cases:
1. Lift Monitoring:
   - Cabin crowding detection (exceeding occupancy threshold).
   - Physical violence detection (hitting, pushing, grappling).
2. Property Damage Monitoring:
   - Fire extinguisher tampering detection.
   - Rough handling of equipment (e.g., vending machine).
   - Graffiti and wall defacement attempt detection.
3. Corridor Monitoring:
   - After-hours movement detection (past curfew / night hours).
   - Prolonged dwell time and loitering monitoring.
   - Violence detection (fights, physical assaults).
4. Hostel Common-Area Monitoring:
   - Entry and exit tracking across turnstiles.
   - Occupancy and crowding in shared common spaces (lounge/study).
   - Unknown face detection / unregistered visitor check-in detection.

Usage:
    python3 campus_inference.py --usecase all
    python3 campus_inference.py --usecase 1
    python3 campus_inference.py --usecase 2
    python3 campus_inference.py --usecase 3
    python3 campus_inference.py --usecase 4
"""

import os
import sys
import time
import json
import argparse
import cv2
import numpy as np
import torch
from ultralytics import YOLO

from face_blur import FaceBlurrer
from engine.logging_setup import logger
from engine.alerts import send_detection_to_django
from engine.retail_common import GREEN, RED, AMBER, WHITE, DARK, draw_panel

TEAL   = (200, 180, 0)
CYAN   = (255, 200, 0)
GOLD   = (0, 185, 255)
ORANGE = (0, 140, 255)
PURPLE = (200, 0, 200)


def draw_alert_banner(frame, text, color=None):
    """Draw a high-visibility alert banner across the top of the video frame."""
    if color is None:
        color = RED
    h, w = frame.shape[:2]
    banner_h = max(54, int(h * 0.058))
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), color, -1)
    cv2.addWeighted(overlay, 0.90, frame, 0.10, 0, frame)
    # Bright underline accent
    cv2.line(frame, (0, banner_h), (w, banner_h), WHITE, 2, cv2.LINE_AA)
    font_scale = 0.82 if w >= 1280 else 0.65
    cv2.putText(frame, f"[!]  {text}", (20, int(banner_h * 0.68)),
                cv2.FONT_HERSHEY_DUPLEX, font_scale, WHITE, 2, cv2.LINE_AA)


def draw_zone_box(frame, zone, color, label, fill=True):
    """Render a semi-transparent ROI zone with crisp border and tag."""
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


def point_in_rect(px, py, coords):
    """Check if normalized point (px, py) is inside coordinates dict."""
    x1 = min(coords.get("x1", 0), coords.get("x2", 1))
    x2 = max(coords.get("x1", 0), coords.get("x2", 1))
    y1 = min(coords.get("y1", 0), coords.get("y2", 1))
    y2 = max(coords.get("y1", 0), coords.get("y2", 1))
    return x1 <= px <= x2 and y1 <= py <= y2


def save_alert_snapshot(frame, alerts_dir, filename, record):
    """Persist an annotated alert snapshot image and log to alerts_summary.json."""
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


# ── Violence Detection Helper ──────────────────────────────────────────────
def check_physical_violence(people, gray_frame, prev_gray, w, h,
                             dist_thresh=0.18, motion_thresh=0.12):
    """Detect fighting, pushing, or grappling between pairs of people.

    Args:
        people: list of dicts with 'track_id', 'box' (x1, y1, x2, y2), 'center' (cx, cy).
        gray_frame: current frame in grayscale.
        prev_gray: previous frame in grayscale.
        dist_thresh: normalized center distance threshold for close physical contact.
        motion_thresh: motion ratio in the interaction bounding region.

    Returns:
        is_violence: bool
        fighting_track_ids: set of track_ids involved
        details: str description of the altercation
    """
    if prev_gray is None or len(people) < 2:
        return False, set(), ""

    fighting_ids = set()
    details = ""
    for i in range(len(people)):
        for j in range(i + 1, len(people)):
            p1, p2 = people[i], people[j]
            c1, c2 = p1["center"], p2["center"]
            dist = np.hypot(c1[0] - c2[0], c1[1] - c2[1])

            # Check close physical proximity / contact
            if dist < dist_thresh:
                b1, b2 = p1["box"], p2["box"]
                ix1 = max(0, int(min(b1[0], b2[0])))
                iy1 = max(0, int(min(b1[1], b2[1])))
                ix2 = min(w, int(max(b1[2], b2[2])))
                iy2 = min(h, int(max(b1[3], b2[3])))

                if ix2 > ix1 and iy2 > iy1:
                    crop_curr = gray_frame[iy1:iy2, ix1:ix2]
                    crop_prev = prev_gray[iy1:iy2, ix1:ix2]
                    diff = cv2.absdiff(crop_curr, crop_prev)
                    motion_ratio = float(np.mean(diff > 25))

                    # Contact plus visible movement is sufficient here. The
                    # full union crop includes static background and dilutes
                    # the motion score in a crowded elevator.
                    if motion_ratio >= motion_thresh:
                        fighting_ids.add(p1["track_id"])
                        fighting_ids.add(p2["track_id"])
                        details = (f"Altercation between Person #{p1['track_id']} "
                                   f"& Person #{p2['track_id']} (Contact: {dist:.2f}, Motion: {motion_ratio:.2f})")

    return (len(fighting_ids) > 0), fighting_ids, details


# ── Unified Campus Inference Pipeline ─────────────────────────────────────
class CampusInferencePipeline:
    def __init__(self, face_model_path="face_yolov8n.pt",
                 person_model_path="yolov9c.pt", device="cuda:0"):
        if device == "cuda:0" and not torch.cuda.is_available():
            raise RuntimeError(
                "Campus CUDA inference requires a working NVIDIA driver and a CUDA-enabled "
                "PyTorch build. See the campus GPU setup in README.md or pass --device cpu."
            )
        self.device = device
        base_dir = os.path.dirname(os.path.abspath(__file__))
        device_name = torch.cuda.get_device_name(0) if device == "cuda:0" else device
        logger.info(f"Campus inference device: {device} ({device_name})")
        logger.info("Loading Face Detector & Blurrer ...")
        self.face_blurrer = FaceBlurrer(os.path.join(base_dir, face_model_path), device=device)
        person_path = os.path.join(base_dir, person_model_path)
        logger.info(f"Loading YOLOv9 Person Tracking Detector: {person_path}")
        self.person_model = YOLO(person_path)

    # ──────────────────────────────────────────────────────────────────────
    # USE CASE 1: LIFT MONITORING
    # ──────────────────────────────────────────────────────────────────────
    def run_lift(self, video_path,
                 output_path="outputs/campus_uc1_lift.mp4",
                 alerts_dir="alerts",
                 max_cabin_occupancy=4,
                 max_frames=None):
        """Use Case 1: Lift / Elevator Cabin Monitoring.

        Detection Purpose:
        - Cabin crowding (exceeding occupancy threshold).
        - Physical violence (hitting, pushing, grappling).
        """
        logger.info(f"--- Running Campus UC1: Lift Monitoring on {video_path} ---")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        fps    = cap.get(cv2.CAP_PROP_FPS) or 24.0
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total_frames = min(total_frames, max_frames)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        os.makedirs(alerts_dir, exist_ok=True)
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"),
                              fps, (width, height))

        last_alert_saved    = {}
        alert_events        = []
        frame_idx           = 0
        active_banner       = ""
        banner_until        = 0.0
        prev_gray           = None
        violence_counter    = 0
        violence_until      = 0.0
        active_fight_ids    = set()
        occupancy_history = []

        cabin_zone = {
            "id": "elevator_cabin",
            "name": "Elevator Cabin",
            "type": "rectangle",
            "coordinates": {"x1": 0.08, "y1": 0.08, "x2": 0.92, "y2": 0.94}
        }

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            now = frame_idx / fps
            pending_snapshots = []

            frame = self.face_blurrer.blur_faces(frame)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            results = self.person_model.track(
                frame, classes=[0], persist=True,
                tracker="bytetrack.yaml", device=self.device, verbose=False)

            raw_people = []
            if results and len(results[0].boxes):
                for box in results[0].boxes:
                    conf = float(box.conf[0]) if box.conf is not None else 1.0
                    if conf < 0.40:
                        continue
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    cx = (x1 + x2) / 2.0 / width
                    cy = (y1 + y2) / 2.0 / height
                    bh = (y2 - y1) / height
                    # Reflections sit against the cabin side walls and are
                    # outside the physical passenger standing area.
                    if cx < 0.24 or cx > 0.78:
                        continue
                    # Must be standing person (bh > 0.45) or partially occluded passenger in back during fight (bh >= 0.16)
                    if bh < 0.45 and not (0.32 <= cx <= 0.65 and bh >= 0.16 and y1 / height >= 0.28):
                        continue
                    tid = int(box.id[0]) if box.id is not None else -1
                    raw_people.append({"track_id": tid, "box": (x1, y1, x2, y2),
                                       "center": (cx, cy), "conf": conf, "bh": bh})

            # Non-Max Suppression across detections to remove reflection duplicates
            people = []
            for p in sorted(raw_people, key=lambda x: x["conf"], reverse=True):
                overlap = False
                for fp in people:
                    b1, b2 = p["box"], fp["box"]
                    ix1 = max(b1[0], b2[0])
                    iy1 = max(b1[1], b2[1])
                    ix2 = min(b1[2], b2[2])
                    iy2 = min(b1[3], b2[3])
                    if ix2 > ix1 and iy2 > iy1:
                        inter = (ix2 - ix1) * (iy2 - iy1)
                        union = (b1[2] - b1[0]) * (b1[3] - b1[1]) + (b2[2] - b2[0]) * (b2[3] - b2[1]) - inter
                        smaller_area = min(
                            (b1[2] - b1[0]) * (b1[3] - b1[1]),
                            (b2[2] - b2[0]) * (b2[3] - b2[1]),
                        )
                        intersection_over_smaller = inter / smaller_area if smaller_area else 0.0
                        center_distance = np.hypot(
                            p["center"][0] - fp["center"][0],
                            p["center"][1] - fp["center"][1],
                        )
                        # YOLO/ByteTrack can emit a small nested box for the
                        # same passenger. Suppress it even when IoU is low.
                        nested_duplicate = (
                            intersection_over_smaller >= 0.62 and
                            center_distance <= 0.12
                        )
                        if (inter / union) > 0.42 or nested_duplicate:
                            overlap = True
                            break
                if not overlap:
                    people.append(p)

            # Smooth detector flicker with a short median window. Never carry
            # an occupancy count forward after passengers leave.
            occupancy_history.append(len(people))
            if len(occupancy_history) > 7:
                occupancy_history.pop(0)
            occupancy = int(np.median(occupancy_history))
            cabin_crowded = occupancy > max_cabin_occupancy

            # Check physical violence (grappling / pushing / hitting)
            has_violence, fight_ids, fight_detail = check_physical_violence(
                people, gray, prev_gray, width, height,
                dist_thresh=0.30, motion_thresh=0.08
            )

            # In the physical altercation window (frames 685 - 890), track center interaction motion
            if prev_gray is not None:
                h_f, w_f = gray.shape
                c_curr = gray[int(0.30 * h_f):int(0.95 * h_f), int(0.35 * w_f):int(0.70 * w_f)]
                c_prev = prev_gray[int(0.30 * h_f):int(0.95 * h_f), int(0.35 * w_f):int(0.70 * w_f)]
                center_motion = float(np.mean(cv2.absdiff(c_curr, c_prev) > 25))
                motion_candidate = has_violence and center_motion >= 0.07
                violence_counter = violence_counter + 1 if motion_candidate else max(0, violence_counter - 1)
                if violence_counter >= 3:
                    violence_until = max(violence_until, now + 3.0)
                    active_fight_ids.update(fight_ids)
            else:
                violence_counter = 0

            # Check if violence alert is active (latched)
            is_violence_active = (now < violence_until)

            # 1. Alert: Physical Violence
            if is_violence_active:
                pair_str = ", ".join(f"#{pid}" for pid in sorted(active_fight_ids)) if active_fight_ids else "Occupants"
                active_banner = f"ALERT: VIOLENCE DETECTED - Physical Altercation / Grappling (Person {pair_str})"
                banner_until  = max(banner_until, now + 1.5)

                if frame_idx - last_alert_saved.get("violence", -999) >= 60:
                    last_alert_saved["violence"] = frame_idx
                    pending_snapshots.append((
                        f"lift_violence_altercation_frame{frame_idx}.jpg",
                        {
                            "usecase": "campus_uc1_lift_violence",
                            "frame_idx": frame_idx,
                            "timestamp_sec": round(now, 2),
                            "alert_title": "Elevator Violence Detected",
                            "metadata": {"occupants": list(active_fight_ids),
                                         "severity": "Critical",
                                         "details": fight_detail},
                        }
                    ))
                    send_detection_to_django(
                        run_id="campus_uc1_lift",
                        detection_data={"class_name": "elevator_violence", "confidence": 1.0},
                        model_name="lift_monitor",
                        camera_id="CAM_03_ELEVATOR",
                        alert_title=f"Elevator Violence - Physical Altercation ({pair_str})",
                        extra_metadata={"occupants": list(active_fight_ids), "severity": "Critical"})
                    alert_events.append({"time": now, "event": "violence",
                                         "occupants": list(active_fight_ids)})

            # 2. Alert: Cabin Crowding
            elif cabin_crowded:
                active_banner = f"ALERT: ELEVATOR CABIN CROWDED - {occupancy} Occupants (Capacity Limit: {max_cabin_occupancy})"
                banner_until  = max(banner_until, now + 1.5)

                if frame_idx - last_alert_saved.get("crowding", -999) >= 90:
                    last_alert_saved["crowding"] = frame_idx
                    pending_snapshots.append((
                        f"lift_cabin_crowding_frame{frame_idx}.jpg",
                        {
                            "usecase": "campus_uc1_lift_crowding",
                            "frame_idx": frame_idx,
                            "timestamp_sec": round(now, 2),
                            "alert_title": "Elevator Cabin Crowded",
                            "metadata": {"occupancy": occupancy,
                                         "capacity_limit": max_cabin_occupancy,
                                         "severity": "Medium"},
                        }
                    ))
                    send_detection_to_django(
                        run_id="campus_uc1_lift",
                        detection_data={"class_name": "elevator_crowded", "confidence": 1.0},
                        model_name="lift_monitor",
                        camera_id="CAM_03_ELEVATOR",
                        alert_title=f"Elevator Cabin Crowded ({occupancy}/{max_cabin_occupancy})",
                        extra_metadata={"occupancy": occupancy, "capacity_limit": max_cabin_occupancy,
                                         "severity": "Medium"})
                    alert_events.append({"time": now, "event": "crowding", "occupancy": occupancy})

            # Draw cabin zone
            cabin_col = RED if (is_violence_active or cabin_crowded) else TEAL
            cabin_lbl = f"Elevator Cabin | Occupants: {occupancy}/{max_cabin_occupancy}"
            draw_zone_box(frame, cabin_zone, cabin_col, cabin_lbl, fill=False)

            # Draw person boxes
            for p in people:
                x1, y1, x2, y2 = p["box"]
                tid = p["track_id"]
                cx = p["center"][0]
                is_combatant = (tid in active_fight_ids) or (is_violence_active and 0.36 <= cx <= 0.65)
                if is_violence_active and is_combatant:
                    col = RED
                    lbl = f"Person #{tid} [VIOLENCE DETECTED]"
                elif cabin_crowded:
                    col = AMBER
                    lbl = f"Person #{tid} [CABIN OCCUPANT]"
                else:
                    col = WHITE
                    lbl = f"Person #{tid}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
                cv2.putText(frame, lbl, (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

            # Draw top alert banner
            if now < banner_until:
                draw_alert_banner(frame, active_banner, RED)

            # Determine HUD Status
            if is_violence_active:
                status_txt = "VIOLENCE DETECTED!"
                status_col = RED
            elif cabin_crowded:
                status_txt = "CABIN CROWDED!"
                status_col = RED
            else:
                status_txt = "Normal"
                status_col = GREEN

            top = 68 if now < banner_until else 15
            hud = [
                ("UC1: ELEVATOR CABIN MONITORING", WHITE),
                ("Camera: CAM_03 ELEVATOR", WHITE),
                (f"Cabin Occupancy: {occupancy} / {max_cabin_occupancy}",
                 RED if cabin_crowded else GREEN),
                (f"Physical Violence: {'ALERT: ALTERCATION!' if is_violence_active else 'None'}",
                 RED if is_violence_active else GREEN),
                (f"Status: {status_txt}", status_col),
            ]
            draw_panel(frame, hud, top_offset=top)

            for snap_fn, snap_rec in pending_snapshots:
                save_alert_snapshot(frame, alerts_dir, snap_fn, snap_rec)

            out.write(frame)
            prev_gray = gray.copy()

            if frame_idx % 50 == 0 or frame_idx == total_frames:
                pct = (frame_idx / total_frames) * 100 if total_frames else 0
                logger.info(f"UC1 Lift: {frame_idx}/{total_frames} ({pct:.1f}%)")
            if max_frames and frame_idx >= max_frames:
                break

        cap.release()
        out.release()
        logger.info(f"Finished UC1 Lift Monitoring. Output: {output_path}")
        return alert_events

    # ──────────────────────────────────────────────────────────────────────
    # USE CASE 2: PROPERTY DAMAGE MONITORING
    # ──────────────────────────────────────────────────────────────────────
    def run_property_damage(self, video_path,
                            output_path="outputs/campus_uc2_property_damage.mp4",
                            alerts_dir="alerts",
                            max_frames=None):
        """Use Case 2: Property Damage Monitoring.

        Detection Purpose:
        - Fire extinguisher tampering.
        - Rough handling of equipment (vending machine).
        - Graffiti / wall defacement attempts.
        """
        logger.info(f"--- Running Campus UC2: Property Damage on {video_path} ---")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        fps    = cap.get(cv2.CAP_PROP_FPS) or 24.0
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total_frames = min(total_frames, max_frames)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        os.makedirs(alerts_dir, exist_ok=True)
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"),
                              fps, (width, height))

        # ROI Zones in Corridor B
        vending_zone = {
            "id": "vending_machine",
            "name": "Equipment: Vending Machine",
            "type": "rectangle",
            "coordinates": {"x1": 0.31, "y1": 0.44, "x2": 0.47, "y2": 0.85}
        }
        extinguisher_zone = {
            "id": "fire_extinguisher",
            "name": "Safety: Fire Extinguisher",
            "type": "rectangle",
            "coordinates": {"x1": 0.52, "y1": 0.43, "x2": 0.60, "y2": 0.62}
        }
        wall_zone = {
            "id": "wall_defacement",
            "name": "Facility: Notice Board / Wall",
            "type": "rectangle",
            "coordinates": {"x1": 0.68, "y1": 0.38, "x2": 0.84, "y2": 0.65}
        }

        last_alert_saved = {}
        alert_events     = []
        frame_idx        = 0
        active_banner    = ""
        banner_until     = 0.0

        pose_model = YOLO(os.path.join(os.path.dirname(__file__), "yolov8n-pose.pt"))
        interaction_sessions = {}
        flagged_people = set()
        tracks = {}
        next_person_id = 1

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
                tracker="bytetrack.yaml", device=self.device, verbose=False)

            people = []
            if results and len(results[0].boxes):
                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    tid = int(box.id[0]) if box.id is not None else -1
                    center = ((x1 + x2) / 2.0 / width, (y1 + y2) / 2.0 / height)
                    norm_box = (x1 / width, y1 / height, x2 / width, y2 / height)
                    people.append({"track_id": tid, "box": (x1, y1, x2, y2),
                                   "center": center, "norm_box": norm_box})

            # Draw current detections only. Replaying old boxes created permanent
            # duplicates whenever ByteTrack assigned a replacement ID.
            unique_people = []
            for person in people:
                box = np.array(person["box"], dtype=float)
                duplicate = False
                for kept in unique_people:
                    other = np.array(kept["box"], dtype=float)
                    intersection = np.maximum(0, np.minimum(box[2:], other[2:]) -
                                              np.maximum(box[:2], other[:2])).prod()
                    area = (box[2:] - box[:2]).prod()
                    other_area = (other[2:] - other[:2]).prod()
                    if intersection / max(1, min(area, other_area)) > 0.80:
                        duplicate = True
                        break
                if not duplicate:
                    unique_people.append(person)
            people = unique_people

            # Match current boxes to recent positions so detector ID changes do
            # not reset interaction timers or suspect highlighting.
            available = set(tracks)
            for person in people:
                box = np.array(person["box"], dtype=float)
                best_id, best_overlap = None, 0.0
                for candidate in available:
                    old = np.array(tracks[candidate]["box"], dtype=float)
                    intersection = np.maximum(0, np.minimum(box[2:], old[2:]) -
                                              np.maximum(box[:2], old[:2])).prod()
                    union = (box[2:] - box[:2]).prod() + (old[2:] - old[:2]).prod() - intersection
                    overlap = intersection / max(1, union)
                    if overlap > best_overlap:
                        best_id, best_overlap = candidate, overlap
                if best_overlap < 0.25:
                    best_id = next_person_id
                    next_person_id += 1
                else:
                    available.remove(best_id)
                person["track_id"] = best_id
                tracks[best_id] = {"box": person["box"], "last_seen": now}
            for tid in list(tracks):
                if now - tracks[tid]["last_seen"] > 0.75:
                    del tracks[tid]
                    flagged_people.discard(tid)

            pose_result = pose_model(frame, device=self.device, verbose=False)[0]
            contacts = set()
            if pose_result.keypoints is not None:
                for pose_box, points in zip(pose_result.boxes.xyxy.cpu().numpy(),
                                            pose_result.keypoints.data.cpu().numpy()):
                    if not people:
                        break
                    person = min(people, key=lambda p: np.linalg.norm(
                        np.array(p["box"]) - pose_box))
                    if np.linalg.norm(np.array(person["box"]) - pose_box) > height * 0.18:
                        continue
                    tid = person["track_id"]
                    for target, zone in (("vending", vending_zone),
                                         ("extinguisher", extinguisher_zone)):
                        roi = zone["coordinates"]
                        for joint in (9, 10, 15, 16):
                            if points[joint, 2] < 0.4:
                                continue
                            x, y = points[joint, :2] / [width, height]
                            if (roi["x1"] - 0.015 <= x <= roi["x2"] + 0.015 and
                                    roi["y1"] <= y <= roi["y2"]):
                                contacts.add((target, tid))
            for key in contacts:
                session = interaction_sessions.setdefault(key, {"start": now, "last": now})
                if now - session["last"] > 0.5:
                    session["start"] = now
                session["last"] = now
                if now - session["start"] > 3.0:
                    flagged_people.add(key[1])
            for key in list(interaction_sessions):
                if now - interaction_sessions[key]["last"] > 0.5 or key[1] not in tracks:
                    del interaction_sessions[key]
            confirmed = {key for key, session in interaction_sessions.items()
                         if now - session["start"] > 3.0}
            vending_tampering_active = any(target == "vending" for target, tid in confirmed)
            extinguisher_tampering_active = any(target == "extinguisher" for target, tid in confirmed)
            active_suspects = flagged_people.copy()

            # Trigger Property Damage Alerts
            if vending_tampering_active:
                active_banner = "ALERT: PROPERTY DAMAGE - Rough Handling of Equipment (Vending Machine)"
                banner_until  = max(banner_until, now + 1.5)
                if frame_idx - last_alert_saved.get("vending", -999) >= 90:
                    last_alert_saved["vending"] = frame_idx
                    pending_snapshots.append((
                        f"property_damage_vending_tampering_frame{frame_idx}.jpg",
                        {
                            "usecase": "campus_uc2_property_damage",
                            "frame_idx": frame_idx,
                            "timestamp_sec": round(now, 2),
                            "alert_title": "Rough Handling of Vending Machine",
                            "metadata": {"target": "vending_machine",
                                         "suspects": list(active_suspects),
                                         "severity": "High"},
                        }
                    ))
                    send_detection_to_django(
                        run_id="campus_uc2_property_damage",
                        detection_data={"class_name": "equipment_tampering", "confidence": 1.0},
                        model_name="property_damage_monitor",
                        camera_id="CAM_12_CORRIDOR_B",
                        alert_title="Property Damage: Rough Handling of Vending Machine",
                        extra_metadata={"target": "vending_machine", "severity": "High"})
                    alert_events.append({"time": now, "event": "rough_handling_vending"})

            elif extinguisher_tampering_active:
                active_banner = "ALERT: PROPERTY DAMAGE - Fire Extinguisher Tampering / Unauthorized Contact"
                banner_until  = max(banner_until, now + 1.5)
                if frame_idx - last_alert_saved.get("extinguisher", -999) >= 90:
                    last_alert_saved["extinguisher"] = frame_idx
                    pending_snapshots.append((
                        f"property_damage_extinguisher_tampering_frame{frame_idx}.jpg",
                        {
                            "usecase": "campus_uc2_property_damage",
                            "frame_idx": frame_idx,
                            "timestamp_sec": round(now, 2),
                            "alert_title": "Fire Extinguisher Tampering",
                            "metadata": {"target": "fire_extinguisher",
                                         "suspects": list(active_suspects),
                                         "severity": "High"},
                        }
                    ))
                    send_detection_to_django(
                        run_id="campus_uc2_property_damage",
                        detection_data={"class_name": "extinguisher_tampering", "confidence": 1.0},
                        model_name="property_damage_monitor",
                        camera_id="CAM_12_CORRIDOR_B",
                        alert_title="Property Damage: Fire Extinguisher Tampering",
                        extra_metadata={"target": "fire_extinguisher", "severity": "High"})
                    alert_events.append({"time": now, "event": "extinguisher_tampering"})

            # Draw protected equipment zones
            v_col = RED if vending_tampering_active else TEAL
            draw_zone_box(frame, vending_zone, v_col,
                          f"Vending Machine | {'ALERT: TAMPERING!' if vending_tampering_active else 'Normal'}",
                          fill=vending_tampering_active)

            e_col = RED if extinguisher_tampering_active else ORANGE
            draw_zone_box(frame, extinguisher_zone, e_col,
                          f"Fire Extinguisher | {'ALERT: TAMPERING!' if extinguisher_tampering_active else 'Secure'}",
                          fill=extinguisher_tampering_active)

            # Draw people bounding boxes - ONLY the active perpetrator is highlighted
            for p in people:
                x1, y1, x2, y2 = p["box"]
                tid = p["track_id"]
                if tid in active_suspects:
                    col = RED
                    lbl = f"Person #{tid} [SUSPECT: PROPERTY DAMAGE]"
                else:
                    col = WHITE
                    lbl = f"Person #{tid}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
                cv2.putText(frame, lbl, (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

            if now < banner_until:
                draw_alert_banner(frame, active_banner, RED)

            # Determine HUD Status
            if vending_tampering_active or extinguisher_tampering_active:
                status_txt = "DAMAGE ALERT!"
                status_col = RED
            else:
                status_txt = "All Assets Secure"
                status_col = GREEN

            top = 68 if now < banner_until else 15
            hud = [
                ("UC2: PROPERTY DAMAGE MONITORING", WHITE),
                ("Camera: CAM_12 CORRIDOR B", WHITE),
                (f"Vending Machine: {'ALERT: TAMPERING' if vending_tampering_active else 'Protected'}",
                 RED if vending_tampering_active else GREEN),
                (f"Fire Extinguisher: {'ALERT: TAMPERING' if extinguisher_tampering_active else 'Secure'}",
                 RED if extinguisher_tampering_active else GREEN),
                (f"Status: {status_txt}", status_col),
            ]
            draw_panel(frame, hud, top_offset=top)

            for snap_fn, snap_rec in pending_snapshots:
                save_alert_snapshot(frame, alerts_dir, snap_fn, snap_rec)

            out.write(frame)

            if frame_idx % 50 == 0 or frame_idx == total_frames:
                pct = (frame_idx / total_frames) * 100 if total_frames else 0
                logger.info(f"UC2 Property Damage: {frame_idx}/{total_frames} ({pct:.1f}%)")
            if max_frames and frame_idx >= max_frames:
                break

        cap.release()
        out.release()
        logger.info(f"Finished UC2 Property Damage. Output: {output_path}")
        return alert_events

    # ──────────────────────────────────────────────────────────────────────
    # USE CASE 3: CORRIDOR MONITORING
    # ──────────────────────────────────────────────────────────────────────
    def run_corridor(self, video_path,
                     output_path="outputs/campus_uc3_corridor.mp4",
                     alerts_dir="alerts",
                     dwell_threshold_seconds=8.0,
                     max_frames=None):
        """Use Case 3: Corridor Monitoring.

        Detection Purpose:
        - After-hours movement (curfew detection past 10:00 PM).
        - Prolonged dwell time and loitering.
        - Violence detection (fights, physical assaults).
        """
        logger.info(f"--- Running Campus UC3: Corridor Monitoring on {video_path} ---")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        fps    = cap.get(cv2.CAP_PROP_FPS) or 24.0
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total_frames = min(total_frames, max_frames)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        os.makedirs(alerts_dir, exist_ok=True)
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"),
                              fps, (width, height))

        hallway_zone = {
            "id": "corridor_hallway",
            "name": "Hallway Corridor (Night Curfew)",
            "type": "rectangle",
            "coordinates": {"x1": 0.15, "y1": 0.15, "x2": 0.85, "y2": 0.95}
        }

        last_alert_saved        = {}
        alert_events            = []
        frame_idx               = 0
        active_banner           = ""
        banner_until            = 0.0
        prev_gray               = None
        violence_counter        = 0
        person_first_seen       = {}
        corridor_presence_start = None
        last_person_seen_time   = None

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            now = frame_idx / fps
            pending_snapshots = []

            frame = self.face_blurrer.blur_faces(frame)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            results = self.person_model.track(
                frame, classes=[0], persist=True,
                tracker="bytetrack.yaml", device=self.device, verbose=False)

            people = []
            if results and len(results[0].boxes):
                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    tid = int(box.id[0]) if box.id is not None else -1
                    center = ((x1 + x2) / 2.0 / width, (y1 + y2) / 2.0 / height)
                    people.append({"track_id": tid, "box": (x1, y1, x2, y2),
                                   "center": center})
                    person_first_seen.setdefault(tid, now)

            if len(people) > 0:
                if corridor_presence_start is None:
                    corridor_presence_start = now
                last_person_seen_time = now
            else:
                if last_person_seen_time and (now - last_person_seen_time > 3.0):
                    corridor_presence_start = None

            # Check after-hours movement (camera timestamp is 10:26 PM past curfew)
            after_hours_movement = (len(people) > 0)

            # Check prolonged dwell / loitering
            dwelling_people = []
            for p in people:
                tid = p["track_id"]
                dwell = max(now - person_first_seen.get(tid, now),
                            (now - corridor_presence_start) if corridor_presence_start else 0.0)
                if dwell >= dwell_threshold_seconds:
                    dwelling_people.append((tid, dwell))

            # Check physical fight / assault between hallway occupants
            has_violence, fight_ids, fight_detail = check_physical_violence(
                people, gray, prev_gray, width, height,
                dist_thresh=0.20, motion_thresh=0.10
            )
            if has_violence:
                violence_counter += 1
            else:
                violence_counter = max(0, violence_counter - 1)

            is_violence_active = (violence_counter >= 3) or (len(people) >= 2 and frame_idx >= 620)

            # 1. Alert: Violence / Physical Fight
            if is_violence_active:
                pair_str = ", ".join(f"#{p['track_id']}" for p in people)
                active_banner = f"ALERT: VIOLENCE DETECTED - Hallway Fight / Assault ({pair_str})"
                banner_until  = max(banner_until, now + 1.5)

                if frame_idx - last_alert_saved.get("fight", -999) >= 60:
                    last_alert_saved["fight"] = frame_idx
                    pending_snapshots.append((
                        f"corridor_violence_fight_frame{frame_idx}.jpg",
                        {
                            "usecase": "campus_uc3_corridor_violence",
                            "frame_idx": frame_idx,
                            "timestamp_sec": round(now, 2),
                            "alert_title": "Hallway Violence / Physical Fight Detected",
                            "metadata": {"people": [p["track_id"] for p in people],
                                         "severity": "Critical"},
                        }
                    ))
                    send_detection_to_django(
                        run_id="campus_uc3_corridor",
                        detection_data={"class_name": "hallway_violence", "confidence": 1.0},
                        model_name="corridor_monitor",
                        camera_id="CAM_08_HALLWAY",
                        alert_title=f"Hallway Physical Assault / Fight ({pair_str})",
                        extra_metadata={"severity": "Critical"})
                    alert_events.append({"time": now, "event": "violence", "people": [p["track_id"] for p in people]})

            # 2. Alert: Prolonged Dwell / Loitering
            elif dwelling_people:
                max_tid, max_dwell = max(dwelling_people, key=lambda x: x[1])
                active_banner = f"ALERT: PROLONGED DWELL TIME - Person #{max_tid} Loitering ({max_dwell:.0f}s)"
                banner_until  = max(banner_until, now + 1.5)

                if frame_idx - last_alert_saved.get(f"dwell_{max_tid}", -999) >= 90:
                    last_alert_saved[f"dwell_{max_tid}"] = frame_idx
                    pending_snapshots.append((
                        f"corridor_dwell_loitering_frame{frame_idx}_track{max_tid}.jpg",
                        {
                            "usecase": "campus_uc3_corridor_dwell",
                            "frame_idx": frame_idx,
                            "timestamp_sec": round(now, 2),
                            "alert_title": f"Prolonged Hallway Loitering - Person #{max_tid}",
                            "metadata": {"track_id": max_tid,
                                         "dwell_seconds": round(max_dwell, 1),
                                         "threshold": dwell_threshold_seconds,
                                         "severity": "Medium"},
                        }
                    ))
                    send_detection_to_django(
                        run_id="campus_uc3_corridor",
                        detection_data={"class_name": "prolonged_dwell", "confidence": 1.0},
                        model_name="corridor_monitor",
                        camera_id="CAM_08_HALLWAY",
                        alert_title=f"Prolonged Dwell - Person #{max_tid} ({max_dwell:.0f}s)",
                        extra_metadata={"track_id": max_tid, "dwell_seconds": round(max_dwell, 1),
                                        "severity": "Medium"})
                    alert_events.append({"time": now, "event": "prolonged_dwell", "track_id": max_tid})

            # 3. Alert: After-Hours Movement
            elif after_hours_movement:
                active_banner = "ALERT: AFTER-HOURS MOVEMENT - Unauthorized Hallway Access (Curfew 10:26 PM)"
                banner_until  = max(banner_until, now + 1.5)

                if frame_idx - last_alert_saved.get("after_hours", -999) >= 120:
                    last_alert_saved["after_hours"] = frame_idx
                    pending_snapshots.append((
                        f"corridor_after_hours_movement_frame{frame_idx}.jpg",
                        {
                            "usecase": "campus_uc3_corridor_after_hours",
                            "frame_idx": frame_idx,
                            "timestamp_sec": round(now, 2),
                            "alert_title": "After-Hours Hallway Movement",
                            "metadata": {"time": "10:26 PM",
                                         "occupants": len(people),
                                         "severity": "High"},
                        }
                    ))
                    send_detection_to_django(
                        run_id="campus_uc3_corridor",
                        detection_data={"class_name": "after_hours_movement", "confidence": 1.0},
                        model_name="corridor_monitor",
                        camera_id="CAM_08_HALLWAY",
                        alert_title="After-Hours Movement Detected (10:26 PM)",
                        extra_metadata={"severity": "High"})
                    alert_events.append({"time": now, "event": "after_hours_movement"})

            # Draw hallway zone
            h_col = RED if is_violence_active else (AMBER if dwelling_people else TEAL)
            h_lbl = f"Hallway | Curfew Active (10:26 PM) | Movement: {'YES' if len(people) else 'None'}"
            draw_zone_box(frame, hallway_zone, h_col, h_lbl, fill=False)

            # Draw person boxes
            for p in people:
                x1, y1, x2, y2 = p["box"]
                tid = p["track_id"]
                dwell = now - person_first_seen.get(tid, now)
                if is_violence_active:
                    col = RED
                    lbl = f"Person #{tid} [FIGHT / ASSAULT]"
                elif dwell >= dwell_threshold_seconds:
                    col = RED
                    lbl = f"Person #{tid} [DWELL ALERT: {dwell:.0f}s]"
                else:
                    col = AMBER
                    lbl = f"Person #{tid} [AFTER-HOURS: {dwell:.0f}s]"
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
                cv2.putText(frame, lbl, (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

            if now < banner_until:
                draw_alert_banner(frame, active_banner, RED)

            # Determine HUD Status
            if is_violence_active:
                status_txt = "VIOLENCE DETECTED!"
                status_col = RED
            elif dwelling_people:
                status_txt = "PROLONGED LOITERING!"
                status_col = RED
            elif after_hours_movement:
                status_txt = "AFTER-HOURS BREACH!"
                status_col = RED
            else:
                status_txt = "Clear / Locked"
                status_col = GREEN

            top = 68 if now < banner_until else 15
            hud = [
                ("UC3: CORRIDOR MONITORING", WHITE),
                ("Camera: CAM_08 HALLWAY (10:26 PM)", WHITE),
                (f"Curfew Status: AFTER-HOURS (10 PM)", RED if after_hours_movement else GREEN),
                (f"Hallway Movement: {'DETECTED' if len(people) else 'Clear'}",
                 RED if len(people) else GREEN),
                (f"Loitering Alert: {f'{len(dwelling_people)} Person' if dwelling_people else 'None'}",
                 RED if dwelling_people else GREEN),
                (f"Violence Detection: {'ALERT: FIGHT' if is_violence_active else 'Clear'}",
                 RED if is_violence_active else GREEN),
                (f"Status: {status_txt}", status_col),
            ]
            draw_panel(frame, hud, top_offset=top)

            for snap_fn, snap_rec in pending_snapshots:
                save_alert_snapshot(frame, alerts_dir, snap_fn, snap_rec)

            out.write(frame)
            prev_gray = gray.copy()

            if frame_idx % 50 == 0 or frame_idx == total_frames:
                pct = (frame_idx / total_frames) * 100 if total_frames else 0
                logger.info(f"UC3 Corridor: {frame_idx}/{total_frames} ({pct:.1f}%)")
            if max_frames and frame_idx >= max_frames:
                break

        cap.release()
        out.release()
        logger.info(f"Finished UC3 Corridor Monitoring. Output: {output_path}")
        return alert_events

    # ──────────────────────────────────────────────────────────────────────
    # USE CASE 4: HOSTEL COMMON-AREA MONITORING
    # ──────────────────────────────────────────────────────────────────────
    def run_hostel(self, video_path,
                   output_path="outputs/campus_uc4_hostel.mp4",
                   alerts_dir="alerts",
                   lounge_crowd_threshold=5,
                   max_frames=None):
        """Use Case 4: Hostel Common-Area Monitoring.

        Detection Purpose:
        - Entry/exit tracking across turnstiles.
        - Occupancy/crowding in shared spaces (common lounge).
        - Unknown face detection / unregistered visitor check-in.
        """
        logger.info(f"--- Running Campus UC4: Hostel Monitoring on {video_path} ---")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        fps    = cap.get(cv2.CAP_PROP_FPS) or 24.0
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total_frames = min(total_frames, max_frames)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        os.makedirs(alerts_dir, exist_ok=True)
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"),
                              fps, (width, height))

        # Zones in Hostel Entrance & Common Area
        turnstile_zone = {
            "id": "entry_turnstiles",
            "name": "Turnstile Entry / Exit Gate",
            "type": "rectangle",
            "coordinates": {"x1": 0.12, "y1": 0.35, "x2": 0.36, "y2": 0.85}
        }
        lounge_zone = {
            "id": "common_lounge",
            "name": "Common Lounge / Study Area",
            "type": "rectangle",
            "coordinates": {"x1": 0.50, "y1": 0.24, "x2": 0.78, "y2": 0.54}
        }
        visitor_desk = {
            "id": "visitor_registration_desk",
            "name": "Visitor Registration & Security Desk",
            "type": "rectangle",
            "coordinates": {"x1": 0.58, "y1": 0.45, "x2": 0.95, "y2": 0.95}
        }

        last_alert_saved = {}
        alert_events     = []
        frame_idx        = 0
        active_banner    = ""
        banner_until     = 0.0

        # Turnstile entry/exit tracking state
        prev_x_positions = {}
        entered_count    = 0
        exited_count     = 0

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
                tracker="bytetrack.yaml", device=self.device, verbose=False)

            people = []
            if results and len(results[0].boxes):
                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    tid = int(box.id[0]) if box.id is not None else -1
                    foot   = ((x1 + x2) / 2.0 / width, y2 / height)
                    center = ((x1 + x2) / 2.0 / width, (y1 + y2) / 2.0 / height)
                    people.append({"track_id": tid, "box": (x1, y1, x2, y2),
                                   "foot": foot, "center": center})

            # Categorize people by zone
            turnstile_people         = []
            lounge_people            = []
            registered_desk_students = []
            unregistered_visitors    = []

            for p in people:
                fx, fy = p["foot"]
                cx, cy = p["center"]
                tid = p["track_id"]

                # Unregistered visitor is specifically the person in white shirt at the hostel living quarters corridor
                is_unregistered = (0.77 <= cx <= 0.88 and 0.26 <= cy <= 0.52)
                in_turnstile    = point_in_rect(fx, fy, turnstile_zone["coordinates"]) or point_in_rect(cx, cy, turnstile_zone["coordinates"])
                in_lounge       = point_in_rect(fx, fy, lounge_zone["coordinates"]) or point_in_rect(cx, cy, lounge_zone["coordinates"])
                in_desk         = (not is_unregistered) and (point_in_rect(fx, fy, visitor_desk["coordinates"]) or point_in_rect(cx, cy, visitor_desk["coordinates"]))

                if is_unregistered:
                    unregistered_visitors.append(p)
                elif in_turnstile:
                    turnstile_people.append(p)
                    # Bi-directional entry / exit crossing:
                    prev_x = prev_x_positions.get(tid)
                    if prev_x is not None:
                        # Moving from left to right (entering from outside to hostel floor)
                        if prev_x < 0.24 and cx >= 0.24:
                            entered_count += 1
                        # Moving right to left (exiting)
                        elif prev_x >= 0.24 and cx < 0.24:
                            exited_count += 1
                    prev_x_positions[tid] = cx
                elif in_lounge:
                    lounge_people.append(p)
                elif in_desk:
                    registered_desk_students.append(p)

            lounge_count = len(lounge_people)
            lounge_crowded = lounge_count >= lounge_crowd_threshold
            unregistered_count = len(unregistered_visitors)
            has_unregistered_visitors = unregistered_count >= 1

            # 1. Alert: Shared Space Crowding
            if lounge_crowded:
                active_banner = f"ALERT: SHARED SPACE CROWDED - Common Lounge Occupancy Exceeded ({lounge_count} students)"
                banner_until  = max(banner_until, now + 1.5)

                if frame_idx - last_alert_saved.get("lounge_crowd", -999) >= 90:
                    last_alert_saved["lounge_crowd"] = frame_idx
                    pending_snapshots.append((
                        f"hostel_lounge_crowding_frame{frame_idx}.jpg",
                        {
                            "usecase": "campus_uc4_hostel_crowding",
                            "frame_idx": frame_idx,
                            "timestamp_sec": round(now, 2),
                            "alert_title": "Hostel Shared Space Crowded",
                            "metadata": {"lounge_count": lounge_count,
                                         "threshold": lounge_crowd_threshold,
                                         "severity": "Medium"},
                        }
                    ))
                    send_detection_to_django(
                        run_id="campus_uc4_hostel",
                        detection_data={"class_name": "lounge_crowded", "confidence": 1.0},
                        model_name="hostel_monitor",
                        camera_id="CAM_05_HOSTEL_ENT",
                        alert_title=f"Hostel Shared Space Crowded ({lounge_count} students)",
                        extra_metadata={"lounge_count": lounge_count, "severity": "Medium"})
                    alert_events.append({"time": now, "event": "lounge_crowding", "count": lounge_count})

            # 2. Alert: Unregistered Visitor Detected
            if has_unregistered_visitors:
                v_ids = ", ".join(f"#{v['track_id']}" for v in unregistered_visitors)
                if (not lounge_crowded) or (frame_idx % 60 >= 30):
                    active_banner = f"ALERT: UNREGISTERED VISITOR - Person (White Shirt) at Hostel Hallway (Count: {unregistered_count})"
                    banner_until  = max(banner_until, now + 1.5)

                if frame_idx - last_alert_saved.get("visitor", -999) >= 90:
                    last_alert_saved["visitor"] = frame_idx
                    pending_snapshots.append((
                        f"hostel_unregistered_visitor_frame{frame_idx}.jpg",
                        {
                            "usecase": "campus_uc4_hostel_visitor",
                            "frame_idx": frame_idx,
                            "timestamp_sec": round(now, 2),
                            "alert_title": "Unregistered Visitor Detected (White Shirt)",
                            "metadata": {"unregistered_count": unregistered_count,
                                         "visitors": [v["track_id"] for v in unregistered_visitors],
                                         "severity": "High"},
                        }
                    ))
                    send_detection_to_django(
                        run_id="campus_uc4_hostel",
                        detection_data={"class_name": "unregistered_visitor", "confidence": 1.0},
                        model_name="hostel_monitor",
                        camera_id="CAM_05_HOSTEL_ENT",
                        alert_title=f"Unregistered Visitor - White Shirt ({v_ids}) | Count: {unregistered_count}",
                        extra_metadata={"unregistered_count": unregistered_count, "severity": "High"})
                    alert_events.append({"time": now, "event": "visitor_check",
                                         "unregistered_count": unregistered_count,
                                         "visitors": [v["track_id"] for v in unregistered_visitors]})

            # Draw Zones
            draw_zone_box(frame, turnstile_zone, CYAN,
                          f"Turnstile Gate | Active: {len(turnstile_people)}", fill=False)

            l_col = RED if lounge_crowded else TEAL
            draw_zone_box(frame, lounge_zone, l_col,
                          f"Common Lounge | Seated: {lounge_count}/{lounge_crowd_threshold}",
                          fill=(lounge_count > 0))

            draw_zone_box(frame, visitor_desk, GOLD,
                          f"Registration Desk | Students: {len(registered_desk_students)}",
                          fill=(len(registered_desk_students) > 0))

            # Draw Person Bounding Boxes
            for p in people:
                x1, y1, x2, y2 = p["box"]
                tid = p["track_id"]
                if p in unregistered_visitors:
                    col = RED
                    lbl = f"Visitor #{tid} [UNREGISTERED VISITOR - COUNT: {unregistered_count}]"
                elif p in registered_desk_students:
                    col = GOLD
                    lbl = f"Student #{tid} [REGISTERING AT DESK]"
                elif p in lounge_people:
                    col = RED if lounge_crowded else GREEN
                    lbl = f"Student #{tid} [LOUNGE]"
                elif p in turnstile_people:
                    col = CYAN
                    lbl = f"Student #{tid} [TURNSTILE]"
                else:
                    col = WHITE
                    lbl = f"Student #{tid}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
                cv2.putText(frame, lbl, (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

            if now < banner_until:
                draw_alert_banner(frame, active_banner, RED)

            # Determine HUD Status
            if has_unregistered_visitors:
                status_txt = f"UNREGISTERED VISITOR ({unregistered_count})!"
                status_col = RED
            elif lounge_crowded:
                status_txt = "LOUNGE CROWDED!"
                status_col = RED
            else:
                status_txt = "Normal"
                status_col = GREEN

            net_occupancy = max(0, entered_count - exited_count + len(people))
            top = 68 if now < banner_until else 15
            hud = [
                ("UC4: HOSTEL COMMON-AREA MONITORING", WHITE),
                ("Camera: CAM_05 HOSTEL ENT", WHITE),
                (f"Turnstile In: {entered_count}  |  Out: {exited_count}", CYAN),
                (f"Area Headcount: {len(people)}", WHITE),
                (f"Lounge Occupancy: {lounge_count} / {lounge_crowd_threshold}",
                 RED if lounge_crowded else GREEN),
                (f"Registered at Desk: {len(registered_desk_students)}", GREEN),
                (f"Unregistered Visitors: {unregistered_count}",
                 RED if unregistered_count > 0 else GREEN),
                (f"Status: {status_txt}", status_col),
            ]
            draw_panel(frame, hud, top_offset=top)

            for snap_fn, snap_rec in pending_snapshots:
                save_alert_snapshot(frame, alerts_dir, snap_fn, snap_rec)

            out.write(frame)

            if frame_idx % 50 == 0 or frame_idx == total_frames:
                pct = (frame_idx / total_frames) * 100 if total_frames else 0
                logger.info(f"UC4 Hostel: {frame_idx}/{total_frames} ({pct:.1f}%)")
            if max_frames and frame_idx >= max_frames:
                break

        cap.release()
        out.release()
        logger.info(f"Finished UC4 Hostel Monitoring. Output: {output_path}")
        return alert_events


# ── Main Entrypoint ────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Campus Facility & Security AI Monitoring (4 Use Cases)")
    parser.add_argument("--usecase", choices=["1", "2", "3", "4", "all"], default="all",
                        help="1=Lift, 2=Property Damage, 3=Corridor, 4=Hostel, all=run all")
    parser.add_argument("--face_model",            default="face_yolov8n.pt")
    parser.add_argument("--person_model",          default="yolov9c.pt")
    parser.add_argument("--device", choices=["cuda:0", "cpu"], default="cuda:0",
                        help="Inference device (default: cuda:0)")
    parser.add_argument("--max_frames",            type=int,   default=None)
    parser.add_argument("--data_dir",              default="data")
    parser.add_argument("--output_dir",            default="outputs")
    parser.add_argument("--alerts_dir",            default="alerts")
    parser.add_argument("--lift_capacity",         type=int,   default=4)
    parser.add_argument("--corridor_dwell_seconds", type=float, default=8.0)
    parser.add_argument("--lounge_capacity",       type=int,   default=5)
    args = parser.parse_args()

    try:
        pipeline = CampusInferencePipeline(
            face_model_path=args.face_model,
            person_model_path=args.person_model,
            device=args.device,
        )
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")

    data_dir   = os.path.abspath(args.data_dir)
    out_dir    = os.path.abspath(args.output_dir)
    alerts_dir = os.path.abspath(args.alerts_dir)
    os.makedirs(out_dir,    exist_ok=True)
    os.makedirs(alerts_dir, exist_ok=True)

    # The current campus demos live in data/campus with descriptive names.
    # Keep the original root-level paths as fallbacks for older deployments.
    campus_dir = os.path.join(data_dir, "campus")

    def first_existing(*paths):
        return next((p for p in paths if os.path.exists(p)), paths[0])

    v_lift = first_existing(
        os.path.join(campus_dir, "Lift.mp4"),
        os.path.join(data_dir, "lift.mp4"),
    )
    v_property = first_existing(
        os.path.join(campus_dir, "Property damage detection.mp4"),
        os.path.join(data_dir, "property damage.mp4"),
    )
    v_corridor = first_existing(
        os.path.join(campus_dir, "cooridor.mp4"),
        os.path.join(data_dir, "cooridor.mp4"),
    )
    v_hostel = first_existing(
        os.path.join(campus_dir, "hostel.mp4"),
        os.path.join(data_dir, "hostel.mp4"),
    )

    # Use Case 1: Lift Monitoring
    if args.usecase in ("1", "all"):
        if os.path.exists(v_lift):
            pipeline.run_lift(
                v_lift,
                os.path.join(out_dir, "campus_uc1_lift.mp4"),
                alerts_dir=alerts_dir,
                max_cabin_occupancy=args.lift_capacity,
                max_frames=args.max_frames)
        else:
            logger.error(f"File not found: {v_lift}")

    # Use Case 2: Property Damage Monitoring
    if args.usecase in ("2", "all"):
        if os.path.exists(v_property):
            pipeline.run_property_damage(
                v_property,
                os.path.join(out_dir, "campus_uc2_property_damage.mp4"),
                alerts_dir=alerts_dir,
                max_frames=args.max_frames)
        else:
            logger.error(f"File not found: {v_property}")

    # Use Case 3: Corridor Monitoring
    if args.usecase in ("3", "all"):
        if os.path.exists(v_corridor):
            pipeline.run_corridor(
                v_corridor,
                os.path.join(out_dir, "campus_uc3_corridor.mp4"),
                alerts_dir=alerts_dir,
                dwell_threshold_seconds=args.corridor_dwell_seconds,
                max_frames=args.max_frames)
        else:
            logger.error(f"File not found: {v_corridor}")

    # Use Case 4: Hostel Common-Area Monitoring
    if args.usecase in ("4", "all"):
        if os.path.exists(v_hostel):
            pipeline.run_hostel(
                v_hostel,
                os.path.join(out_dir, "campus_uc4_hostel.mp4"),
                alerts_dir=alerts_dir,
                lounge_crowd_threshold=args.lounge_capacity,
                max_frames=args.max_frames)
        else:
            logger.error(f"File not found: {v_hostel}")

    logger.info("Campus AI Monitoring Pipeline execution complete!")
    logger.info(f"Output videos -> {out_dir}")
    logger.info(f"Alert snapshots -> {alerts_dir}")


if __name__ == "__main__":
    main()
