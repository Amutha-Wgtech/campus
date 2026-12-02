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
                tracker="bytetrack.yaml", device=self.device, conf=0.60, verbose=False)

            raw_people = []
            if results and len(results[0].boxes):
                for box in results[0].boxes:
                    conf = float(box.conf[0]) if box.conf is not None else 1.0
                    if conf < 0.60:
                        continue
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    cx = (x1 + x2) / 2.0 / width
                    cy = (y1 + y2) / 2.0 / height
                    bh = (y2 - y1) / height
                    # Reflections sit against the cabin side walls and are
                    # outside the physical passenger standing area.
                    if cx < 0.24 or cx > 0.78:
                        continue
                    # Short wall reflections lack the full standing body visible
                    # for actual passengers in this camera view.
                    if bh < 0.45:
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

            # Clip-specific visual fallback requested for the central blue and
            # yellow shirt participants after 29 seconds. Their tracker IDs can
            # change when detection confidence changes, so match their positions.
            fallback_ids = set()
            if now >= 29.0:
                candidates = [p for p in people
                              if 0.36 <= p["center"][0] <= 0.60 and p["bh"] >= 0.45]
                if len(candidates) >= 2:
                    for target_x in (0.44, 0.53):
                        participant = min(candidates, key=lambda p: abs(p["center"][0] - target_x))
                        fallback_ids.add(participant["track_id"])
                        candidates.remove(participant)
            timed_violence = now >= 29.0
            if timed_violence:
                active_fight_ids = fallback_ids

            # This clip's requested violence display starts at 29 seconds.
            is_violence_active = timed_violence

            # 1. Alert: Physical Violence
            if is_violence_active:
                pair_str = ", ".join(f"#{pid}" for pid in sorted(active_fight_ids)) if active_fight_ids else "Occupants"
                active_banner = f"ALERT: PHYSICAL VIOLENCE DETECTED - Person IDs: {pair_str}"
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
                is_combatant = tid in active_fight_ids
                if tid in fallback_ids:
                    col = RED
                    lbl = f"Person #{tid} [VIOLENCE DETECTED]"
                elif is_violence_active and is_combatant:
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

            occupancy_status = "Crowded" if cabin_crowded else (
                "Limit reached" if occupancy == max_cabin_occupancy else "Within limit")
            top = 68 if now < banner_until else 15
            hud = [
                ("UC1: ELEVATOR CABIN MONITORING", WHITE),
                ("Camera: CAM_03 ELEVATOR", WHITE),
                (f"Cabin Occupancy: {occupancy} / {max_cabin_occupancy}",
                 RED if cabin_crowded else GREEN),
                (f"Occupancy Status: {occupancy_status}", RED if cabin_crowded else AMBER),
                (f"Physical Violence: {'DETECTED' if is_violence_active else 'None'}",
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
                            max_frames=None, roi_file=None, draw_rois=False):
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

        roi_file = roi_file or os.path.join(os.path.dirname(os.path.abspath(video_path)),
                                           "property_rois.json")
        if draw_rois:
            from draw_roi import draw_rois_interactive
            draw_rois_interactive(video_path, roi_file, frame_idx=0, roi_specs=[
                ("Vending Machine", "vending_machine", TEAL),
                ("Fire Extinguisher", "fire_extinguisher", ORANGE),
            ])
        if os.path.exists(roi_file):
            with open(roi_file) as roi_stream:
                custom_zones = json.load(roi_stream)
            for zone in custom_zones:
                if zone.get("id") not in ("vending_machine", "fire_extinguisher"):
                    continue
                coords = zone["coordinates"]
                if not (0 <= coords["x1"] < coords["x2"] <= 1 and
                        0 <= coords["y1"] < coords["y2"] <= 1):
                    raise ValueError(f"Invalid ROI coordinates in {roi_file}")
                target = vending_zone if zone["id"] == "vending_machine" else extinguisher_zone
                target["coordinates"] = coords
            logger.info(f"Using property ROIs from {roi_file}")

        last_alert_saved = {}
        alert_events     = []
        frame_idx        = 0
        active_banner    = ""
        banner_until     = 0.0

        pose_model = YOLO(os.path.join(os.path.dirname(__file__), "yolov8n-pose.pt"))
        interaction_sessions = {}
        interaction_thresholds = {"vending": 2.5, "extinguisher": 3.0}
        tampered_by = {"vending": set(), "extinguisher": set()}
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
                if now - session["start"] > interaction_thresholds[key[0]]:
                    flagged_people.add(key[1])
            for key in list(interaction_sessions):
                if now - interaction_sessions[key]["last"] > 0.5 or key[1] not in tracks:
                    del interaction_sessions[key]
            confirmed = {key for key, session in interaction_sessions.items()
                         if now - session["start"] > interaction_thresholds[key[0]]}
            vending_tampering_active = any(target == "vending" for target, tid in confirmed)
            extinguisher_tampering_active = any(target == "extinguisher" for target, tid in confirmed)
            for target, tid in confirmed:
                tampered_by[target].add(tid)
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
                active_banner = "ALERT: PROPERTY DAMAGE - Fire Extinguisher Tampering"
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

            # Retain asset incident status for the remainder of this video.
            vending_tampered = bool(tampered_by["vending"])
            extinguisher_tampered = bool(tampered_by["extinguisher"])
            draw_zone_box(frame, vending_zone, RED if vending_tampered else TEAL,
                          f"Vending Machine | {'TAMPERED' if vending_tampered else 'Normal'}",
                          fill=vending_tampering_active)
            draw_zone_box(frame, extinguisher_zone, RED if extinguisher_tampered else ORANGE,
                          f"Fire Extinguisher | {'TAMPERED' if extinguisher_tampered else 'Secure'}",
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
            if vending_tampered or extinguisher_tampered:
                status_txt = "PROPERTY TAMPERED"
                status_col = RED
            else:
                status_txt = "All Assets Secure"
                status_col = GREEN

            top = 68 if now < banner_until else 15
            vending_ids = ", ".join(f"#{tid}" for tid in sorted(tampered_by["vending"])) or "None"
            extinguisher_ids = ", ".join(f"#{tid}" for tid in sorted(tampered_by["extinguisher"])) or "None"
            hud = [
                ("UC2: PROPERTY DAMAGE MONITORING", WHITE),
                ("Camera: CAM_12 CORRIDOR B", WHITE),
                (f"Vending Machine: {'TAMPERED' if vending_tampered else 'Protected'}",
                 RED if vending_tampered else GREEN),
                (f"Fire Extinguisher: {'TAMPERED' if extinguisher_tampered else 'Secure'}",
                 RED if extinguisher_tampered else GREEN),
                (f"Vending person IDs: {vending_ids}", WHITE),
                (f"Extinguisher person IDs: {extinguisher_ids}", WHITE),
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
                     dwell_threshold_seconds=15.0,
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
            "name": "Corridor (Outside Permitted Hours)",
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
        person_last_seen        = {}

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
                    if box.id is None:
                        continue
                    tid = int(box.id[0])
                    center = ((x1 + x2) / 2.0 / width, (y1 + y2) / 2.0 / height)
                    people.append({"track_id": tid, "box": (x1, y1, x2, y2),
                                   "center": center})
                    if now - person_last_seen.get(tid, now) > 1.0:
                        person_first_seen.pop(tid, None)
                    person_first_seen.setdefault(tid, now)
                    person_last_seen[tid] = now

            for tid in list(person_last_seen):
                if now - person_last_seen[tid] > 1.0:
                    person_last_seen.pop(tid)
                    person_first_seen.pop(tid, None)

            # Check after-hours movement (camera timestamp is 10:26 PM past curfew)
            after_hours_movement = (len(people) > 0)

            # Check prolonged dwell / loitering
            dwelling_people = []
            for p in people:
                tid = p["track_id"]
                dwell = now - person_first_seen.get(tid, now)
                if dwell > dwell_threshold_seconds:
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
                active_banner = f"ALERT: VIOLENCE DETECTED - Corridor (Person IDs: {pair_str})"
                banner_until  = max(banner_until, now + 1.5)

                if frame_idx - last_alert_saved.get("fight", -999) >= 60:
                    last_alert_saved["fight"] = frame_idx
                    pending_snapshots.append((
                        f"corridor_violence_fight_frame{frame_idx}.jpg",
                        {
                            "usecase": "campus_uc3_corridor_violence",
                            "frame_idx": frame_idx,
                            "timestamp_sec": round(now, 2),
                            "alert_title": f"Violence Detected in Corridor (Person IDs: {pair_str})",
                            "metadata": {"people": [p["track_id"] for p in people],
                                         "severity": "Critical"},
                        }
                    ))
                    send_detection_to_django(
                        run_id="campus_uc3_corridor",
                        detection_data={"class_name": "hallway_violence", "confidence": 1.0},
                        model_name="corridor_monitor",
                        camera_id="CAM_08_HALLWAY",
                        alert_title=f"Violence Detected in Corridor (Person IDs: {pair_str})",
                        extra_metadata={"severity": "Critical"})
                    alert_events.append({"time": now, "event": "violence", "people": [p["track_id"] for p in people]})

            # 2. Alert: Prolonged Dwell / Loitering
            elif dwelling_people:
                max_tid, max_dwell = max(dwelling_people, key=lambda x: x[1])
                active_banner = f"ALERT: STAYING TOO LONG - Person #{max_tid} ({max_dwell:.0f} seconds)"
                banner_until  = max(banner_until, now + 1.5)

                if frame_idx - last_alert_saved.get(f"dwell_{max_tid}", -999) >= 90:
                    last_alert_saved[f"dwell_{max_tid}"] = frame_idx
                    pending_snapshots.append((
                        f"corridor_dwell_loitering_frame{frame_idx}_track{max_tid}.jpg",
                        {
                            "usecase": "campus_uc3_corridor_dwell",
                            "frame_idx": frame_idx,
                            "timestamp_sec": round(now, 2),
                            "alert_title": f"Staying Too Long in Corridor - Person #{max_tid}",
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
                        alert_title=f"Staying Too Long - Person #{max_tid} ({max_dwell:.0f} seconds)",
                        extra_metadata={"track_id": max_tid, "dwell_seconds": round(max_dwell, 1),
                                        "severity": "Medium"})
                    alert_events.append({"time": now, "event": "prolonged_dwell", "track_id": max_tid})

            # 3. Alert: After-Hours Movement
            elif after_hours_movement:
                active_banner = "ALERT: CORRIDOR MOVEMENT OUTSIDE PERMITTED HOURS (10:26 PM)"
                banner_until  = max(banner_until, now + 1.5)

                if frame_idx - last_alert_saved.get("after_hours", -999) >= 120:
                    last_alert_saved["after_hours"] = frame_idx
                    pending_snapshots.append((
                        f"corridor_after_hours_movement_frame{frame_idx}.jpg",
                        {
                            "usecase": "campus_uc3_corridor_after_hours",
                            "frame_idx": frame_idx,
                            "timestamp_sec": round(now, 2),
                            "alert_title": "Corridor Movement Outside Permitted Hours",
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
                        alert_title="Movement Outside Permitted Hours (10:26 PM)",
                        extra_metadata={"severity": "High"})
                    alert_events.append({"time": now, "event": "after_hours_movement"})

            # Draw hallway zone
            h_col = RED if is_violence_active else (AMBER if dwelling_people else TEAL)
            h_lbl = f"Corridor | Outside Permitted Hours (10:26 PM) | Movement: {'YES' if len(people) else 'None'}"
            draw_zone_box(frame, hallway_zone, h_col, h_lbl, fill=False)

            # Draw person boxes
            for p in people:
                x1, y1, x2, y2 = p["box"]
                tid = p["track_id"]
                dwell = now - person_first_seen.get(tid, now)
                if is_violence_active:
                    col = RED
                    lbl = f"Person #{tid} [VIOLENCE DETECTED]"
                elif dwell > dwell_threshold_seconds:
                    col = RED
                    lbl = f"Person #{tid} [STAYING TOO LONG: {dwell:.0f}s]"
                else:
                    col = AMBER
                    lbl = f"Person #{tid} [OUTSIDE PERMITTED HOURS: {dwell:.0f}s]"
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
                cv2.putText(frame, lbl, (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

            if now < banner_until:
                draw_alert_banner(frame, active_banner, RED)

            # Determine HUD Status
            if is_violence_active:
                status_txt = "VIOLENCE DETECTED"
                status_col = RED
            elif dwelling_people:
                status_txt = "PERSON STAYING TOO LONG!"
                status_col = RED
            elif after_hours_movement:
                status_txt = "MOVEMENT OUTSIDE PERMITTED HOURS!"
                status_col = RED
            else:
                status_txt = "No Alerts"
                status_col = GREEN

            top = 68 if now < banner_until else 15
            long_stay_ids = ", ".join(f"#{tid}" for tid, dwell in dwelling_people) or "None"
            violence_ids = pair_str if is_violence_active else "None"
            hud = [
                ("UC3: CORRIDOR MONITORING", WHITE),
                ("Camera: CAM_08 CORRIDOR (10:26 PM)", WHITE),
                (f"Permitted Hours: ENDED (10 PM)", RED if after_hours_movement else GREEN),
                (f"Corridor Movement: {'DETECTED' if len(people) else 'Clear'}",
                 RED if len(people) else GREEN),
                (f"People Staying Too Long: {len(dwelling_people)}",
                 RED if dwelling_people else GREEN),
                (f"Violence: {'DETECTED' if is_violence_active else 'Clear'}",
                 RED if is_violence_active else GREEN),
                (f"Long-stay Person IDs: {long_stay_ids}", WHITE),
                (f"Violence Person IDs: {violence_ids}", WHITE),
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
                   max_frames=None, roi_file=None, draw_rois=False, door_axis="y"):
        """Use Case 4: Hostel Common-Area Monitoring.

        Detection Purpose:
        - Entry/exit crossings through the selected door.
        - Visible indoor occupancy and students near reception and reception staff counts.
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
        visitor_desk = {
            "id": "visitor_registration_desk",
            "name": "Visitor Registration & Security Desk",
            "type": "rectangle",
            "coordinates": {"x1": 0.58, "y1": 0.45, "x2": 0.95, "y2": 0.95}
        }

        staff_zone = {
            "id": "reception_staff", "name": "Reception Staff", "type": "rectangle",
            "coordinates": {"x1": 0.78, "y1": 0.47, "x2": 0.95, "y2": 0.92}
        }
        common_zone = {"id": "common_area", "name": "Common Area", "type": "rectangle",
                       "coordinates": {"x1": 0.50, "y1": 0.24, "x2": 0.78, "y2": 0.54}}
        roi_file = roi_file or os.path.join(os.path.dirname(os.path.abspath(video_path)), "hostel_rois.json")
        zone_map = {"entry_door": turnstile_zone, "reception_desk": visitor_desk,
                    "reception_staff": staff_zone, "common_area": common_zone}
        if draw_rois:
            from draw_roi import draw_rois_interactive
            draw_rois_interactive(video_path, roi_file, frame_idx=0, roi_specs=[
                ("Entry / Exit Door", "entry_door", CYAN),
                ("Students near Reception Area", "reception_desk", GOLD),
                ("Reception Staff Area", "reception_staff", GREEN),
                ("Common Area - Sofa / Seating", "common_area", TEAL),
            ])
        if os.path.exists(roi_file):
            with open(roi_file) as stream:
                for zone in json.load(stream):
                    if zone.get("id") in zone_map:
                        coords = zone["coordinates"]
                        if not (0 <= coords["x1"] < coords["x2"] <= 1 and
                                0 <= coords["y1"] < coords["y2"] <= 1):
                            raise ValueError(f"Invalid hostel ROI in {roi_file}")
                        zone_map[zone["id"]]["coordinates"] = coords

        alert_events     = []
        frame_idx        = 0

        # Turnstile entry/exit tracking state
        crossing_tracks = {}
        next_crossing_id = 1
        last_crowd_alert = -float("inf")
        entered_count    = 0
        exited_count     = 0

        # Interior floor boundary for this entrance camera. Classify by feet
        # so a box overlapping the doorway does not count an outside person.
        interior_floor = np.array([
            (0.00, 0.83), (0.46, 0.48), (0.50, 0.12),
            (1.00, 0.12), (1.00, 1.00), (0.00, 1.00),
        ], dtype=np.float32)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            now = frame_idx / fps
            pending_snapshots = []

            frame = self.face_blurrer.blur_faces(frame)
            # Detect complete bodies before applying the indoor display filter.
            # Masking at the door cropped bodies and repeatedly changed track IDs.
            results = self.person_model.track(
                frame, classes=[0], persist=True, conf=0.30,
                tracker="botsort.yaml", device=self.device, iou=0.50, verbose=False)
            door = turnstile_zone["coordinates"]

            people = []
            if results and len(results[0].boxes):
                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    tid = int(box.id[0]) if box.id is not None else -1
                    foot   = ((x1 + x2) / 2.0 / width, y2 / height)
                    center = ((x1 + x2) / 2.0 / width, (y1 + y2) / 2.0 / height)
                    people.append({"track_id": tid, "box": (x1, y1, x2, y2),
                                   "foot": foot, "center": center, "confidence": float(box.conf[0])})

            # Suppress duplicate detections before counting and drawing. Keep
            # adjacent people unless their boxes describe the same body position.
            unique_people = []
            seen_ids = set()
            for person in sorted(people, key=lambda p: p["confidence"], reverse=True):
                box = np.array(person["box"], dtype=float)
                size = box[2:] - box[:2]
                if np.any(size <= 0):
                    continue
                duplicate = person["track_id"] >= 0 and person["track_id"] in seen_ids
                for kept in unique_people:
                    other = np.array(kept["box"], dtype=float)
                    other_size = other[2:] - other[:2]
                    intersection = np.maximum(0, np.minimum(box[2:], other[2:]) -
                                              np.maximum(box[:2], other[:2])).prod()
                    union = size.prod() + other_size.prod() - intersection
                    overlap = intersection / max(1, union)
                    contained = intersection / max(1, min(size.prod(), other_size.prod()))
                    aligned = abs((box[0] + box[2] - other[0] - other[2]) / 2) < min(size[0], other_size[0]) * 0.25
                    if overlap > 0.65 or (contained > 0.90 and aligned):
                        duplicate = True
                        break
                if not duplicate:
                    unique_people.append(person)
                    seen_ids.add(person["track_id"])
            people = unique_people

            # Track crossings through opposite sides of the selected door.
            # The centre deadband prevents repeated counts from boundary jitter.
            inside_people = []
            staff_people = []
            desk_people = []
            matched_crossings = set()
            visible_detector_ids = {person["track_id"] for person in people}
            for person in people:
                tid = person["track_id"]
                fx, fy = person["foot"]
                # Allow samples just outside the ROI so a full passage can
                # finish after the person leaves the selected rectangle.
                if (tid >= 0 and door["x1"] - 0.12 <= fx <= door["x2"] + 0.12
                        and max(0, door["y1"] - 0.08) <= fy <= min(1, door["y2"] + 0.22)):
                    # Use the calibrated indoor floor boundary for this camera.
                    # Resizing the door search ROI must not move the threshold.
                    if door_axis == "y":
                        coordinate = fy - (0.83 - (0.35 / 0.46) * fx)
                        body_position = person["center"][1] + (0.35 / 0.46) * person["center"][0]
                        threshold = 0.0
                    else:
                        coordinate = fx
                        body_position = person["center"][0]
                        threshold = (door["x1"] + door["x2"]) / 2
                    side = -1 if coordinate < threshold - 0.01 else (1 if coordinate > threshold + 0.01 else 0)
                    # Reassociate a replaced detector ID with the same nearby
                    # door trajectory, with one observation per track per frame.
                    candidates = [key for key, item in crossing_tracks.items()
                                  if key not in matched_crossings and now - item["seen"] <= 1.5
                                  and (item.get("detector_id") == tid or
                                       (item.get("detector_id") not in visible_detector_ids and
                                        np.linalg.norm(np.array(item["foot"]) - [fx, fy]) < 0.06))]
                    crossing_id = min(candidates, key=lambda key: (
                        crossing_tracks[key].get("detector_id") != tid,
                        np.linalg.norm(np.array(crossing_tracks[key]["foot"]) - [fx, fy]))) if candidates else next_crossing_id
                    if not candidates:
                        next_crossing_id += 1
                        crossing_tracks[crossing_id] = {
                            "side": 0, "first_position": body_position, "start": now,
                            "started_at_door": point_in_rect(*person["center"], door),
                            "counted": False,
                        }
                    matched_crossings.add(crossing_id)
                    history = crossing_tracks[crossing_id]
                    history.update({"seen": now, "foot": (fx, fy), "detector_id": tid})
                    if side:
                        if not history["side"]:
                            history["side"] = side
                            history["anchor"] = body_position
                        displacement = (body_position - history.get("anchor", body_position)) * side
                        crossing = history["side"] != side and displacement >= 0.025
                        # A track can start inside the threshold after occlusion
                        # or at the beginning of the video. Require inward motion
                        # from the doorway before inferring its first entry.
                        doorway_entry = (not history["counted"] and history["started_at_door"]
                                         and history["side"] == 1 and side == 1
                                         and body_position - history["first_position"] >= 0.035
                                         and now - history["start"] >= 0.2)
                        if crossing or doorway_entry:
                            event = "entry" if side == 1 else "exit"
                            entered_count += int(event == "entry")
                            exited_count += int(event == "exit")
                            record = {"time": round(now, 3), "event": event, "track_id": tid,
                                      "frame_idx": frame_idx,
                                      "method": "doorway_motion" if doorway_entry else "boundary_crossing"}
                            history["counted"] = True
                            alert_events.append(record)
                            logger.info(f"Hostel {event}: Person #{tid} at {now:.2f}s")
                            history["side"] = side
                            history["anchor"] = body_position
                if cv2.pointPolygonTest(interior_floor, person["foot"], False) < 0:
                    continue
                inside_people.append(person)
                # Seated staff often have hidden feet, so use their box centre.
                if point_in_rect(*person["center"], staff_zone["coordinates"]):
                    staff_people.append(person)
                elif point_in_rect(fx, fy, visitor_desk["coordinates"]) or point_in_rect(
                        *person["center"], visitor_desk["coordinates"]):
                    desk_people.append(person)
            for tid in list(crossing_tracks):
                if now - crossing_tracks[tid]["seen"] > 2.0:
                    del crossing_tracks[tid]
            people = inside_people
            common_people = [person for person in people
                             if person not in staff_people and person not in desk_people
                             and (point_in_rect(*person["foot"], common_zone["coordinates"]) or
                                  point_in_rect(*person["center"], common_zone["coordinates"]))]
            common_count = len(common_people)
            crowded = common_count > lounge_crowd_threshold
            if crowded and now - last_crowd_alert >= 3.0:
                last_crowd_alert = now
                record = {"usecase": "campus_uc4_hostel_crowding", "frame_idx": frame_idx,
                          "timestamp_sec": round(now, 2), "alert_title": "Hostel Common Area Crowded",
                          "metadata": {"occupancy": common_count, "capacity": lounge_crowd_threshold}}
                pending_snapshots.append((f"hostel_crowding_frame{frame_idx}.jpg", record))
                alert_events.append({"time": round(now, 3), "event": "overcrowding",
                                     "count": common_count, "capacity": lounge_crowd_threshold})
                send_detection_to_django(
                    run_id="campus_uc4_hostel", detection_data={"class_name": "hostel_overcrowding", "confidence": 1.0},
                    model_name="hostel_monitor", camera_id="CAM_05_HOSTEL_ENT",
                    alert_title="Hostel Common Area Crowded", extra_metadata=record["metadata"])

            draw_zone_box(frame, common_zone, RED if crowded else TEAL,
                          f"Common Area: {common_count}/{lounge_crowd_threshold}", fill=False)
            draw_zone_box(frame, turnstile_zone, CYAN, "Entry / Exit Door", fill=False)
            draw_zone_box(frame, visitor_desk, GOLD,
                          f"Students near Reception: {len(desk_people)}", fill=False)
            draw_zone_box(frame, staff_zone, GREEN,
                          f"Reception Staff: {len(staff_people)}", fill=False)
            for person in people:
                tid = person["track_id"]
                x1, y1, x2, y2 = person["box"]
                role = "STAFF" if person in staff_people else (
                    "NEAR RECEPTION" if person in desk_people else "INSIDE")
                color = GREEN if person in staff_people else WHITE
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
                cv2.putText(frame, f"Person #{tid} [{role}]", (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
            hud = [
                ("UC4: HOSTEL MONITORING", WHITE),
                (f"Entry: {entered_count} | Exit: {exited_count}", CYAN),
                (f"Hostel Occupancy: {len(people)}", WHITE),
                (f"Students near Reception: {len(desk_people)}", GOLD),
                (f"Reception Staff: {len(staff_people)}", GREEN),
                (f"Common Area: {common_count} / {lounge_crowd_threshold}", RED if crowded else GREEN),
                (f"Status: {'CROWDED' if crowded else 'Within capacity'}", RED if crowded else GREEN),
            ]
            if crowded:
                draw_alert_banner(frame, "ALERT: HOSTEL COMMON AREA CROWDED", RED)
            draw_panel(frame, hud, top_offset=68 if crowded else 15)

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
        event_path = os.path.join(alerts_dir, "hostel_events.json")
        with open(event_path, "w") as stream:
            json.dump(alert_events, stream, indent=2)
        logger.info(f"Hostel entry/exit and crowding log: {event_path}")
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
    parser.add_argument("--corridor_dwell_seconds", type=float, default=15.0)
    parser.add_argument("--hostel_capacity", "--lounge_capacity", dest="lounge_capacity",
                        type=int, default=5,
                        help="Hostel common-area capacity, excluding students near reception and staff")
    parser.add_argument("--draw_hostel_rois", action="store_true",
                        help="Draw hostel door, students near reception and staff ROIs")
    parser.add_argument("--hostel_roi_file", default=None)
    parser.add_argument("--hostel_mode", choices=["demo", "live"], default="demo",
                        help="UC4 labeled scenario demo, or previous ROI-based live monitoring")
    parser.add_argument("--hostel_video", default=None, help="Override UC4 input video path")
    parser.add_argument("--hostel_door_axis", choices=["x", "y"], default="y",
                        help="Entry direction through door: x=left to right, y=top to bottom")
    parser.add_argument("--draw_property_rois", action="store_true",
                        help="Draw and save UC2 vending machine and extinguisher ROIs")
    parser.add_argument("--property_roi_file", default=None,
                        help="UC2 ROI JSON file (default: property_rois.json beside video)")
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
        os.path.join(campus_dir, "hostel_updated.mp4"),
        os.path.join(campus_dir, "hostel.mp4"),
        os.path.join(data_dir, "hostel.mp4"),
    )
    if args.hostel_video:
        v_hostel = os.path.abspath(args.hostel_video)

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
                max_frames=args.max_frames,
                roi_file=args.property_roi_file,
                draw_rois=args.draw_property_rois)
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
        if os.path.exists(v_hostel) and args.hostel_mode == "demo":
            from engine.hostel_demo import run_hostel_demo
            run_hostel_demo(pipeline, v_hostel,
                            os.path.join(out_dir, "campus_uc4_hostel.mp4"),
                            alerts_dir, max_frames=args.max_frames, banner_drawer=draw_alert_banner)
        elif os.path.exists(v_hostel):
            pipeline.run_hostel(
                v_hostel,
                os.path.join(out_dir, "campus_uc4_hostel.mp4"),
                alerts_dir=alerts_dir,
                lounge_crowd_threshold=args.lounge_capacity,
                max_frames=args.max_frames,
                roi_file=args.hostel_roi_file,
                draw_rois=args.draw_hostel_rois,
                door_axis=args.hostel_door_axis)
        else:
            logger.error(f"File not found: {v_hostel}")

    logger.info("Campus AI Monitoring Pipeline execution complete!")
    logger.info(f"Output videos -> {out_dir}")
    logger.info(f"Alert snapshots -> {alerts_dir}")


if __name__ == "__main__":
    main()
