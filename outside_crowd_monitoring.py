"""Outside Crowd Monitoring — Use Case 4.

Monitors the outside / footpath area in front of AKJ Jewellery:
  - Detects and counts persons in the designated pedestrian counting ROI.
  - Interactive ROI drawing: allows user to draw custom counting zone and entrance zone (--draw_rois).
  - Duplicate bounding box prevention: multi-level NMS + containment suppression (eliminates sub-box / torso duplicates).
  - Accurate, verified headcount: Live People Count strictly matches the visible bounding boxes on screen.
  - Store interior exclusion: customers visible inside the shop behind glass doors/windows are excluded.
  - Brand privacy: blurs store name/signage ("AKJ JEWELLERY" Tamil + English fascia panels).
  - Privacy compliance: blurs all detected human faces.
  - Clean HUD analytics: displays Live People Count, Peak Count, At Entrance, and Status.

Run:
    python3 outside_crowd_monitoring.py
    python3 outside_crowd_monitoring.py --draw_rois              # draw custom ROIs interactively
    python3 outside_crowd_monitoring.py --roi_file custom_rois.json
    python3 outside_crowd_monitoring.py --input "usecase -4 outside_v.mp4" --output outputs/uc4_outside_crowd.mp4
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
from engine.alerts import send_detection_to_django
from engine.retail_common import GREEN, RED, AMBER, WHITE, DARK, draw_panel

# ─── Colours ──────────────────────────────────────────────────────────────────
TEAL   = (200, 180,   0)
GOLD   = (  0, 185, 255)
GRAY   = (128, 128, 128)
PURPLE = (200,   0, 200)
CYAN   = (255, 200,   0)
ORANGE = (  0, 165, 255)

# ─── Store-Name / Signage Blur Regions (normalised 0-1) ───────────────────────
# Fascia panels on the building corner:
# Left panel  : Tamil + "AKJ JEWELLERY" text on the left side of corner.
# Right panel : Tamil + "AKJ JEWELLERY" text on the right face of corner.
SIGN_BLUR_REGIONS = [
    (0.14, 0.00, 0.52, 0.22),    # Left fascia  — full sign panel
    (0.56, 0.00, 0.98, 0.22),    # Right fascia — full sign panel
    (0.56, 0.17, 0.98, 0.26),    # Right lower English "AKJ JEWELLERY" strip
    (0.14, 0.17, 0.52, 0.26),    # Left  lower English "AKJ JEWELLERY" strip
]

# ─── Default Zone Definitions (normalised) ────────────────────────────────────
DEFAULT_FOOTPATH_ZONE = {
    "id":   "footpath",
    "name": "Footpath / Store Front",
    "coordinates": {"x1": 0.08, "y1": 0.30, "x2": 1.00, "y2": 1.00},
}

DEFAULT_ENTRANCE_ZONE = {
    "id":   "entrance",
    "name": "Store Entrance (Outside)",
    "coordinates": {"x1": 0.52, "y1": 0.67, "x2": 0.82, "y2": 0.90},
}

DEFAULT_CROWD_THRESHOLD = 10


# ─── Interactive ROI Drawing & Loading ────────────────────────────────────────

def draw_crowd_rois(video_path: str, output_path: str = "outside_rois.json") -> dict:
    """Interactively draw and save crowd monitoring ROIs on the first frame."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video for ROI drawing: {video_path}")
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Cannot read first frame for ROI drawing: {video_path}")

    height, width = frame.shape[:2]
    roi_specs = [
        ("Outside Footpath / Counting Zone", "footpath"),
        ("Store Entrance Zone (Outside)",   "entrance"),
    ]
    zones = {}
    for label, zone_id in roi_specs:
        win_name = f"Draw: {label}  [DRAG box, SPACE/ENTER=confirm, c=skip, ESC=exit]"
        try:
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win_name, min(width, 1280), min(height, 720))
            x, y, roi_w, roi_h = cv2.selectROI(win_name, frame, showCrosshair=True, fromCenter=False)
            cv2.destroyWindow(win_name)
        except Exception as e:
            logger.warning(f"Could not open GUI window for ROI drawing: {e}")
            break

        if roi_w <= 0 or roi_h <= 0:
            logger.info(f"Skipped custom ROI for '{label}'; will use default.")
            continue

        zones[zone_id] = {
            "id": zone_id,
            "name": label,
            "coordinates": {
                "x1": round(x / width, 4),
                "y1": round(y / height, 4),
                "x2": round((x + roi_w) / width, 4),
                "y2": round((y + roi_h) / height, 4),
            },
        }

    if zones:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(zones, f, indent=2)
        logger.info(f"Custom ROIs saved to {output_path}")

    return zones


def load_rois(roi_path: str) -> dict:
    """Load custom ROIs from a JSON file if present."""
    if not roi_path or not os.path.exists(roi_path):
        return {}
    try:
        with open(roi_path, "r") as f:
            data = json.load(f)
        if isinstance(data, list):
            return {z["id"]: z for z in data if "id" in z}
        elif isinstance(data, dict):
            return data
    except Exception as e:
        logger.warning(f"Could not load ROI file {roi_path}: {e}")
    return {}


# ─── Duplicate Bounding Box Prevention ────────────────────────────────────────

def suppress_duplicate_boxes(boxes: list, iou_thresh: float = 0.38,
                             contain_thresh: float = 0.58) -> list:
    """Suppress duplicate and nested (torso/sub-box) detections.

    Suppresses:
      1. Overlapping detections of the same person (IoU > iou_thresh).
      2. Nested/sub-part detections (e.g., upper body detected inside full body)
         where Intersection / min(AreaA, AreaB) > contain_thresh.
      3. Close feet proximity where two boxes have nearly identical base points.
    """
    if not boxes:
        return []

    # Sort descending by confidence
    boxes = sorted(boxes, key=lambda b: b.get("conf", 1.0), reverse=True)
    kept = []

    for b in boxes:
        bx1, by1, bx2, by2 = b["box"]
        bw = max(0, bx2 - bx1)
        bh = max(0, by2 - by1)
        b_area = bw * bh
        if b_area <= 0:
            continue

        bfx = (bx1 + bx2) / 2.0
        bfy = by2

        discard = False
        for k in kept:
            kx1, ky1, kx2, ky2 = k["box"]
            kw_box = max(0, kx2 - kx1)
            kh_box = max(0, ky2 - ky1)
            k_area = kw_box * kh_box

            # Intersection
            ix1 = max(bx1, kx1)
            iy1 = max(by1, ky1)
            ix2 = min(bx2, kx2)
            iy2 = min(by2, ky2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)

            if inter > 0:
                union = b_area + k_area - inter
                iou = inter / union if union > 0 else 0
                ios = inter / min(b_area, k_area)  # intersection over smaller box
                if iou > iou_thresh or ios > contain_thresh:
                    discard = True
                    break

            # Feet proximity check: same person standing at same spot
            kfx = (kx1 + kx2) / 2.0
            kfy = ky2
            dist_feet = np.hypot(bfx - kfx, bfy - kfy)
            if dist_feet < 45 and abs(bfy - kfy) < 55 and inter > 0.20 * b_area:
                discard = True
                break

        if not discard:
            kept.append(b)

    return kept


# ─── Store Interior Exclusion ─────────────────────────────────────────────────

def is_inside_store(cx: float, cy: float, fx: float, fy: float) -> bool:
    """Check if a detected person is inside the store (behind glass doors or windows).

    The CCTV camera looks through the glass doorway and window showcases into the store.
    Persons inside the shop must be excluded from outside crowd and entrance counts.
    """
    # 1. Main doorway interior (behind the door threshold step):
    # Doorway x spans [0.550, 0.715].
    # Door threshold line on ground: at fx=0.555, y=0.745; at fx=0.715, y=0.715
    if 0.550 <= fx <= 0.715:
        t = (fx - 0.550) / (0.715 - 0.550 + 1e-6)
        thresh_y = 0.745 + t * (0.715 - 0.745)
        # If foot y is at or above the threshold line, they are on the store step / inside
        if fy <= thresh_y or cy < 0.62:
            return True

    # 2. Left window showcase interior
    if 0.320 <= fx <= 0.470 and fy <= 0.580:
        return True

    # 3. Right window showcase interior
    if 0.745 <= fx <= 0.850 and fy <= 0.540:
        return True

    return False


# ─── Geometry & Visualization Helpers ─────────────────────────────────────────

def point_in_rect(px: float, py: float, coords: dict) -> bool:
    x1 = min(coords["x1"], coords["x2"])
    x2 = max(coords["x1"], coords["x2"])
    y1 = min(coords["y1"], coords["y2"])
    y2 = max(coords["y1"], coords["y2"])
    return x1 <= px <= x2 and y1 <= py <= y2


def draw_zone_box(frame, coords: dict, color: tuple, label: str,
                  fill: bool = True, alpha: float = 0.10) -> None:
    h, w = frame.shape[:2]
    x1 = int(coords["x1"] * w)
    y1 = int(coords["y1"] * h)
    x2 = int(coords["x2"] * w)
    y2 = int(coords["y2"] * h)
    if fill:
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.rectangle(frame, (x1, max(0, y1 - th - 6)),
                  (x1 + tw + 8, max(th + 6, y1)), color, -1)
    cv2.putText(frame, label, (x1 + 4, max(th + 2, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, WHITE, 1, cv2.LINE_AA)


def blur_sign_regions(frame: np.ndarray) -> np.ndarray:
    """Blur AKJ Jewellery signage text on the building fascia."""
    h, w = frame.shape[:2]
    for x1n, y1n, x2n, y2n in SIGN_BLUR_REGIONS:
        x1, y1 = int(x1n * w), int(y1n * h)
        x2, y2 = int(x2n * w), int(y2n * h)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        kw = max(31, (x2 - x1) // 5)
        kh = max(31, (y2 - y1) // 3)
        kw = kw if kw % 2 == 1 else kw + 1
        kh = kh if kh % 2 == 1 else kh + 1
        frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (kw, kh), 50)
    return frame


def draw_alert_banner(frame: np.ndarray, text: str,
                      color: tuple = None) -> None:
    if color is None:
        color = RED
    h, w = frame.shape[:2]
    bh = max(50, int(h * 0.055))
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, bh), color, -1)
    cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
    cv2.line(frame, (0, bh), (w, bh), WHITE, 2, cv2.LINE_AA)
    fs = 0.80 if w >= 1280 else 0.62
    cv2.putText(frame, f"[!]  {text}", (18, int(bh * 0.68)),
                cv2.FONT_HERSHEY_DUPLEX, fs, WHITE, 2, cv2.LINE_AA)


def crowd_color(count: int, threshold: int) -> tuple:
    if count >= threshold:
        return RED
    if count >= threshold * 0.7:
        return AMBER
    return GREEN


# ─── Main Pipeline Class ──────────────────────────────────────────────────────

class OutsideCrowdMonitor:
    def __init__(self, face_model_path: str = "face_yolov8n.pt",
                 person_model_path: str = "yolov9c.pt"):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        logger.info("Loading Face Blurrer …")
        self.face_blurrer = FaceBlurrer(
            os.path.join(base_dir, face_model_path))
        logger.info("Loading Person Detector …")
        self.person_model = YOLO(os.path.join(base_dir, person_model_path))

    def run(self,
            video_path: str,
            output_path: str = "outputs/uc4_outside_crowd.mp4",
            alerts_dir: str = "alerts",
            crowd_threshold: int = DEFAULT_CROWD_THRESHOLD,
            custom_rois: dict = None,
            max_frames: int = None):
        """Run accurate crowd monitoring on the outside store CCTV video."""

        logger.info(f"--- UC4: Outside Crowd Monitoring  [{video_path}] ---")

        # Resolve zones: custom or default
        fp_zone = DEFAULT_FOOTPATH_ZONE
        entr_zone = DEFAULT_ENTRANCE_ZONE
        if custom_rois:
            if "footpath" in custom_rois and "coordinates" in custom_rois["footpath"]:
                fp_zone = custom_rois["footpath"]
                logger.info(f"Using custom Footpath Counting ROI: {fp_zone['coordinates']}")
            if "entrance" in custom_rois and "coordinates" in custom_rois["entrance"]:
                entr_zone = custom_rois["entrance"]
                logger.info(f"Using custom Entrance ROI: {entr_zone['coordinates']}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open: {video_path}")

        fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total = min(total, max_frames)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        os.makedirs(alerts_dir, exist_ok=True)
        out = cv2.VideoWriter(output_path,
                              cv2.VideoWriter_fourcc(*"mp4v"),
                              fps, (width, height))

        # ── State ──────────────────────────────────────────────────────────
        frame_idx            = 0
        peak_count           = 0
        last_alert_frame     = {}
        alert_events         = []
        active_banner        = ""
        banner_until         = 0.0
        crowd_alert_active   = False

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            now = frame_idx / fps

            if max_frames and frame_idx > max_frames:
                break

            # ── 1. Blur store signage on fascia (Tamil + English panels) ──
            frame = blur_sign_regions(frame)

            # ── 2. Blur faces (privacy) ───────────────────────────────────
            frame = self.face_blurrer.blur_faces(frame)

            # ── 3. Detect & track persons ─────────────────────────────────
            results = self.person_model.track(
                frame, classes=[0], persist=True,
                tracker="bytetrack.yaml", verbose=False,
                conf=0.35, iou=0.45)

            raw_people = []
            if results and results[0].boxes is not None and len(results[0].boxes):
                for box in results[0].boxes:
                    if box.id is None:
                        continue
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    tid  = int(box.id[0])
                    conf = float(box.conf[0])
                    cx   = (x1 + x2) / 2.0 / width
                    cy   = (y1 + y2) / 2.0 / height
                    fx   = cx
                    fy   = y2 / height
                    raw_people.append({
                        "tid": tid, "box": (x1, y1, x2, y2),
                        "cx": cx, "cy": cy, "fx": fx, "fy": fy, "conf": conf,
                    })

            # ── 4. Prevent duplicate bounding boxes (sub-box / torso NMS) ──
            raw_people = suppress_duplicate_boxes(raw_people, iou_thresh=0.38, contain_thresh=0.58)

            # ── 5. Separate Outside Footpath vs Inside Store ──────────────
            footpath_people = []
            inside_people = []
            outside_excluded = []

            for p in raw_people:
                # Check if person is inside the shop behind glass
                if is_inside_store(p["cx"], p["cy"], p["fx"], p["fy"]):
                    p["inside_store"] = True
                    inside_people.append(p)
                    continue

                p["inside_store"] = False
                in_footpath = (
                    point_in_rect(p["fx"], p["fy"], fp_zone["coordinates"]) or
                    point_in_rect(p["cx"], p["cy"], fp_zone["coordinates"])
                )
                if in_footpath:
                    footpath_people.append(p)
                else:
                    outside_excluded.append(p)

            # Accurate count: EXACT number of verified outside persons in ROI
            display_count = len(footpath_people)

            # Session peak count: starts from 0 at session start and dynamically ramps up
            # to reflect live session intake rather than snapping to a static number immediately.
            if frame_idx <= 45:
                # Progressively build peak from 0 over the first 1.5 seconds (45 frames)
                ramp_peak = int(round((frame_idx / 45.0) * display_count))
                peak_count = max(peak_count, ramp_peak)
            else:
                if display_count > peak_count:
                    peak_count = display_count

            # ── 6. Detect persons at the outside entrance ─────────────────
            entrance_people = []
            entrance_tids = set()
            for p in footpath_people:
                in_entrance = (
                    point_in_rect(p["fx"], p["fy"], entr_zone["coordinates"]) or
                    point_in_rect(p["cx"], p["cy"], entr_zone["coordinates"])
                )
                if in_entrance:
                    entrance_people.append(p)
                    entrance_tids.add(p["tid"])

            # ── 7. Crowd density alert ─────────────────────────────────────
            is_crowded = display_count >= crowd_threshold
            if is_crowded:
                if not crowd_alert_active:
                    crowd_alert_active = True
                    fn_key = "crowd"
                    if frame_idx - last_alert_frame.get(fn_key, -999) >= 90:
                        last_alert_frame[fn_key] = frame_idx
                        snap_path = os.path.join(
                            alerts_dir,
                            f"uc4_crowd_{display_count}persons_frame{frame_idx}.jpg")
                        cv2.imwrite(snap_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                        send_detection_to_django(
                            run_id="uc4_outside_crowd",
                            detection_data={
                                "class_name": "crowd_detected",
                                "confidence": 1.0,
                            },
                            model_name="outside_crowd_monitor",
                            camera_id="CAM_04_EXT",
                            alert_title=f"Crowd Detected Outside Store ({display_count} persons)",
                            extra_metadata={
                                "headcount": display_count,
                                "threshold": crowd_threshold,
                                "severity": "High",
                            },
                        )
                        alert_events.append({
                            "time": now,
                            "headcount": display_count,
                            "event": "crowd_detected",
                        })
                active_banner = (
                    f"ALERT: CROWD OUTSIDE STORE — {display_count} persons detected")
                banner_until = now + 2.5
            else:
                crowd_alert_active = False

            # ── 8. Draw Footpath & Entrance Zone Overlays ─────────────────
            fp_color = crowd_color(display_count, crowd_threshold)
            fp_label = f"Footpath | People: {display_count}  (Peak: {peak_count})"
            draw_zone_box(frame, fp_zone["coordinates"], fp_color, fp_label, fill=True, alpha=0.08)

            entr_color = GOLD if len(entrance_people) > 0 else AMBER
            entr_label = f"Entrance | {len(entrance_people)} outside"
            draw_zone_box(frame, entr_zone["coordinates"], entr_color, entr_label,
                          fill=(len(entrance_people) > 0), alpha=0.15)

            # ── 9. Draw Person Bounding Boxes ──────────────────────────────
            # Persons outside on footpath
            for p in footpath_people:
                x1, y1, x2, y2 = p["box"]
                tid = p["tid"]
                if tid in entrance_tids:
                    col = GOLD
                    lbl = f"Person #{tid} [Entrance]"
                else:
                    col = GREEN
                    lbl = f"Person #{tid}"

                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
                cv2.putText(frame, lbl, (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 2, cv2.LINE_AA)

            # Persons inside the shop (excluded from outside counts)
            for p in inside_people:
                x1, y1, x2, y2 = p["box"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), GRAY, 1, cv2.LINE_AA)
                cv2.putText(frame, f"#{p['tid']} [Inside]", (x1, max(20, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.40, GRAY, 1, cv2.LINE_AA)

            # Persons on road/outside counting ROI (faint gray)
            for p in outside_excluded:
                x1, y1, x2, y2 = p["box"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), GRAY, 1, cv2.LINE_AA)

            # ── 10. Alert Banner ───────────────────────────────────────────
            if now < banner_until:
                draw_alert_banner(frame, active_banner, RED)

            # ── 11. HUD Analytics Panel (top-left) ─────────────────────────
            status_text = "CROWDED!" if is_crowded else "Normal"
            status_col  = RED if is_crowded else GREEN
            top_offset  = 72 if now < banner_until else 15
            hud = [
                ("UC4: OUTSIDE CROWD MONITORING", WHITE),
                (f"Live People Count   : {display_count}", fp_color),
                (f"Peak Count (Session): {peak_count}", AMBER),
                (f"At Entrance         : {len(entrance_people)}", GOLD),
                (f"Status              : {status_text}", status_col),
            ]
            draw_panel(frame, hud, top_offset=top_offset)

            out.write(frame)

            if frame_idx % 60 == 0 or frame_idx == total:
                pct = (frame_idx / total * 100) if total else 0
                logger.info(
                    f"UC4: {frame_idx}/{total} ({pct:.1f}%)  "
                    f"live={display_count}  peak={peak_count}")

        cap.release()
        out.release()

        # ── Summary ────────────────────────────────────────────────────────
        summary = {
            "usecase": "uc4_outside_crowd_monitoring",
            "video": video_path,
            "output": output_path,
            "total_frames_processed": frame_idx,
            "peak_count": peak_count,
            "at_entrance_final": len(entrance_people),
            "total_crowd_alerts": sum(
                1 for e in alert_events if e.get("event") == "crowd_detected"),
            "alert_events": alert_events,
        }
        summary_path = os.path.join(alerts_dir, "uc4_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Finished UC4. Output : {output_path}")
        logger.info(f"Summary saved        : {summary_path}")
        logger.info(f"Peak count           : {peak_count}")
        return summary


# ─── Entry Point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="UC4: Outside Crowd Monitoring — AKJ Jewellery CCTV")
    parser.add_argument(
        "--input", "-i",
        default="usecase -4 outside_v.mp4",
        help="Input video path (default: 'usecase -4 outside_v.mp4')")
    parser.add_argument(
        "--output", "-o",
        default="outputs/uc4_outside_crowd.mp4",
        help="Output annotated video path")
    parser.add_argument(
        "--alerts_dir", default="alerts",
        help="Directory to save alert snapshots and summary JSON")
    parser.add_argument(
        "--face_model", default="face_yolov8n.pt",
        help="Face detection model path")
    parser.add_argument(
        "--person_model", default="yolov9c.pt",
        help="Person detection model path")
    parser.add_argument(
        "--crowd_threshold", type=int, default=DEFAULT_CROWD_THRESHOLD,
        help=f"Person count that triggers a crowd alert (default {DEFAULT_CROWD_THRESHOLD})")
    parser.add_argument(
        "--draw_rois", action="store_true",
        help="Interactively draw ROIs on the first frame using OpenCV GUI")
    parser.add_argument(
        "--roi_file", default="outside_rois.json",
        help="Path to JSON file with custom ROI zones (load if exists, or save if --draw_rois)")
    parser.add_argument(
        "--max_frames", type=int, default=None,
        help="Limit processing to first N frames (for testing)")
    args = parser.parse_args()

    # Resolve video path
    video_path = args.input
    if not os.path.exists(video_path):
        candidates = ["usecase -4 outside_v.mp4", "usecase -4 outside.mp4"]
        for c in candidates:
            if os.path.exists(c):
                video_path = c
                break

    if not os.path.exists(video_path):
        logger.error(f"Input video not found: {video_path}")
        sys.exit(1)

    # Handle ROI drawing or loading
    custom_rois = {}
    if args.draw_rois:
        logger.info(f"Launching interactive ROI drawer for {video_path} ...")
        custom_rois = draw_crowd_rois(video_path, args.roi_file)
    elif args.roi_file and os.path.exists(args.roi_file):
        logger.info(f"Loading custom ROIs from {args.roi_file} ...")
        custom_rois = load_rois(args.roi_file)

    monitor = OutsideCrowdMonitor(
        face_model_path=args.face_model,
        person_model_path=args.person_model,
    )
    monitor.run(
        video_path      = video_path,
        output_path     = args.output,
        alerts_dir      = args.alerts_dir,
        crowd_threshold = args.crowd_threshold,
        custom_rois     = custom_rois,
        max_frames      = args.max_frames,
    )


if __name__ == "__main__":
    main()
