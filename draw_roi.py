#!/usr/bin/env python3
"""Interactive ROI Drawing Tool for Hospitality Reception Monitoring.

Usage:
    python3 draw_roi.py
    python3 draw_roi.py --video data/receptiion.mp4 --output data/reception_rois.json
    python3 draw_roi.py --video data/receptiion.mp4 --preview
"""

import os
import sys
import json
import argparse
import cv2

GOLD  = (0, 185, 255)   # Staff Area
CYAN  = (255, 200, 0)   # Reception Desk
GREEN = (0, 255, 0)     # Queue / Waiting Area
WHITE = (255, 255, 255)


def draw_rois_interactive(video_path, output_path, frame_idx=150, roi_specs=None):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target_pos = min(frame_idx, max(0, total_frames - 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_pos)
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
    cap.release()

    if not ret:
        raise RuntimeError(f"Failed to read frame from {video_path}")

    height, width = frame.shape[:2]
    roi_specs = roi_specs or [
        ("Staff Area", "reception_staff", GOLD),
        ("Reception Desk", "service_desk", CYAN),
        ("Queue / Waiting Area", "queue_waiting", GREEN),
    ]

    print("\n" + "=" * 60)
    print("      INTERACTIVE ROI CONFIGURATION")
    print("=" * 60)
    print("Instructions:")
    print(" 1. A window will appear for each zone.")
    print(" 2. Click & drag a bounding box on the screen.")
    print(" 3. Press ENTER or SPACE to confirm the box.")
    print(" 4. Press 'c' or ESC to skip a zone.")
    print("=" * 60 + "\n")

    zones = []
    display_frame = frame.copy()

    for label, zone_id, color in roi_specs:
        prompt_img = display_frame.copy()
        banner_text = f"Draw [{label}] - Drag box, press ENTER/SPACE to confirm, 'c' to skip"
        cv2.rectangle(prompt_img, (0, 0), (width, 50), (20, 20, 20), -1)
        cv2.putText(prompt_img, banner_text, (20, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)

        win_title = f"Select {label}"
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
            print(f" [OK] {label}: {norm_coords}")
        else:
            print(f" [SKIP] {label} was skipped.")

    if zones:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(zones, f, indent=2)
        print(f"\nSaved {len(zones)} ROIs to: {output_path}")
    else:
        print("\nNo ROIs were drawn.")

    return zones


def preview_rois(video_path, roi_path):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not os.path.exists(roi_path):
        raise FileNotFoundError(f"ROI file not found: {roi_path}")

    with open(roi_path, "r") as f:
        zones = json.load(f)

    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 150)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return

    h, w = frame.shape[:2]
    color_map = {
        "reception_staff": GOLD,
        "service_desk": CYAN,
        "queue_waiting": GREEN,
    }

    overlay = frame.copy()
    for z in zones:
        cid = z["id"]
        c = color_map.get(cid, WHITE)
        coords = z["coordinates"]
        x1 = int(coords["x1"] * w)
        y1 = int(coords["y1"] * h)
        x2 = int(coords["x2"] * w)
        y2 = int(coords["y2"] * h)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), c, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
        cv2.putText(frame, z["name"], (x1 + 6, max(25, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
    preview_win = "ROI Preview - Press ANY KEY to close"
    cv2.namedWindow(preview_win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(preview_win, min(1280, w), min(720, h))
    cv2.imshow(preview_win, frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Interactive ROI Tool for Reception Monitoring")
    parser.add_argument("--video", default="data/receptiion.mp4",
                        help="Path to video file")
    parser.add_argument("--output", default="data/reception_rois.json",
                        help="Output JSON path")
    parser.add_argument("--frame", type=int, default=150,
                        help="Frame index to draw on (default: 150)")
    parser.add_argument("--preview", action="store_true",
                        help="Preview existing ROIs from JSON file")
    args = parser.parse_args()

    if args.preview:
        preview_rois(args.video, args.output)
    else:
        draw_rois_interactive(args.video, args.output, args.frame)


if __name__ == "__main__":
    main()

