"""Annotated hostel scenario demonstration with live person detections.

Authorization, smoking, and event times are supplied scenario annotations.
They are not predictions from face recognition or a smoking detector.
"""
import json
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from engine.retail_common import WHITE, RED, GREEN, AMBER, draw_panel
from engine.logging_setup import logger


CHARACTERS = {
    "A": {"description": "Navy shirt / black backpack", "authorization": "Hostel student",
          "student_id": "WG007"},
    "B": {"description": "Yellow shirt / blue jeans", "authorization": "Non-hostel student"},
    "C": {"description": "Maroon shirt / grey trousers", "authorization": "Non-hostel student"},
}
# Every event is an annotation supplied for this demonstration video.
SCHEDULE = [
    (5.0, "entry", "A", "HOSTEL_CURFEW_ENTRY"),
    (12.0, "entry", "B", "HOSTEL_UNAUTHORIZED_ENTRY"),
    (16.0, "entry", "C", "HOSTEL_UNAUTHORIZED_ENTRY"),
    (26.0, "smoking", "B", "HOSTEL_SMOKING"),
]


def associate_characters(frame, boxes, identity_by_track):
    """Use shirt colors for demo box association, separate from authorization."""
    candidates = []
    height, width = frame.shape[:2]
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if y2 - y1 < height * 0.08 or x2 <= x1:
            continue
        torso = frame[int(y1 + (y2-y1)*0.22):int(y1 + (y2-y1)*0.52),
                      int(x1 + (x2-x1)*0.25):int(x1 + (x2-x1)*0.75)]
        if torso.size == 0:
            continue
        hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        yellow = float(np.mean((hue >= 15) & (hue <= 38) & (saturation > 60) & (value > 60)))
        maroon = float(np.mean(((hue < 12) | (hue > 160)) & (saturation > 60) & (value > 30)))
        candidates.append({"box": (x1, y1, x2, y2), "yellow": yellow, "maroon": maroon,
                           "confidence": float(box.conf[0]),
                           "track_id": int(box.id[0]) if box.id is not None else None})
    assigned = {}
    # Retain known character identities when shirt colors disappear from view
    # as participants turn around and walk toward the gate.
    for candidate in list(candidates):
        identity = identity_by_track.get(candidate["track_id"])
        if identity is not None and identity not in assigned:
            assigned[identity] = candidate
            candidates.remove(candidate)
    for identity, color in (("B", "yellow"), ("C", "maroon")):
        if candidates and identity not in assigned:
            best = max(candidates, key=lambda item: item[color])
            if best[color] >= 0.15:
                assigned[identity] = best
                candidates.remove(best)
    if candidates and "A" not in assigned:
        assigned["A"] = max(candidates, key=lambda item: item["confidence"])
    for identity, observation in assigned.items():
        if observation["track_id"] is not None:
            identity_by_track[observation["track_id"]] = identity
    return assigned


def display_person_id(identity, track_id):
    return CHARACTERS[identity].get("student_id") or f"ID {track_id}"


def format_person_ids(characters, identities):
    labels = [display_person_id(identity, characters[identity]['track_id'])
              for identity in identities if identity in characters]
    return ", ".join(labels) or "None"


def run_hostel_demo(pipeline, video_path, output_path, alerts_dir, max_frames=None, banner_drawer=None):
    """Render a clearly labeled scenario demo and its annotated evidence log."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    width, height = int(cap.get(3)), int(cap.get(4))
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    evidence_dir = os.path.join(alerts_dir, "hostel_demo")
    os.makedirs(evidence_dir, exist_ok=True)
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create video: {output_path}")
    events, alert_records = [], []
    inside = set()
    entries = exits = event_index = frame_index = 0
    active_alert = None
    alert_until = 0.0
    last_tracks = {}
    identity_by_track = {}
    smoking_people = set()
    curfew_people = set()
    outside_frames = {}
    exited_people = set()
    scenario_start = datetime.now(ZoneInfo("Asia/Kolkata")).replace(
        hour=22, minute=30, second=0, microsecond=0)
    alert_titles = {
        "HOSTEL_CURFEW_ENTRY": "CURFEW ENTRY VIOLATION",
        "HOSTEL_UNAUTHORIZED_ENTRY": "UNAUTHORIZED ENTRY",
        "HOSTEL_SMOKING": "SMOKING DETECTED",
        "HOSTEL_CURFEW_EXIT": "CURFEW EXIT VIOLATION",
    }
    logger.info("UC4 DEMO: identities, authorization, smoking and event times use supplied annotations")
    try:
        while True:
            ok, raw = cap.read()
            if not ok or (max_frames is not None and frame_index >= max_frames):
                break
            now = frame_index / fps
            results = pipeline.person_model.track(raw, classes=[0], persist=True, conf=0.25,
                                                 device=pipeline.device, tracker="botsort.yaml", verbose=False)
            characters = associate_characters(raw, results[0].boxes, identity_by_track)
            for identity, observation in characters.items():
                last_tracks[identity] = {"track_id": observation["track_id"], "observed_at": round(now, 3)}
            frame = pipeline.face_blurrer.blur_faces(raw)
            pending = []
            while event_index < len(SCHEDULE) and now >= SCHEDULE[event_index][0]:
                when, activity, identity, alert_id = SCHEDULE[event_index]
                event_index += 1
                if activity == "entry":
                    inside.add(identity)
                    entries += 1
                elif activity == "exit":
                    inside.discard(identity)
                    exits += 1
                track = last_tracks.get(identity, {})
                record = {"source": "supplied_demo_annotation", "timestamp_sec": when,
                          "video_frame": frame_index, "camera_id": "CAM_HOSTEL_DEMO",
                          "person_id": identity, "track_id": track.get("track_id"),
                          "student_id": CHARACTERS[identity].get("student_id"),
                          "track_observed_at": track.get("observed_at"), "activity": activity,
                          "authorization": CHARACTERS[identity]["authorization"],
                          "alert_id": alert_id, "curfew": "22:00-06:00",
                          "scenario_clock": "22:30 IST (simulated)",
                          "scenario_timestamp_ist": (scenario_start + timedelta(seconds=when)).isoformat()}
                if activity == "exit":
                    record["exit_basis"] = "annotated_departure_toward_gate"
                events.append(record)
                if alert_id:
                    if alert_id == "HOSTEL_SMOKING":
                        record["smoking_duration_seconds"] = 3.0
                        smoking_people.add(identity)
                    if alert_id.startswith("HOSTEL_CURFEW"):
                        curfew_people.add(identity)
                    alert_records.append(record)
                    pending.append(record)
                    active_alert, alert_until = record, now + 2.0
                    logger.info(f"DEMO alert {alert_id}: Person {display_person_id(identity, record['track_id'])} at {when:.2f}s")
            # Exit requires feet crossing the actual gate sill in this camera
            # view. Walking toward the gate or a scheduled time cannot count it.
            for identity, observation in characters.items():
                x1, y1, x2, y2 = observation["box"]
                fx, fy = (x1 + x2) / (2 * width), y2 / height
                beyond_gate = 0.08 <= fx <= 0.43 and fy < (0.51 - 0.275 * fx) - 0.01
                outside_frames[identity] = outside_frames.get(identity, 0) + 1 if beyond_gate else 0
                if identity not in inside or identity in exited_people or outside_frames[identity] < 3:
                    continue
                inside.remove(identity)
                exited_people.add(identity)
                exits += 1
                alert_id = "HOSTEL_CURFEW_EXIT" if identity == "A" else None
                record = {"source": "tracked_gate_boundary_crossing", "timestamp_sec": round(now, 3),
                          "video_frame": frame_index, "camera_id": "CAM_HOSTEL_DEMO",
                          "person_id": identity, "track_id": observation["track_id"],
                          "student_id": CHARACTERS[identity].get("student_id"),
                          "activity": "exit", "alert_id": alert_id,
                          "authorization": CHARACTERS[identity]["authorization"],
                          "scenario_timestamp_ist": (scenario_start + timedelta(seconds=now)).isoformat()}
                events.append(record)
                if alert_id:
                    curfew_people.add(identity)
                    alert_records.append(record)
                    pending.append(record)
                    active_alert, alert_until = record, now + 2.0
                logger.info(f"Confirmed gate exit: {display_person_id(identity, observation['track_id'])} at {now:.2f}s")
            for identity in list(outside_frames):
                if identity not in characters:
                    outside_frames[identity] = 0
            alert_visible = active_alert is not None and now < alert_until
            for identity, observation in characters.items():
                x1, y1, x2, y2 = observation["box"]
                color = GREEN if identity == "A" else AMBER
                if identity in smoking_people or (alert_visible and active_alert["person_id"] == identity):
                    color = RED
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                role = "Registered Person" if identity == "A" else "Unauthorized Person"
                label = f"{role} | {display_person_id(identity, observation['track_id'])}"
                if identity in smoking_people:
                    label += " [SMOKING DETECTED]"
                cv2.putText(frame, label, (x1, max(22, y1-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)
            status = alert_titles[active_alert["alert_id"]] if alert_visible else "Normal"
            visible_smokers = [identity for identity in smoking_people if identity in characters]
            if visible_smokers and not alert_visible:
                status = "SMOKING PERSON TRACKED"
            hud = [
                ("UC4: HOSTEL MONITORING", AMBER),
                ("Curfew: 10:00 PM - 06:00 AM", WHITE),
                (f"Entry: {entries} | Exit: {exits}", WHITE),
                (f"Registered Person: {format_person_ids(characters, ['A'])}", GREEN),
                ("Curfew Detected - Person ID: " + (", ".join(
                    CHARACTERS[identity]["student_id"] for identity in sorted(curfew_people)) or "None"),
                 RED if curfew_people else WHITE),
                (f"Unauthorized People: {format_person_ids(characters, ['B', 'C'])}", AMBER),
                (f"People Occupancy: {len(characters)}", WHITE),
                (f"Smoking Person: {format_person_ids(characters, visible_smokers)}", RED if visible_smokers else WHITE),
                (f"Status: {status}", RED if alert_visible or visible_smokers else GREEN),
            ]
            if alert_visible and banner_drawer is not None:
                identity = active_alert["person_id"]
                banner_drawer(frame, f"ALERT: {status} - Person {display_person_id(identity, active_alert['track_id'])}", RED)
            elif visible_smokers and banner_drawer is not None:
                banner_drawer(frame, f"ALERT: SMOKING PERSON TRACKED - {format_person_ids(characters, visible_smokers)}", RED)
            draw_panel(frame, hud, top_offset=75 if alert_visible or visible_smokers else 15)
            for record in pending:
                evidence = os.path.join(evidence_dir, f"{record['alert_id']}_{record['person_id']}_{frame_index}.jpg")
                if not cv2.imwrite(evidence, frame):
                    raise RuntimeError(f"Cannot save evidence: {evidence}")
                record["evidence_path"] = os.path.abspath(evidence)
            writer.write(frame)
            frame_index += 1
            if frame_index % 120 == 0:
                logger.info(f"Hostel demo: {frame_index} frames, {len(alert_records)} annotated alerts")
    finally:
        cap.release()
        writer.release()
    report = {"mode": "labeled_scenario_demo", "characters": CHARACTERS,
              "events": events, "alerts": alert_records, "alert_count": len(alert_records),
              "registered_exit_confirmed": "A" in exited_people, "processed_frames": frame_index,
              "complete_timeline": event_index == len(SCHEDULE)}
    report_path = os.path.join(evidence_dir, "hostel_demo_report.json")
    with open(report_path, "w") as stream:
        json.dump(report, stream, indent=2)
    logger.info(f"Hostel demo completed: {len(alert_records)} alerts. Report: {report_path}")
    return events
