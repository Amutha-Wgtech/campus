import cv2
import numpy as np
from dataclasses import dataclass
from engine.roi import _point_in_zone_norm, _bbox_from_detection

GREEN = (0, 255, 0)
RED = (0, 0, 255)
AMBER = (0, 165, 255)
BLUE = (255, 0, 0)
WHITE = (255, 255, 255)
DARK = (30, 30, 30)

@dataclass
class TrackedPerson:
    track_id: int
    box: tuple          # (x1, y1, x2, y2) normalized [0, 1]
    confidence: float
    first_seen: float
    last_seen: float

class PeopleView:
    def __init__(self, track_hold_seconds: float = 3.0):
        self.tracks: dict[int, TrackedPerson] = {}
        self.track_hold_seconds = track_hold_seconds
        self._next_id = 1

    def update(self, detections: list[dict], frame_shape: tuple[int, int], now: float, min_confidence: float = 0.3) -> list[TrackedPerson]:
        h, w = frame_shape[:2]
        live = []
        for det in detections:
            cname = str(det.get("class_name") or "person").strip().lower()
            if cname not in ("person", "people"):
                continue
            conf = float(det.get("confidence", 1.0))
            if conf < min_confidence:
                continue
            box = _bbox_from_detection(det)
            if not box:
                continue
            x1, y1, x2, y2 = box
            # Normalize coordinates if in pixels
            if max(x1, y1, x2, y2) > 1.0:
                x1, x2 = x1 / max(w, 1), x2 / max(w, 1)
                y1, y2 = y1 / max(h, 1), y2 / max(h, 1)
            box_norm = (max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1)),
                        max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2)))

            tid = det.get("track_id")
            if tid is None:
                # Find closest recent track or assign next_id
                best_tid = None
                best_dist = 0.15
                cx, cy = (box_norm[0] + box_norm[2]) / 2, (box_norm[1] + box_norm[3]) / 2
                for candidate_id, t in self.tracks.items():
                    if now - t.last_seen > self.track_hold_seconds:
                        continue
                    tcx, tcy = (t.box[0] + t.box[2]) / 2, (t.box[1] + t.box[3]) / 2
                    dist = ((cx - tcx)**2 + (cy - tcy)**2)**0.5
                    if dist < best_dist:
                        best_dist = dist
                        best_tid = candidate_id
                if best_tid is not None:
                    tid = best_tid
                else:
                    tid = self._next_id
                    self._next_id += 1

            if tid in self.tracks:
                tp = self.tracks[tid]
                tp.box = box_norm
                tp.confidence = conf
                tp.last_seen = now
            else:
                tp = TrackedPerson(track_id=tid, box=box_norm, confidence=conf, first_seen=now, last_seen=now)
                self.tracks[tid] = tp
            live.append(tp)

        # Purge stale tracks
        expired = [tid for tid, t in self.tracks.items() if now - t.last_seen > self.track_hold_seconds]
        for tid in expired:
            del self.tracks[tid]

        return live

class MinuteSampler:
    def __init__(self, model_key: str, run_id: str, callback=None):
        self.model_key = model_key
        self.run_id = run_id
        self.callback = callback
    def observe(self, zid: str, zname: str, now: float, dt: float, avg: dict = None, peak: dict = None, add: dict = None):
        pass

def area_zones(roi_zones) -> list[dict]:
    if not roi_zones:
        return []
    if isinstance(roi_zones, list):
        return roi_zones
    if isinstance(roi_zones, dict):
        return [roi_zones]
    return []

def zone_id(zone: dict) -> str:
    return str(zone.get("id") or zone.get("roi_id") or zone.get("name") or zone.get("roi_name") or "zone_0")

def zone_name(zone: dict) -> str:
    return str(zone.get("name") or zone.get("roi_name") or zone.get("id") or "Area")

def name_has(zone: dict, hints) -> bool:
    name = (zone_name(zone) + " " + zone_id(zone)).lower()
    return any(h.lower() in name for h in hints)

def in_zone(box: tuple, zone: dict) -> bool:
    if not zone:
        return True
    x1, y1, x2, y2 = box
    foot_x, foot_y = (x1 + x2) / 2.0, y2
    center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    return _point_in_zone_norm(foot_x, foot_y, zone) or _point_in_zone_norm(center_x, center_y, zone)

def draw_zone(frame, zone: dict, color: tuple, label: str = "") -> None:
    if frame is None or not zone:
        return
    h, w = frame.shape[:2]
    pts = None
    if "points" in zone:
        pts = [(int(p[0] * w), int(p[1] * h)) if max(p) <= 1.0 else (int(p[0]), int(p[1])) for p in zone["points"]]
    elif "coordinates" in zone and isinstance(zone["coordinates"], dict):
        coords = zone["coordinates"]
        if "points" in coords:
            pts = [(int(p["x"] * w), int(p["y"] * h)) if max(p["x"], p["y"]) <= 1.0 else (int(p["x"]), int(p["y"])) for p in coords["points"]]
        elif "x1" in coords:
            x1, y1 = int(coords["x1"] * w if coords["x1"] <= 1.0 else coords["x1"]), int(coords["y1"] * h if coords["y1"] <= 1.0 else coords["y1"])
            x2, y2 = int(coords["x2"] * w if coords["x2"] <= 1.0 else coords["x2"]), int(coords["y2"] * h if coords["y2"] <= 2.0 else coords["y2"])
            pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    if pts and len(pts) >= 3:
        poly = np.array(pts, dtype=np.int32)
        # Translucent overlay
        overlay = frame.copy()
        cv2.fillPoly(overlay, [poly], color)
        cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
        cv2.polylines(frame, [poly], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
        if label:
            lx, ly = pts[0]
            cv2.putText(frame, label, (lx, max(20, ly - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

def draw_person(frame, box: tuple, text: str = "", color: tuple = GREEN) -> None:
    if frame is None:
        return
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    if max(x1, y1, x2, y2) <= 1.0:
        x1, x2 = int(x1 * w), int(x2 * w)
        y1, y2 = int(y1 * h), int(y2 * h)
    else:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    if text:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, max(th + 6, y1)), color, -1)
        cv2.putText(frame, text, (x1 + 3, max(th + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

def draw_panel(frame, items: list[tuple[str, tuple]], top_offset: int = 15) -> None:
    if frame is None or not items:
        return
    # Top HUD card
    padding = 10
    line_h = 24
    card_w = 340
    card_h = len(items) * line_h + padding * 2
    x0, y0 = 15, top_offset
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + card_w, y0 + card_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x0 + card_w, y0 + card_h), (80, 80, 80), 1)

    for i, (text, color) in enumerate(items):
        ty = y0 + padding + (i + 1) * line_h - 6
        cv2.putText(frame, text, (x0 + 10, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2 if i == 0 else 1, cv2.LINE_AA)
