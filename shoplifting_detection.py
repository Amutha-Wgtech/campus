# Frame plugin (engine.plugins.FramePlugin) — shoplifting detection
# from pose keypoints.
#
# Ported from shoplifting/src/run_inference.py (rule mode). Each tracked person
# keeps a sliding window of pose keypoints; every STRIDE frames the window is
# scored by pose_features.concealment_score (arm reaches out, then a wrist
# settles over the waist/pocket for a moment). A track alerts after CONFIRM
# consecutive positive windows, then is silenced for COOLDOWN seconds.
#
# Zones (standard ROI editor, polygon/rectangle):
#   - a zone whose name contains "exclude" or "staff" is an EXCLUSION zone
#     (staff counter): concealment is ignored while the person is inside it.
#   - every other zone is a SHELF zone: a reach only counts if the wrist is
#     inside one. With no shelf zone drawn, a reach anywhere counts.
#
#   - a zone whose name contains "exit" or "door" is an EXIT zone, and one
#     whose name contains "billing", "checkout", "cashier" or "till" is a
#     BILLING zone. Neither is a shelf. When an exit zone is drawn, a person
#     already alerted for concealment who then reaches an exit without having
#     stood in a billing zone raises one "shoplifting_exit_unpaid" alert.
#
# Every alert carries the frame (snapshot) and is also recorded as an
# incident for the Analytics page (engine.retail_counts, off the frame path).
#
# The autoencoder mode of the script is not ported -- it needs a trained
# checkpoint. Requires the deployed network to output keypoints AND carry a
# tracker stage (track_id), see customers/shoplifting_detection_v1.

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from engine import retail_counts
from engine.alerts import _get_alert_executor, send_detection_to_django
from engine.logging_setup import logger
from engine.pose_features import L_HIP, L_SH, L_WR, R_HIP, R_SH, R_WR, clean_xy, concealment_score, visible_frac
from engine.roi import _point_in_zone_norm, _valid_roi_zones
from engine.use_cases import USE_CASE_SHOPLIFTING, canonical_use_case
from engine.util import _env_float, _env_int

SHOPLIFTING_WINDOW_FRAMES = _env_int("SHOPLIFTING_WINDOW_FRAMES", 48)
SHOPLIFTING_STRIDE_FRAMES = _env_int("SHOPLIFTING_STRIDE_FRAMES", 6)
# Lowered from the original 0.8: a real "quick theft" reference clip (a hand
# reach then a brief settle at the waistband, <1s) peaked at 0.69 and never
# confirmed -- the gesture was genuinely fast, not weakly detected (tracking
# and pose visibility were both solid throughout). 0.65 sits just under that
# observed score so this class of fast concealment confirms, while still
# requiring most of a full min_hold-driven ramp (score climbs from 0 to 1.0
# over 2x min_hold seconds of continuous hold) -- a truly instantaneous
# brush against the waist still won't cross it.
SHOPLIFTING_RULE_THRESHOLD = _env_float("SHOPLIFTING_RULE_THRESHOLD", 0.65)
SHOPLIFTING_MIN_HOLD_SECONDS = _env_float("SHOPLIFTING_MIN_HOLD_SECONDS", 0.5)
# Someone walking through the scene swings an arm out and back past the hip,
# which reads as "reach, then hand at the waistband". A window where the
# torso travels more than this many torso-lengths is walking, not
# concealing at a shelf, and is never scored as positive.
SHOPLIFTING_MAX_TRAVEL_TORSOS = _env_float("SHOPLIFTING_MAX_TRAVEL_TORSOS", 2.5)
# Turning around: shoulder width / torso length changes by more than this
# within a window, or drops below the minimum (side-on to the camera).
SHOPLIFTING_MAX_TURN_RATIO = _env_float("SHOPLIFTING_MAX_TURN_RATIO", 0.45)
SHOPLIFTING_MIN_SHOULDER_RATIO = _env_float("SHOPLIFTING_MIN_SHOULDER_RATIO", 0.15)
# With their back to the camera a person's hands are hidden in front of
# the body, and the pose model places the wrists inside the torso box --
# indistinguishable from "hand at the pocket". A window where the face
# (nose + eyes) is visible in less than this share of frames is treated as
# back-facing and never scored.
SHOPLIFTING_MIN_FACE_VISIBLE = _env_float("SHOPLIFTING_MIN_FACE_VISIBLE", 0.5)
# Wrists closer than this (in torso lengths) count as both hands holding
# a product in front of the body.
SHOPLIFTING_HANDS_TOGETHER_TORSOS = _env_float("SHOPLIFTING_HANDS_TOGETHER_TORSOS", 0.35)
# How long a person stays red on the annotated video after a concealment
# gesture is scored. The gesture itself is brief, so without a hold the red
# only flashes for a frame or two and is easy to miss.
SHOPLIFTING_FLAG_HOLD_SECONDS = _env_float("SHOPLIFTING_FLAG_HOLD_SECONDS", 2.0)
# Top of the body zone where concealment is scored (fraction of torso length
# down from shoulders). 0.65 ensures the wrist must reach down to the pocket/
# waistband area, preventing false alarms when a customer is merely holding/
# inspecting a product at chest level.
SHOPLIFTING_BODY_ZONE_TOP = _env_float("SHOPLIFTING_BODY_ZONE_TOP", 0.65)
SHOPLIFTING_CONFIRM = _env_int("SHOPLIFTING_CONFIRM", 3)
# The alert needs a longer sustained run than the red overlay: a reach
# then hand-at-waist starts matching while someone is still just picking
# a product up, so firing on the 2nd match alerted before the item was
# actually hidden.
SHOPLIFTING_ALERT_CONFIRM = _env_int("SHOPLIFTING_ALERT_CONFIRM", 5)
SHOPLIFTING_COOLDOWN_SECONDS = _env_float("SHOPLIFTING_COOLDOWN_SECONDS", 30.0)
# Suppress a second alert this many pixels from a recent one regardless of
# track id -- a tracker id switch after brief occlusion is the same event.
SHOPLIFTING_MERGE_DISTANCE_PX = _env_float("SHOPLIFTING_MERGE_DISTANCE_PX", 200.0)
# Windows where too little of the torso/arms is confidently visible (staff
# behind a counter) are skipped rather than scored on guessed keypoints.
SHOPLIFTING_MIN_VISIBLE = _env_float("SHOPLIFTING_MIN_VISIBLE", 0.6)
SHOPLIFTING_TRACK_TTL_SECONDS = _env_float("SHOPLIFTING_TRACK_TTL_SECONDS", 3.0)
SHOPLIFTING_DEFAULT_FPS = 25.0

# Must match model_manager.USE_CASE_ANALYTICS_MODEL_KEY[USE_CASE_SHOPLIFTING].
ANALYTICS_MODEL_KEY = "shoplifting_detection"
ALERT_CLASS_NAME = "shoplifting_detected"
EXIT_UNPAID_CLASS_NAME = "shoplifting_exit_unpaid"

_EXCLUDE_NAME_HINTS = ("exclude", "staff")
_EXIT_NAME_HINTS = ("exit", "door")
_BILLING_NAME_HINTS = ("billing", "checkout", "cashier", "till")


@dataclass
class _TrackState:
    window: deque = field(default_factory=lambda: deque(maxlen=SHOPLIFTING_WINDOW_FRAMES))
    frames_seen: int = 0
    positive_windows: int = 0
    last_alert_at: float = -1e9
    last_seen: float = 0.0
    # True exactly while the most recently scored window's raw rule score is
    # >= SHOPLIFTING_RULE_THRESHOLD -- i.e. the concealment gesture is
    # happening RIGHT NOW, in this evaluation window. Drives the overlay
    # color (see get_flagged_track_ids) and is deliberately independent of
    # the alert-dispatch gating (SHOPLIFTING_CONFIRM consecutive windows,
    # then a cooldown before the NEXT alert): those exist to avoid spamming
    # alerts, not to describe what's visibly happening on screen right now.
    # Tying the overlay to the alert's cooldown instead made someone look
    # flagged for the full cooldown window even after they'd stopped and
    # were just standing normally -- a literal false positive from the
    # viewer's perspective.
    currently_flagged: bool = False
    # Red on the overlay until this time (see SHOPLIFTING_FLAG_HOLD_SECONDS).
    flagged_until: float = 0.0
    # Whether a wrist is at the waist/pocket area in the latest frame.
    hand_at_body: bool = False
    # Exit check: concealment alerted for this track / stood in a billing
    # zone / exit alert already sent.
    shoplifting_detected: bool = False
    paid: bool = False
    exit_alerted: bool = False


def _zone_polygon_px(zone: dict, frame_w: int, frame_h: int):
    coords = zone.get("coordinates") or {}
    if zone.get("type") == "rectangle":
        x1, x2 = sorted((float(coords["x1"]), float(coords["x2"])))
        y1, y2 = sorted((float(coords["y1"]), float(coords["y2"])))
        pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    else:
        pts = [(float(p["x"]), float(p["y"])) for p in coords.get("points") or []]
    if len(pts) < 3:
        return None
    # Zones are stored normalised (0..1); keypoints are in pixels.
    if max(max(p) for p in pts) <= 1.0:
        pts = [(x * frame_w, y * frame_h) for x, y in pts]
    return pts


def _split_zones(roi_zones, frame_w: int, frame_h: int):
    shelves, exclusions = [], []
    for zone in _valid_roi_zones(roi_zones):
        if zone.get("type") not in ("polygon", "rectangle"):
            continue
        polygon = _zone_polygon_px(zone, frame_w, frame_h)
        if polygon is None:
            continue
        name = str(zone.get("roi_name") or "").lower()
        if any(h in name for h in _EXIT_NAME_HINTS + _BILLING_NAME_HINTS):
            continue
        (exclusions if any(h in name for h in _EXCLUDE_NAME_HINTS) else shelves).append(polygon)
    return shelves, exclusions


def _named_zones(roi_zones, hints) -> list[dict]:
    return [z for z in _valid_roi_zones(roi_zones)
            if z.get("type") in ("polygon", "rectangle")
            and any(h in str(z.get("roi_name") or "").lower() for h in hints)]


def _foot_norm(det: dict, frame_w: int, frame_h: int):
    bbox = det.get("bbox") or {}
    try:
        x1, y1, x2, y2 = (float(bbox[k]) for k in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError):
        return None
    if max(x1, y1, x2, y2) > 1.0:
        x1, x2, y2 = x1 / max(frame_w, 1), x2 / max(frame_w, 1), y2 / max(frame_h, 1)
    return (x1 + x2) / 2.0, y2


def _keypoints_array(det: dict):
    raw = det.get("keypoints")
    if raw is None:
        return None
    try:
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1 and arr.size == 51:
            arr = arr.reshape(17, 3)
        return arr if arr.shape == (17, 3) else None
    except (TypeError, ValueError):
        return None


def _hand_at_body(kp, conf_thr: float = 0.3) -> bool:
    """A wrist is inside the waist/pocket area of an upright torso in this
    single frame (same zone concealment_score uses)."""
    kp = np.asarray(kp, float)
    if kp.ndim != 2 or kp.shape[0] <= max(R_HIP, R_WR):
        return False
    if (kp[[L_SH, R_SH, L_HIP, R_HIP], 2] < conf_thr).any():
        return False
    # Back to the camera (no nose/eyes): the hands are hidden in front of the
    # body and always project inside the torso box.
    if kp[0, 2] < conf_thr or max(kp[1, 2], kp[2, 2]) < conf_thr:
        return False
    sh = kp[[L_SH, R_SH], :2].mean(0)
    hip = kp[[L_HIP, R_HIP], :2].mean(0)
    torso = max(float(np.linalg.norm(sh - hip)), 1.0)
    # Side-on: the body box is too thin to tell a hand at the pocket from
    # an arm passing in front of or behind the body.
    if float(_shoulder_width_ratio(kp[L_SH, :2], kp[R_SH, :2], torso)) < SHOPLIFTING_MIN_SHOULDER_RATIO:
        return False
    xs = kp[[L_SH, R_SH, L_HIP, R_HIP], 0]
    x0, x1 = xs.min() + 0.1 * torso, xs.max() - 0.1 * torso
    y0, y1 = sh[1] + SHOPLIFTING_BODY_ZONE_TOP * torso, hip[1] + 0.3 * torso
    # Both hands together in front of the body = holding a product to look
    # at it, not hiding it (concealing is one hand going into a pocket or
    # jacket).
    if (
        kp[L_WR, 2] >= conf_thr and kp[R_WR, 2] >= conf_thr
        and float(np.linalg.norm(kp[L_WR, :2] - kp[R_WR, :2])) < SHOPLIFTING_HANDS_TOGETHER_TORSOS * torso
    ):
        return False
    for w in (L_WR, R_WR):
        wx, wy, wc = kp[w]
        if wc >= conf_thr and x0 <= wx <= x1 and y0 <= wy <= y1:
            return True
    return False


def _face_visible_frac(window, conf_thr: float = 0.3) -> float:
    """Share of frames where the nose and at least one eye are detected
    (COCO keypoints 0-2) -- low when the person faces away."""
    c = np.asarray(window, float)[:, :3, 2]
    return float(((c[:, 0] >= conf_thr) & ((c[:, 1] >= conf_thr) | (c[:, 2] >= conf_thr))).mean())


def _torso_travel(window) -> float:
    """How far the torso centre moved across the window, in torso lengths."""
    xy = clean_xy(window)
    sh = xy[:, [L_SH, R_SH]].mean(1)
    hip = xy[:, [L_HIP, R_HIP]].mean(1)
    center = (sh + hip) / 2
    torso = float(np.median(np.linalg.norm(sh - hip, axis=1)))
    if not np.isfinite(torso) or torso < 1.0:
        return 0.0
    # Furthest distance from the start, not start-to-end: someone walking
    # away and turning back ends near where they began.
    return float(np.nanmax(np.linalg.norm(center - center[0], axis=1))) / torso


def _shoulder_width_ratio(sh_l, sh_r, torso):
    return np.linalg.norm(np.asarray(sh_r) - np.asarray(sh_l), axis=-1) / np.maximum(torso, 1.0)


def _is_turning(window) -> bool:
    """Shoulder width (relative to torso length) swings a lot across the
    window when the person turns around; a hand then sweeps across a
    narrowed body box and looks like a reach-and-hold."""
    xy = clean_xy(window)
    torso = np.linalg.norm(xy[:, [L_SH, R_SH]].mean(1) - xy[:, [L_HIP, R_HIP]].mean(1), axis=1)
    ratio = _shoulder_width_ratio(xy[:, L_SH], xy[:, R_SH], torso)
    ratio = ratio[np.isfinite(ratio)]
    if ratio.size < 2:
        return False
    return float(ratio.max() - ratio.min()) > SHOPLIFTING_MAX_TURN_RATIO or float(ratio.min()) < SHOPLIFTING_MIN_SHOULDER_RATIO


def _bbox_center(det: dict):
    bbox = det.get("bbox") or {}
    try:
        return (float(bbox["x1"]) + float(bbox["x2"])) / 2.0, (float(bbox["y1"]) + float(bbox["y2"])) / 2.0
    except (KeyError, TypeError, ValueError):
        return None


class ShopliftingDetectionPlugin:
    # The shoplifting alert replaces the raw per-person alert.
    suppressed_alert_classes = {"person", "people"}

    def __init__(self) -> None:
        # keyed by (run_id, track_id)
        self._tracks: dict[tuple[str, str], _TrackState] = {}
        # run_id -> [(time, cx, cy)] of recent alerts, for cross-track merging
        self._recent_alerts: dict[str, list] = {}
        self._warned_no_pose: set[str] = set()
        self._incidents: dict[str, retail_counts.IncidentLog] = {}

    def _incident_log(self, run_id: str) -> retail_counts.IncidentLog:
        log = self._incidents.get(run_id)
        if log is None:
            log = self._incidents[run_id] = retail_counts.IncidentLog(ANALYTICS_MODEL_KEY, run_id)
        return log

    def matches(self, use_case: str) -> bool:
        return canonical_use_case(use_case) == USE_CASE_SHOPLIFTING

    def get_flagged_track_ids(self, run_id: str) -> set:
        """Track ids whose most recently scored window is CURRENTLY over the
        concealment threshold, for this run. The overlay renders these in red
        and everyone else's pose skeleton in green (see pipeline.py /
        wginference.py's flagged_track_ids plumbing).

        Deliberately tied to the live per-window score (state.currently_flagged),
        not to whether an alert has fired: the alert path gates on
        SHOPLIFTING_CONFIRM consecutive positive windows and then a cooldown
        before the next alert, both to avoid spamming alerts -- neither has
        anything to do with what's visibly happening on screen right now.
        Coloring by the alert's cooldown instead made someone look flagged for
        the whole cooldown window even after they'd stopped and were just
        standing there -- a literal false positive from the viewer's point of
        view. This should track the gesture, not the alert's rate limit."""
        flagged = set()
        now = time.time()
        for (state_run, track_id), state in self._tracks.items():
            # Red only while the hand is actually at the waist/pocket/bag
            # during a confirmed concealment, not before or after it.
            if state_run != run_id or now >= state.flagged_until or not state.hand_at_body:
                continue
            # Internal keys are str(track_id) (see process()), but
            # wginference.py's tracker output -- and so the track_ids in
            # bbox_to_track_id it matches this set against -- are ints. Cast
            # back so the overlay lookup actually hits instead of silently
            # never matching.
            try:
                flagged.add(int(track_id))
            except (TypeError, ValueError):
                flagged.add(track_id)
        return flagged

    def process(
        self, run_id: str, detections: list[dict], roi_zones, frame_shape: tuple[int, int],
        model_name: str, frame=None, use_case: str = "",
    ) -> None:
        frame_h, frame_w = frame_shape
        now = time.time()
        shelves, exclusions = _split_zones(roi_zones, frame_w, frame_h)
        exit_zones = _named_zones(roi_zones, _EXIT_NAME_HINTS)
        billing_zones = _named_zones(roi_zones, _BILLING_NAME_HINTS)

        people = [d for d in detections if str(d.get("class_name") or "").strip().lower() in ("person", "people")]
        posed = [d for d in people if d.get("track_id") is not None and _keypoints_array(d) is not None]
        if people and not posed and run_id not in self._warned_no_pose:
            self._warned_no_pose.add(run_id)
            logger.warning(
                f"[{run_id}] shoplifting_detection: no person detection has both keypoints and a "
                f"track_id, so nothing can be scored. The deployed network must be a pose model "
                f"with a cv_process tracker stage."
            )

        for det in posed:
            key = (run_id, str(det["track_id"]))
            state = self._tracks.setdefault(key, _TrackState())
            state.last_seen = now
            state.frames_seen += 1
            state.window.append((now, _keypoints_array(det)))
            state.hand_at_body = _hand_at_body(_keypoints_array(det))
            if exit_zones or billing_zones:
                self._check_exit(run_id, key, state, det, exit_zones, billing_zones, frame_w, frame_h, now, frame)

            if len(state.window) < SHOPLIFTING_WINDOW_FRAMES or state.frames_seen % SHOPLIFTING_STRIDE_FRAMES:
                continue
            self._score_window(run_id, key, state, det, shelves, exclusions, now, frame)

        for key in [k for k, s in self._tracks.items() if k[0] == run_id and now - s.last_seen > SHOPLIFTING_TRACK_TTL_SECONDS]:
            del self._tracks[key]

    def _check_exit(self, run_id, key, state, det, exit_zones, billing_zones, frame_w, frame_h, now, frame) -> None:
        foot = _foot_norm(det, frame_w, frame_h)
        if foot is None:
            return
        if any(_point_in_zone_norm(*foot, z) for z in billing_zones):
            state.paid = True
            return
        if not state.shoplifting_detected or state.paid or state.exit_alerted:
            return
        exit_zone = next((z for z in exit_zones if _point_in_zone_norm(*foot, z)), None)
        if exit_zone is None:
            return
        state.exit_alerted = True
        track_id = key[1]
        zname = str(exit_zone.get("roi_name") or "Exit")
        zid = str(exit_zone.get("roi_id") or zname)
        logger.info(f"[{run_id}] shoplifter detected track_id={track_id} at exit {zname!r} without billing")
        _get_alert_executor().submit(
            send_detection_to_django,
            run_id=run_id,
            detection_data={"class_name": EXIT_UNPAID_CLASS_NAME, "confidence": 1.0, "bbox": det.get("bbox")},
            model_name=ANALYTICS_MODEL_KEY,
            camera_id=run_id,
            frame=None if frame is None else frame.copy(),
            alert_title="Shoplifter Leaving Without Billing",
            dedupe_key=f"{run_id}:{EXIT_UNPAID_CLASS_NAME}:{track_id}",
            extra_metadata={"track_id": track_id, "zone": zname, "zone_id": zid, "zone_name": zname,
                            "severity": "Critical"},
        )
        self._incident_log(run_id).point(zid, zname, "exit_unpaid", now, peak=1.0, meta={"track_id": track_id})

    def _score_window(self, run_id, key, state, det, shelves, exclusions, now, frame) -> None:
        times = [t for t, _ in state.window]
        span = times[-1] - times[0]
        fps = (len(times) - 1) / span if span > 0 else SHOPLIFTING_DEFAULT_FPS
        window = np.stack([kp for _, kp in state.window])

        if visible_frac(window) < SHOPLIFTING_MIN_VISIBLE:
            state.positive_windows = 0
            state.currently_flagged = False
            return

        # concealment_score takes one shelf polygon; a reach into any shelf counts.
        score = max(
            concealment_score(
                window, fps, shelf_zone=shelf, exclude_zones=exclusions or None,
                min_hold=SHOPLIFTING_MIN_HOLD_SECONDS, body_zone_top=SHOPLIFTING_BODY_ZONE_TOP,
            )
            for shelf in (shelves or [None])
        )
        if score >= SHOPLIFTING_RULE_THRESHOLD:
            travel, turning = _torso_travel(window), _is_turning(window)
            face = _face_visible_frac(window)
            if travel > SHOPLIFTING_MAX_TRAVEL_TORSOS or face < SHOPLIFTING_MIN_FACE_VISIBLE:
                logger.info(
                    f"[{run_id}] shoplifting candidate rejected: track_id={key[1]} "
                    f"score={score:.2f} travel={travel:.2f} face={face:.2f}"
                )
                score = 0.0
            else:
                logger.info(f"[{run_id}] shoplifting candidate: track_id={key[1]} score={score:.2f} travel={travel:.2f}")
        state.currently_flagged = score >= SHOPLIFTING_RULE_THRESHOLD
        state.positive_windows = state.positive_windows + 1 if state.currently_flagged else 0
        # Red only once confirmed (same rule as the alert), not on one window.
        if state.positive_windows >= SHOPLIFTING_CONFIRM:
            state.flagged_until = now + SHOPLIFTING_FLAG_HOLD_SECONDS
        if (
            state.positive_windows < SHOPLIFTING_ALERT_CONFIRM
            or not state.hand_at_body
            or now - state.last_alert_at <= SHOPLIFTING_COOLDOWN_SECONDS
        ):
            return

        center = _bbox_center(det)
        recent = [a for a in self._recent_alerts.get(run_id, []) if now - a[0] <= SHOPLIFTING_COOLDOWN_SECONDS]
        self._recent_alerts[run_id] = recent
        if center and any(
            (center[0] - cx) ** 2 + (center[1] - cy) ** 2 < SHOPLIFTING_MERGE_DISTANCE_PX ** 2
            for _, cx, cy in recent
        ):
            return

        state.last_alert_at = now
        state.shoplifting_detected = True
        if center:
            recent.append((now, center[0], center[1]))
        track_id = key[1]
        logger.info(f"[{run_id}] shoplifting detected: track_id={track_id} score={score:.2f}")
        _get_alert_executor().submit(
            send_detection_to_django,
            run_id=run_id,
            detection_data={
                "class_name": ALERT_CLASS_NAME,
                "confidence": float(min(1.0, score)),
                "bbox": det.get("bbox"),
            },
            model_name=ANALYTICS_MODEL_KEY,
            camera_id=run_id,
            frame=None if frame is None else frame.copy(),
            alert_title="Shoplifting Detected",
            dedupe_key=f"{run_id}:{ALERT_CLASS_NAME}:{track_id}:{int(now)}",
            extra_metadata={
                "track_id": track_id,
                "rule_score": round(float(score), 2),
                "severity": "High",
            },
        )
        self._incident_log(run_id).point("__full_frame__", "Store", "concealment", now,
                                         peak=float(score), meta={"track_id": track_id})


if __name__ == "__main__":
    import argparse, os
    from retail_inference import RetailInferencePipeline
    parser = argparse.ArgumentParser(description="Standalone Shoplifting Detection (Use Case 1)")
    parser.add_argument("--video", "-v", default="data/retail/usecase1.mp4", help="Video path")
    parser.add_argument("--output", "-o", default="outputs/usecase1_shoplifting.mp4", help="Output path")
    parser.add_argument("--alerts_dir", "-a", default="alerts", help="Directory to save alert snapshots")
    parser.add_argument("--max_frames", "-f", type=int, default=None, help="Max frames")
    args = parser.parse_args()
    if not os.path.exists(args.video) and os.path.exists("data/usecase1.mp4"):
        args.video = "data/usecase1.mp4"
    pipeline = RetailInferencePipeline()
    pipeline.run_shoplifting(args.video, args.output, alerts_dir=args.alerts_dir, max_frames=args.max_frames)

