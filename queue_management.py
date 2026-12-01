# Frame plugin (engine.plugins.FramePlugin) — queue length and average wait time
# for people standing in a queue zone (e.g. the line at a billing counter).
#
# Ported from queue_management.py (the standalone ultralytics script): a tracked
# person is "in the queue" while ANY part of their box touches the zone, their
# wait is measured from the first frame they were in it, and the zone alerts
# when the line is too long or the average wait too high.
#
# Zone requirement: draw one or more polygon/rectangle zones with the standard
# ROI editor. No zone drawn -> the whole frame is the queue. Zones carry the
# generic alert_mode; routing to this plugin is by use_case only (one use_case
# per camera), so the zone mode never has to tell modules apart.
#
# Thresholds: a zone's own max_people (set while drawing the ROI, see
# RoiOverlay's "Alert at" control for the queue use_case) is the queue-length
# breach threshold; unset falls back to QUEUE_MAX_LENGTH. The wait limit is
# QUEUE_MAX_WAIT_SECONDS (env only).
#
# Headcount alerting is a single edge-triggered breach, not a fixed 1/2/3+
# ladder: with the threshold set to N, the queue must have MORE than N people
# for "Queue Over Limit" to fire (threshold=2 -> alert at 3, threshold=1 ->
# alert at 2) -- it does not re-fire while the breach continues (e.g. 3 -> 4
# people does not re-alert). A separate "Queue Empty" alert fires whenever the
# zone drops from having people to having none, independent of the threshold,
# so an operator always hears about the queue clearing out even if it never
# breached. This is on top of (not a replacement for) the separate long-wait
# alert below.
#
# The long-wait alert is unchanged: edge-triggered "queue_too_long"/
# "queue_cleared" when average wait crosses QUEUE_MAX_WAIT_SECONDS, tracked
# independently of the headcount breach so the two don't fight over one
# alert_active flag.
#
# Per-person wait: people are tracked on the host (engine.retail_common), so
# wait times work on the compiled people_base network that has no tracker
# stage. Every person gets their own timer from the moment they enter the
# zone -- with 10 waiting, the 11th starts at 0s while the others keep
# counting. The Live View shows each person's seconds next to their box.
# Anyone waiting longer than QUEUE_PERSON_MAX_WAIT_SECONDS raises one
# "queue_person_wait_long" alert (once per person).
#
# Analytics (engine.retail_counts, never on the frame path): one sample per
# zone per minute (queue length avg/max, average/longest wait, people served
# and their total wait) plus "over_limit" and "long_wait" incidents.

import time
from dataclasses import dataclass, field

from engine import retail_counts
from engine.alerts import _get_alert_executor, send_detection_to_django
from engine.logging_setup import logger
from engine.retail_common import (
    AMBER, GREEN, RED, MinuteSampler, PeopleView, draw_panel, draw_person, draw_zone,
)
from engine.roi import _bbox_from_detection, _point_in_zone_norm, _valid_roi_zones
from engine.use_cases import USE_CASE_QUEUE, canonical_use_case
from engine.util import _env_float, _env_int

QUEUE_MAX_LENGTH = _env_int("QUEUE_MAX_LENGTH", 5)
QUEUE_MAX_WAIT_SECONDS = _env_float("QUEUE_MAX_WAIT_SECONDS", 120.0)
QUEUE_MIN_CONFIDENCE = _env_float("QUEUE_MIN_CONFIDENCE", 0.4)
# One person waiting longer than this -> one "queue_person_wait_long" alert.
QUEUE_PERSON_MAX_WAIT_SECONDS = _env_float("QUEUE_PERSON_MAX_WAIT_SECONDS", QUEUE_MAX_WAIT_SECONDS)
# Per-person wait reminders: each person in the queue raises an alert after
# this many seconds, and again every this-many seconds while still waiting
# (30 s, 60 s, 90 s, ...), each person on their own timer.
QUEUE_PERSON_WAIT_STEP_SECONDS = _env_float("QUEUE_PERSON_WAIT_STEP_SECONDS", 30.0)
# Queue-count alerts: announce every change of the number of people waiting
# ("3 people waiting") once the new count has held this long -- the detector
# flickers by one or two as people move, which would otherwise alert every second.
QUEUE_COUNT_ALERTS = _env_float("QUEUE_COUNT_ALERTS", 1.0) > 0
QUEUE_COUNT_STABLE_SECONDS = _env_float("QUEUE_COUNT_STABLE_SECONDS", 5.0)
# A track missing for longer than this has left the queue; its wait timer is
# dropped so a recycled tracker id starts from zero.
QUEUE_TRACK_TTL_SECONDS = _env_float("QUEUE_TRACK_TTL_SECONDS", 3.0)
# A headcount condition (over limit / occupied / empty) must hold continuously
# for this long before it counts, so someone just walking through a zone
# never raises an alert. Time-based rather than per-person because the
# deployed queue networks have no tracker stage (track_id is None).
QUEUE_DWELL_SECONDS = _env_float("QUEUE_DWELL_SECONDS", 2.0)
# The detector misses a person for a frame or two now and then; a condition
# that lapses for no longer than this keeps its dwell timer running.
QUEUE_DROPOUT_GRACE_SECONDS = _env_float("QUEUE_DROPOUT_GRACE_SECONDS", 0.5)
# Share of a person's lower-body box that must overlap a zone for them to
# count as in it (when neither their foot point nor centre is inside).
QUEUE_MIN_LOWER_BODY_OVERLAP = _env_float("QUEUE_MIN_LOWER_BODY_OVERLAP", 0.15)
_OVERLAP_GRID = 8

# Must match model_manager.USE_CASE_ANALYTICS_MODEL_KEY[USE_CASE_QUEUE].
ANALYTICS_MODEL_KEY = "queue_management"

ALERT_CLASS_NAME = "queue_too_long"
CLEARED_CLASS_NAME = "queue_cleared"

QUEUE_HEADCOUNT_ALERT_CLASS_NAME = "queue_over_limit"
QUEUE_HEADCOUNT_CLEARED_CLASS_NAME = "queue_empty"
PERSON_WAIT_CLASS_NAME = "queue_person_wait_long"
QUEUE_COUNT_CLASS_NAME = "queue_count"


@dataclass
class _ZoneState:
    # track_id -> first time seen inside the zone / last time seen inside it.
    entered_at: dict = field(default_factory=dict)
    last_seen: dict = field(default_factory=dict)
    alert_active: bool = False
    # Whether the zone had at least one person in it as of the last frame --
    # drives the edge-triggered "Queue Empty" alert (True -> False).
    had_people: bool = False
    # Highest over-limit headcount already alerted for; 0 when not breached.
    # A sustained count above this fires a new alert.
    alerted_level: int = 0
    # level N -> when "at least N people in the zone" started holding, and
    # the last frame it held (for the dropout grace). Level 0 is "empty".
    level_since: dict = field(default_factory=dict)
    level_seen: dict = field(default_factory=dict)
    logged_count: int = 0
    # track id -> how many wait steps (30 s each) have been alerted already.
    wait_alerted: dict = field(default_factory=dict)
    # Count announcements: the candidate count, since when it has held, and
    # the last count announced.
    count_candidate: int = -1
    count_since: float = 0.0
    announced_count: int = 0
    over_limit_open: bool = False


def _box_overlaps_zone(bbox_norm: tuple, zone: dict) -> bool:
    # Foot point (bottom-centre of the box) is where a person actually stands
    # on the floor, so it's what "inside the queue zone" should mean. The
    # centre point is included too, as a fallback for a foot point briefly
    # clipped out of frame. Deliberately NOT the 9-corner/edge probe the
    # billing/intrusion plugins' older sibling used: for a queue zone, which
    # is typically a thin strip or wedge running away from the camera, a
    # tall person's bounding-box CORNER can dip into the zone's edge while
    # the person is standing well outside it (e.g. reaching toward a shelf
    # next to the line) -- that false-positives a headcount bump. The foot
    # point doesn't have that failure mode: it's where the person is
    # actually standing, not an artifact of box aspect ratio.
    x1, y1, x2, y2 = bbox_norm
    foot = ((x1 + x2) / 2.0, y2)
    center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    if _point_in_zone_norm(*foot, zone) or _point_in_zone_norm(*center, zone):
        return True
    # Queue zones are often thin strips along a counter, so a person standing
    # in one can have both points just past its edge. Also count them when
    # enough of their lower body (where they stand) overlaps the zone.
    top = (y1 + y2) / 2.0
    n = _OVERLAP_GRID
    inside = sum(
        _point_in_zone_norm(x1 + (x2 - x1) * (i + 0.5) / n, top + (y2 - top) * (j + 0.5) / n, zone)
        for i in range(n) for j in range(n)
    )
    return inside / (n * n) >= QUEUE_MIN_LOWER_BODY_OVERLAP


def _bbox_norm(det: dict, frame_w: int, frame_h: int):
    bbox = _bbox_from_detection(det)
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    if max(x1, y1, x2, y2) > 1.0:
        x1, x2 = x1 / max(frame_w, 1), x2 / max(frame_w, 1)
        y1, y2 = y1 / max(frame_h, 1), y2 / max(frame_h, 1)
    return x1, y1, x2, y2


class QueueManagementPlugin:
    # The queue alert replaces the raw per-person alert.
    suppressed_alert_classes = {"person", "people"}
    suppress_generic_overlay = True

    def __init__(self) -> None:
        # keyed by (run_id, zone_id)
        self._states: dict[tuple[str, str], _ZoneState] = {}
        self._views: dict[str, PeopleView] = {}
        self._samplers: dict[str, MinuteSampler] = {}
        self._incidents: dict[str, retail_counts.IncidentLog] = {}
        self._last_t: dict[str, float] = {}
        self.clock = time.time

    def waits(self, run_id: str, zone_id: str) -> dict:
        """track_id -> seconds waited so far, for people in the zone now."""
        st = self._states.get((run_id, zone_id))
        if st is None:
            return {}
        now = self.clock()
        return {t: now - st.entered_at[t] for t in st.entered_at}

    def matches(self, use_case: str) -> bool:
        return canonical_use_case(use_case) == USE_CASE_QUEUE

    def _send(
        self, run_id: str, zone_id: str, zone_name: str, class_name: str, title: str,
        frame, severity: str, queue_length: int, avg_wait: float, reason: str, extra: dict = None,
    ) -> None:
        _get_alert_executor().submit(
            send_detection_to_django,
            run_id=run_id,
            detection_data={"class_name": class_name, "confidence": 1.0},
            model_name=ANALYTICS_MODEL_KEY,
            camera_id=run_id,
            frame=None if frame is None else frame.copy(),
            alert_title=title,
            dedupe_key=f"{run_id}:{class_name}:{zone_id}:{int(self.clock() * 1000)}",
            extra_metadata={
                "zone": zone_name,
                "zone_id": zone_id,
                "zone_name": zone_name,
                "queue_length": queue_length,
                "avg_wait_seconds": round(avg_wait, 1),
                "reason": reason,
                "severity": severity,
                **(extra or {}),
            },
        )

    def process(
        self, run_id: str, detections: list[dict], roi_zones, frame_shape: tuple[int, int],
        model_name: str, frame=None, use_case: str = "",
    ) -> None:
        zones = [z for z in _valid_roi_zones(roi_zones) if z.get("type") in ("polygon", "rectangle")]
        if not zones:
            zones = [{}]

        now = self.clock()
        dt = min(5.0, max(0.0, now - self._last_t.get(run_id, now)))
        self._last_t[run_id] = now
        view = self._views.setdefault(run_id, PeopleView())
        sampler = self._samplers.get(run_id)
        if sampler is None:
            sampler = self._samplers[run_id] = MinuteSampler(ANALYTICS_MODEL_KEY, run_id, retail_counts.post_sample)
        incidents = self._incidents.get(run_id)
        if incidents is None:
            incidents = self._incidents[run_id] = retail_counts.IncidentLog(ANALYTICS_MODEL_KEY, run_id)

        # Host-tracked people: stable ids even when the network has no tracker,
        # and a short hold-over so a missed frame does not reset anyone's timer.
        people = view.update(detections, frame_shape, now, QUEUE_MIN_CONFIDENCE)
        panel = []
        in_any_zone: dict[int, float] = {}

        for zone in zones:
            whole_frame = not zone
            zone_name = "Full frame" if whole_frame else zone.get("roi_name") or "ROI"
            zone_id = "__full_frame__" if whole_frame else str(zone.get("roi_id") or zone_name)

            state = self._states.setdefault((run_id, zone_id), _ZoneState())

            members = [p for p in people if whole_frame or _box_overlaps_zone(p.box, zone)]
            queue_length = len(members)
            in_queue_tracked: set[str] = set()
            for p in members:
                tid = str(p.track_id)
                in_queue_tracked.add(tid)
                state.entered_at.setdefault(tid, now)
                state.last_seen[tid] = now

            # People gone longer than the TTL have left the queue: their wait
            # is final and counts as "served" for analytics.
            served, served_wait = 0, 0.0
            for tid in [t for t, seen in state.last_seen.items() if now - seen > QUEUE_TRACK_TTL_SECONDS]:
                entered = state.entered_at.pop(tid, None)
                last = state.last_seen.pop(tid, None)
                state.wait_alerted.pop(tid, None)
                if entered is not None and last is not None:
                    served += 1
                    served_wait += max(0.0, last - entered)

            waits = {t: now - state.entered_at[t] for t in in_queue_tracked if t in state.entered_at}
            avg_wait = sum(waits.values()) / len(waits) if waits else 0.0
            max_wait = max(waits.values(), default=0.0)

            try:
                max_len = int(zone.get("max_people") or 0) or QUEUE_MAX_LENGTH
            except (TypeError, ValueError):
                max_len = QUEUE_MAX_LENGTH

            # ── Headcount. Every count must hold for QUEUE_DWELL_SECONDS
            # before it counts, so people walking through never alert.
            # Tracked per level ("at least N people"), with a short dropout
            # grace so a missed detection for a frame doesn't reset a timer.
            held_levels = [0] if queue_length == 0 else range(1, queue_length + 1)
            for level in held_levels:
                state.level_since.setdefault(level, now)
                state.level_seen[level] = now
            for level in [lv for lv, seen in state.level_seen.items()
                          if now - seen > QUEUE_DROPOUT_GRACE_SECONDS]:
                state.level_since.pop(level, None)
                state.level_seen.pop(level, None)

            sustained = [lv for lv, since in state.level_since.items()
                         if now - since >= QUEUE_DWELL_SECONDS]
            sustained_count = max((lv for lv in sustained if lv > 0), default=0)
            if sustained_count != state.logged_count:
                logger.info(
                    f"[{run_id}] queue count in {zone_name!r}: {sustained_count} "
                    f"(limit {max_len}, this frame {queue_length})"
                )
                state.logged_count = sustained_count

            # 1) Over limit: alert each time the sustained count reaches a new
            #    value above the limit (limit 2 -> alert at 3, again at 4, ...).
            #    Dropping back lowers the mark so rising again re-alerts.
            if not QUEUE_COUNT_ALERTS and sustained_count > max_len and sustained_count > state.alerted_level:
                logger.info(
                    f"[{run_id}] queue headcount over limit in {zone_name!r}: "
                    f"{sustained_count} (limit {max_len})"
                )
                self._send(run_id, zone_id, zone_name, QUEUE_HEADCOUNT_ALERT_CLASS_NAME,
                           f"{zone_name}: {sustained_count} people in queue (limit {max_len})",
                           frame, "High", sustained_count, avg_wait, "headcount")
                state.alerted_level = sustained_count
            elif not any(lv > max_len for lv in state.level_since):
                state.alerted_level = 0
            elif state.alerted_level > max_len and state.alerted_level not in state.level_since:
                state.alerted_level = max(lv for lv in state.level_since)

            # 1b) Count announcements: every change in the number of people
            #     waiting ("2 people waiting", "3 people waiting", ...), once
            #     the new count has held QUEUE_COUNT_STABLE_SECONDS. Over the
            #     limit it is sent as the High "queue_over_limit" alert. A drop
            #     to zero is the "queue empty" alert below.
            if QUEUE_COUNT_ALERTS:
                if sustained_count != state.count_candidate:
                    state.count_candidate, state.count_since = sustained_count, now
                elif (sustained_count > 0 and sustained_count != state.announced_count
                      and now - state.count_since >= QUEUE_COUNT_STABLE_SECONDS):
                    over = sustained_count > max_len
                    noun = "person" if sustained_count == 1 else "people"
                    title = f"{zone_name}: {sustained_count} {noun} waiting"
                    if over:
                        title += f" (limit {max_len})"
                    logger.info(f"[{run_id}] {title}")
                    self._send(run_id, zone_id, zone_name,
                               QUEUE_HEADCOUNT_ALERT_CLASS_NAME if over else QUEUE_COUNT_CLASS_NAME,
                               title, frame, "High" if over else "Low", sustained_count, avg_wait,
                               "headcount" if over else "count")
                    state.announced_count = sustained_count
                if sustained_count == 0 and now - state.count_since >= QUEUE_COUNT_STABLE_SECONDS:
                    state.announced_count = 0

            # One "over_limit" incident per breach, for analytics.
            breach = sustained_count > max_len
            if breach and not state.over_limit_open:
                state.over_limit_open = True
                incidents.open(zone_id, zone_name, "over_limit", now, peak=sustained_count,
                               meta={"limit": max_len})
            elif breach:
                incidents.bump(zone_id, "over_limit", sustained_count)
            elif state.over_limit_open and not any(lv > max_len for lv in state.level_since):
                state.over_limit_open = False
                incidents.close(zone_id, "over_limit", now)

            # 2) "Queue empty": the zone had people (sustained) and has now
            #    been empty for the dwell time, regardless of the limit.
            if sustained_count > 0:
                has_people = True
            elif 0 in sustained:
                has_people = False
            else:
                has_people = state.had_people
            if state.had_people and not has_people:
                logger.info(f"[{run_id}] queue in {zone_name!r} empty again")
                self._send(run_id, zone_id, zone_name, QUEUE_HEADCOUNT_CLEARED_CLASS_NAME,
                           f"{zone_name}: queue empty", frame, "Low", queue_length, avg_wait, "recovered")
            state.had_people = has_people

            # 3) Long-wait alert on the AVERAGE wait, edge-triggered and
            #    tracked independently of the headcount breach above.
            too_slow = avg_wait > QUEUE_MAX_WAIT_SECONDS

            if too_slow and not state.alert_active:
                state.alert_active = True
                logger.info(
                    f"[{run_id}] queue avg wait breach in {zone_name!r}: "
                    f"avg_wait={avg_wait:.0f}s (limit {QUEUE_MAX_WAIT_SECONDS:.0f}s)"
                )
                self._send(run_id, zone_id, zone_name, ALERT_CLASS_NAME, "Queue Too Long",
                           frame, "High", queue_length, avg_wait, "avg_wait")
                incidents.open(zone_id, zone_name, "long_wait", now, peak=avg_wait)
            elif too_slow:
                incidents.bump(zone_id, "long_wait", avg_wait)
            elif state.alert_active:
                state.alert_active = False
                logger.info(f"[{run_id}] queue in {zone_name!r} back within wait-time limits")
                self._send(run_id, zone_id, zone_name, CLEARED_CLASS_NAME, "Queue Cleared",
                           frame, "Low", queue_length, avg_wait, "recovered")
                incidents.close(zone_id, "long_wait", now)

            # 4) Per-person wait reminders: each person alerts at 30 s, then
            #    every further 30 s while still waiting (30, 60, 90 s, ...).
            #    "Person N" is their place in the queue (1 = waiting longest).
            step = QUEUE_PERSON_WAIT_STEP_SECONDS
            order = sorted(waits, key=lambda t: state.entered_at[t])
            for position, tid in enumerate(order, start=1):
                wait = waits[tid]
                steps = int(wait // step) if step > 0 else 0
                if steps >= 1 and steps > state.wait_alerted.get(tid, 0):
                    state.wait_alerted[tid] = steps
                    waited = int(steps * step)
                    logger.info(f"[{run_id}] person {position} (track {tid}) waiting {waited}s in {zone_name!r}")
                    self._send(run_id, zone_id, zone_name, PERSON_WAIT_CLASS_NAME,
                               f"{zone_name}: person {position} waiting {waited}s ({queue_length} in queue)",
                               frame, "High" if waited >= 3 * step else "Medium",
                               queue_length, avg_wait, "person_wait",
                               extra={"track_id": tid, "queue_position": position,
                                      "wait_seconds": round(wait, 1)})

            sampler.observe(
                zone_id, zone_name, now, dt,
                avg={"queue_avg": queue_length, "wait_avg": avg_wait},
                peak={"queue_max": queue_length, "wait_max": max_wait, "limit": max_len},
                add={"served": served, "served_wait_s": served_wait},
            )
            for p in members:
                w = waits.get(str(p.track_id), 0.0)
                in_any_zone[p.track_id] = max(in_any_zone.get(p.track_id, 0.0), w)

            color = RED if (breach or too_slow) else GREEN
            if not whole_frame:
                draw_zone(frame, zone, color, f"{zone_name}: {queue_length}/{max_len}")
            panel.append((f"{zone_name}: {queue_length} in queue  avg {int(avg_wait)}s  "
                          f"max {int(max_wait)}s", color))

        if frame is not None:
            for p in people:
                if p.track_id not in in_any_zone:
                    continue
                w = in_any_zone[p.track_id]
                if w >= 2 * QUEUE_PERSON_WAIT_STEP_SECONDS:
                    color = RED
                elif w >= QUEUE_PERSON_WAIT_STEP_SECONDS:
                    color = AMBER
                else:
                    color = GREEN
                draw_person(frame, p.box, f"{int(w)}s", color)
            draw_panel(frame, [("Queue", (255, 255, 255))] + panel)


if __name__ == "__main__":
    import argparse, os
    from retail_inference import RetailInferencePipeline
    parser = argparse.ArgumentParser(description="Standalone Queue Management (Use Case 2)")
    parser.add_argument("--video", "-v", default="data/retail/usecase-2 billing .mp4", help="Video path")
    parser.add_argument("--output", "-o", default="outputs/usecase2_queue_management.mp4", help="Output path")
    parser.add_argument("--alerts_dir", "-a", default="alerts", help="Directory to save alert snapshots")
    parser.add_argument("--max_wait_seconds", type=float, default=30.0, help="Customer wait time alert threshold in seconds (default: 30.0)")
    parser.add_argument("--max_frames", "-f", type=int, default=None, help="Max frames")
    args = parser.parse_args()
    if not os.path.exists(args.video) and os.path.exists("data/usecase-2 billing .mp4"):
        args.video = "data/usecase-2 billing .mp4"
    pipeline = RetailInferencePipeline()
    pipeline.run_queue_management(
        args.video,
        args.output,
        alerts_dir=args.alerts_dir,
        max_wait_seconds=args.max_wait_seconds,
        max_frames=args.max_frames,
    )

