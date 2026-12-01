# Frame plugin (engine.plugins.FramePlugin) — live people count per zone, with
# an alert every time the count goes up or down.
#
# Zones (standard ROI editor, polygon/rectangle):
#   - a zone whose name contains "ignore", "exclude" or "mask" is an IGNORE
#     area (a TV screen, a poster, a mannequin display): anyone whose box is
#     mostly inside it is never counted.
#   - every other zone is a COUNTING zone, counted on its own.
#   - no counting zone drawn -> the whole frame (minus ignore areas) is one zone.
#
# Not missing anyone: people are tracked on the host (engine.retail_common),
# and a tracked person stays counted for PERSON_HOLD_SECONDS after the
# detector last saw them, so a one-frame miss never changes the count.
# A new count must also hold for OCCUPANCY_STABLE_SECONDS before it is
# accepted, so someone flickering at the zone edge does not alert.
#
# Alerts (class "occupancy_count", one per accepted change):
#   "<zone>: count increased 3 -> 4" / "<zone>: count decreased 4 -> 3"
#   Only changes of at least OCCUPANCY_ALERT_STEP people alert (default 1 =
#   every change). Severity Low, or High while the count is above the zone's
#   max_people ("Alert at" in the ROI editor). Crossing back to or below
#   max_people is reported as "back within capacity".
#
# Analytics (engine.retail_counts, never on the frame path): one sample per
# zone per minute -- average and peak count, seconds over capacity -- plus an
# "over_capacity" incident per breach.

import time
from dataclasses import dataclass

from engine import retail_counts
from engine.alerts import _get_alert_executor, send_detection_to_django
from engine.logging_setup import logger
from engine.retail_common import (
    AMBER, GREEN, RED, MinuteSampler, PeopleView, area_zones, draw_panel, draw_person, draw_zone,
    in_zone, name_has, zone_id, zone_name,
)
from engine.roi import _point_in_zone_norm
from engine.use_cases import USE_CASE_OCCUPANCY, canonical_use_case
from engine.util import _env_float, _env_int

OCCUPANCY_MIN_CONFIDENCE = _env_float("OCCUPANCY_MIN_CONFIDENCE", 0.4)
OCCUPANCY_STABLE_SECONDS = _env_float("OCCUPANCY_STABLE_SECONDS", 1.5)
# A person is counted only once tracked continuously for this long, so someone
# walking past the door, a reflection or a one-off false detection never moves
# the count. Not yet confirmed: drawn amber with their seconds so far.
OCCUPANCY_CONFIRM_SECONDS = _env_float("OCCUPANCY_CONFIRM_SECONDS", 2.5)
OCCUPANCY_ALERT_STEP = max(1, _env_int("OCCUPANCY_ALERT_STEP", 1))
# Minimum gap between two count alerts of one zone; 0 = no limit.
OCCUPANCY_ALERT_MIN_INTERVAL_SECONDS = _env_float("OCCUPANCY_ALERT_MIN_INTERVAL_SECONDS", 0.0)

_IGNORE_HINTS = ("ignore", "exclude", "mask")
_CONTAINMENT_GRID = 4      # 4x4 sample points per detection box
_CONTAINMENT_RATIO = 0.5   # ignored if half the box is inside an ignore area

# Analytics (common/backend/analytics) keys on this literal — keep in sync with
# model_manager.USE_CASE_ANALYTICS_MODEL_KEY.
ANALYTICS_MODEL_KEY = "occupancy_count"
CADENCE_CLASS_NAME = "occupancy_count"


def _mostly_inside_any_zone(box: tuple, zones: list[dict]) -> bool:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    points = [(x1 + w * (i + 0.5) / _CONTAINMENT_GRID, y1 + h * (j + 0.5) / _CONTAINMENT_GRID)
              for i in range(_CONTAINMENT_GRID) for j in range(_CONTAINMENT_GRID)]
    for zone in zones:
        inside = sum(1 for px, py in points if _point_in_zone_norm(px, py, zone))
        if inside / len(points) >= _CONTAINMENT_RATIO:
            return True
    return False


@dataclass
class _ZoneState:
    stable: int | None = None        # accepted count
    alerted: int | None = None       # count of the last alert
    candidate: int | None = None
    candidate_since: float = 0.0
    last_alert_at: float = -1e9
    over_capacity: bool = False


class _RunState:
    def __init__(self, run_id: str) -> None:
        self.people = PeopleView()
        self.zones: dict[str, _ZoneState] = {}
        self.sampler = MinuteSampler(ANALYTICS_MODEL_KEY, run_id, retail_counts.post_sample)
        self.incidents = retail_counts.IncidentLog(ANALYTICS_MODEL_KEY, run_id)
        self.last_t: float | None = None


class OccupancyCountPlugin:
    suppressed_alert_classes = {"person", "people"}
    suppress_generic_overlay = True

    def __init__(self) -> None:
        self._runs: dict[str, _RunState] = {}
        self._first_seen: dict[str, dict] = {}  # run_id -> track_id -> first seen
        self.clock = time.time

    def matches(self, use_case: str) -> bool:
        return canonical_use_case(use_case) == USE_CASE_OCCUPANCY

    def counts(self, run_id: str) -> dict:
        """Accepted count per zone name (for tests and diagnostics)."""
        st = self._runs.get(run_id)
        return {} if st is None else {k: z.stable for k, z in st.zones.items()}

    def process(
        self, run_id: str, detections: list[dict], roi_zones, frame_shape: tuple[int, int],
        model_name: str, frame=None, use_case: str = "",
    ) -> None:
        now = self.clock()
        st = self._runs.get(run_id)
        if st is None:
            st = self._runs[run_id] = _RunState(run_id)
        dt = 0.0 if st.last_t is None else min(5.0, max(0.0, now - st.last_t))
        st.last_t = now

        zones = area_zones(roi_zones)
        ignore = [z for z in zones if name_has(z, _IGNORE_HINTS)]
        counting = [z for z in zones if not name_has(z, _IGNORE_HINTS)] or [{}]

        tracked = [p for p in st.people.update(detections, frame_shape, now, OCCUPANCY_MIN_CONFIDENCE)
                   if not (ignore and _mostly_inside_any_zone(p.box, ignore))]
        # Confirmation: first time each track was seen; forget tracks that are gone.
        first_seen = self._first_seen.setdefault(run_id, {})
        live_ids = {p.track_id for p in tracked}
        for tid in [t for t in first_seen if t not in live_ids]:
            del first_seen[tid]
        for p in tracked:
            first_seen.setdefault(p.track_id, now)
        people = [p for p in tracked if now - first_seen[p.track_id] >= OCCUPANCY_CONFIRM_SECONDS]
        pending = [p for p in tracked if now - first_seen[p.track_id] < OCCUPANCY_CONFIRM_SECONDS]

        panel = []
        counted_ids: set = set()
        for zone in counting:
            zid, zname = zone_id(zone), zone_name(zone)
            members = [p for p in people if in_zone(p.box, zone)]
            counted_ids.update(p.track_id for p in members)
            count = len(members)
            zs = st.zones.setdefault(zid, _ZoneState())
            try:
                capacity = int(zone.get("max_people") or 0) if zone else 0
            except (TypeError, ValueError):
                capacity = 0
            self._update_zone(run_id, st, zs, zid, zname, count, capacity, now, frame)
            shown = zs.stable if zs.stable is not None else count
            over = bool(capacity) and shown > capacity
            st.sampler.observe(zid, zname, now, dt, avg={"count_avg": shown}, peak={"count_max": shown, "capacity": capacity},
                               add={"over_capacity_s": dt if over else 0.0})
            color = RED if over else GREEN
            cap_txt = f"/{capacity}" if capacity else ""
            draw_zone(frame, zone, color, f"{zname}: {shown}{cap_txt}")
            panel.append((f"{zname}: {shown}{cap_txt}" + ("  OVER CAPACITY" if over else ""), color))

        for zone in ignore:
            draw_zone(frame, zone, AMBER, f"{zone_name(zone)} (ignored)")
        for p in people:
            if p.track_id in counted_ids:
                draw_person(frame, p.box, f"#{p.track_id % 1000}", GREEN)
        for p in pending:
            draw_person(frame, p.box, f"{now - first_seen[p.track_id]:.1f}s", AMBER)
        if frame is not None:
            draw_panel(frame, [("Occupancy", (255, 255, 255))] + panel)

    def _update_zone(self, run_id, st, zs: _ZoneState, zid, zname, count, capacity, now, frame) -> None:
        if zs.stable is None:
            # First reading becomes the baseline silently; only real changes alert.
            if zs.candidate != count:
                zs.candidate, zs.candidate_since = count, now
            if now - zs.candidate_since >= OCCUPANCY_STABLE_SECONDS or count == 0:
                zs.stable = zs.alerted = count
            return
        if count == zs.stable:
            zs.candidate = None
            return
        if zs.candidate != count:
            zs.candidate, zs.candidate_since = count, now
        if now - zs.candidate_since < OCCUPANCY_STABLE_SECONDS:
            return
        prev, zs.stable, zs.candidate = zs.stable, count, None
        logger.info(f"[{run_id}] occupancy in {zname!r}: {prev} -> {count}")

        over = bool(capacity) and count > capacity
        if over and not zs.over_capacity:
            st.incidents.open(zid, zname, "over_capacity", now, peak=count, meta={"capacity": capacity})
        elif over:
            st.incidents.bump(zid, "over_capacity", count)
        elif zs.over_capacity:
            st.incidents.close(zid, "over_capacity", now)
        crossed = over != zs.over_capacity
        zs.over_capacity = over

        if abs(count - (zs.alerted or 0)) < OCCUPANCY_ALERT_STEP and not crossed:
            return
        if now - zs.last_alert_at < OCCUPANCY_ALERT_MIN_INTERVAL_SECONDS and not crossed:
            return
        direction = "increased" if count > (zs.alerted or 0) else "decreased"
        title = f"{zname}: count {direction} {zs.alerted} → {count}"
        if over:
            title += f" (over capacity {capacity})"
        elif crossed:
            title += f" (back within capacity {capacity})"
        self._send(run_id, zid, zname, title, count, zs.alerted, capacity, "High" if over else "Low", frame, now)
        zs.alerted = count
        zs.last_alert_at = now

    def _send(self, run_id, zid, zname, title, count, previous, capacity, severity, frame, now) -> None:
        _get_alert_executor().submit(
            send_detection_to_django,
            run_id=run_id,
            detection_data={"class_name": CADENCE_CLASS_NAME, "confidence": 1.0},
            model_name=ANALYTICS_MODEL_KEY,
            camera_id=run_id,
            frame=None if frame is None else frame.copy(),
            alert_title=title,
            dedupe_key=f"{run_id}:{CADENCE_CLASS_NAME}:{zid}:{int(now * 1000)}",
            extra_metadata={
                "zone": zname,
                "zone_id": zid,
                "zone_name": zname,
                "current_count": count,
                "previous_count": previous,
                "total_count": count,
                "capacity": capacity or None,
                "severity": severity,
            },
        )


if __name__ == "__main__":
    import argparse, os
    from retail_inference import RetailInferencePipeline
    parser = argparse.ArgumentParser(description="Standalone Occupancy Count Monitoring (Use Case 4)")
    parser.add_argument("--video", "-v", default="data/retail/usecase-4 shop.mp4", help="Video path")
    parser.add_argument("--output", "-o", default="outputs/usecase4_occupancy.mp4", help="Output path")
    parser.add_argument("--alerts_dir", "-a", default="alerts", help="Directory to save alert snapshots")
    parser.add_argument("--max_occupancy", "-l", type=int, default=5, help="Capacity limit for alerts")
    parser.add_argument("--max_frames", "-f", type=int, default=None, help="Max frames")
    args = parser.parse_args()
    if not os.path.exists(args.video) and os.path.exists("data/usecase-4 shop.mp4"):
        args.video = "data/usecase-4 shop.mp4"
    pipeline = RetailInferencePipeline()
    pipeline.run_occupancy(args.video, args.output, alerts_dir=args.alerts_dir, max_occupancy_limit=args.max_occupancy, max_frames=args.max_frames)

