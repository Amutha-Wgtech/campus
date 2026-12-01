# Frame plugin (engine.plugins.FramePlugin) — billing / cash counter monitoring.
#
# Zones (standard ROI editor, polygon/rectangle), told apart by name:
#   - CASHIER zone: name contains "cashier", "staff", "counter" or "till" --
#     where the cashier stands behind the counter.
#   - CUSTOMER zone: name contains "customer", "queue" or "billing" -- where
#     customers stand to pay.
#   - Neither kind drawn (or only unnamed zones): every zone is a station, and
#     the plugin behaves as before -- "unattended" when nobody is in it for
#     BILLING_UNATTENDED_SECONDS, "attended" when someone returns.
#
# With a cashier zone and a customer zone (two-zone mode) the alerts are:
#   billing_unattended_customers_waiting (High)
#       the cashier zone has been empty for BILLING_UNATTENDED_SECONDS while
#       at least one customer is in the customer zone.
#   billing_cashier_away (Medium)
#       the cashier zone has been empty for BILLING_CASHIER_AWAY_SECONDS,
#       customers or not.
#   billing_customer_wait_long (Medium)
#       one customer has stood in the customer zone for longer than
#       BILLING_CUSTOMER_WAIT_SECONDS (once per customer).
#   billing_station_attended (Low)
#       the cashier is back -- clears the two cashier alerts above.
#
# People are tracked on the host (engine.retail_common) with a short hold-over,
# so a one-frame detector miss neither empties the counter nor resets a
# customer's wait timer. All thresholds are env-configurable.
#
# Analytics (engine.retail_counts, never on the frame path): per cashier zone
# per minute -- seconds unattended, seconds unattended with customers waiting,
# customers (avg/max), longest customer wait -- plus an incident per episode.

import time
from dataclasses import dataclass, field

from engine import retail_counts
from engine.alerts import _get_alert_executor, send_detection_to_django
from engine.logging_setup import logger
from engine.retail_common import (
    AMBER, GREEN, RED, MinuteSampler, PeopleView, area_zones, draw_panel, draw_person, draw_zone,
    in_zone, name_has, zone_id, zone_name,
)
from engine.use_cases import USE_CASE_BILLING, canonical_use_case
from engine.util import _env_float

BILLING_UNATTENDED_SECONDS = _env_float("BILLING_UNATTENDED_SECONDS", 10.0)
BILLING_CASHIER_AWAY_SECONDS = _env_float("BILLING_CASHIER_AWAY_SECONDS", 60.0)
BILLING_CUSTOMER_WAIT_SECONDS = _env_float("BILLING_CUSTOMER_WAIT_SECONDS", 120.0)
BILLING_MIN_CONFIDENCE = _env_float("BILLING_MIN_CONFIDENCE", 0.4)

# Must match model_manager.USE_CASE_ANALYTICS_MODEL_KEY[USE_CASE_BILLING].
ANALYTICS_MODEL_KEY = "billing_station"

UNATTENDED_CLASS_NAME = "billing_station_unattended"
ATTENDED_CLASS_NAME = "billing_station_attended"
UNATTENDED_WAITING_CLASS_NAME = "billing_unattended_customers_waiting"
CASHIER_AWAY_CLASS_NAME = "billing_cashier_away"
CUSTOMER_WAIT_CLASS_NAME = "billing_customer_wait_long"

_CASHIER_HINTS = ("cashier", "staff", "counter", "till")
_CUSTOMER_HINTS = ("customer", "queue", "billing")


@dataclass
class _StationState:
    empty_since: float | None = None
    alert_active: bool = False           # station mode: unattended alert open
    waiting_alert: bool = False          # two-zone: unattended while customers wait
    away_alert: bool = False             # two-zone: cashier away too long
    # customer track id -> first seen in the customer zone / last seen there
    customer_since: dict = field(default_factory=dict)
    customer_seen: dict = field(default_factory=dict)
    wait_alerted: set = field(default_factory=set)


class _RunState:
    def __init__(self, run_id: str) -> None:
        self.people = PeopleView()
        self.sampler = MinuteSampler(ANALYTICS_MODEL_KEY, run_id, retail_counts.post_sample)
        self.incidents = retail_counts.IncidentLog(ANALYTICS_MODEL_KEY, run_id)
        self.last_t: float | None = None


class BillingStationPlugin:
    # The attendance alerts replace the raw per-person alert.
    suppressed_alert_classes = {"person", "people"}
    suppress_generic_overlay = True

    def __init__(self) -> None:
        # keyed by (run_id, zone_id)
        self._states: dict[tuple[str, str], _StationState] = {}
        self._runs: dict[str, _RunState] = {}
        self.clock = time.time

    def matches(self, use_case: str) -> bool:
        return canonical_use_case(use_case) == USE_CASE_BILLING

    def _send(
        self, run_id: str, zid: str, zname: str, class_name: str, title: str,
        frame, severity: str, count: int, empty_for: float, extra: dict = None,
    ) -> None:
        _get_alert_executor().submit(
            send_detection_to_django,
            run_id=run_id,
            detection_data={"class_name": class_name, "confidence": 1.0},
            model_name=ANALYTICS_MODEL_KEY,
            camera_id=run_id,
            frame=None if frame is None else frame.copy(),
            alert_title=title,
            dedupe_key=f"{run_id}:{class_name}:{zid}:{int(self.clock() * 1000)}",
            extra_metadata={
                "zone": zname,
                "zone_id": zid,
                "zone_name": zname,
                "people_count": count,
                "unattended_seconds": round(empty_for, 1),
                "severity": severity,
                **(extra or {}),
            },
        )

    def process(
        self, run_id: str, detections: list[dict], roi_zones, frame_shape: tuple[int, int],
        model_name: str, frame=None, use_case: str = "",
    ) -> None:
        now = self.clock()
        run = self._runs.get(run_id)
        if run is None:
            run = self._runs[run_id] = _RunState(run_id)
        dt = 0.0 if run.last_t is None else min(5.0, max(0.0, now - run.last_t))
        run.last_t = now

        people = run.people.update(detections, frame_shape, now, BILLING_MIN_CONFIDENCE)
        zones = area_zones(roi_zones)
        cashier_zones = [z for z in zones if name_has(z, _CASHIER_HINTS)]
        customer_zones = [z for z in zones if name_has(z, _CUSTOMER_HINTS) and z not in cashier_zones]

        if cashier_zones and customer_zones:
            self._two_zone(run_id, run, people, cashier_zones, customer_zones, now, dt, frame)
        else:
            self._station_mode(run_id, run, people, zones or [{}], now, dt, frame)

    # ------------------------------------------------------------------ station mode
    def _station_mode(self, run_id, run: _RunState, people, zones, now, dt, frame) -> None:
        panel = []
        for zone in zones:
            zid, zname = zone_id(zone), zone_name(zone)
            state = self._states.setdefault((run_id, zid), _StationState())
            members = [p for p in people if in_zone(p.box, zone)]
            count = len(members)

            if count > 0:
                state.empty_since = None
                if state.alert_active:
                    state.alert_active = False
                    logger.info(f"[{run_id}] billing station {zname!r} attended again ({count})")
                    self._send(run_id, zid, zname, ATTENDED_CLASS_NAME,
                               "Billing Station Attended", frame, "Low", count, 0.0)
                    run.incidents.close(zid, "unattended", now)
            else:
                if state.empty_since is None:
                    state.empty_since = now
                empty_for = now - state.empty_since
                if empty_for >= BILLING_UNATTENDED_SECONDS and not state.alert_active:
                    state.alert_active = True
                    logger.info(f"[{run_id}] billing station {zname!r} unattended for {empty_for:.0f}s")
                    self._send(run_id, zid, zname, UNATTENDED_CLASS_NAME,
                               "Billing Station Unattended", frame, "High", 0, empty_for)
                    run.incidents.open(zid, zname, "unattended", now)

            run.sampler.observe(zid, zname, now, dt, avg={"people_avg": count}, peak={"people_max": count},
                                add={"unattended_s": dt if state.alert_active else 0.0})
            color = RED if state.alert_active else GREEN
            draw_zone(frame, zone, color, f"{zname}: {count}")
            for p in members:
                draw_person(frame, p.box, "", GREEN)
            panel.append((f"{zname}: " + ("UNATTENDED" if state.alert_active else f"attended ({count})"), color))
        if frame is not None:
            draw_panel(frame, [("Billing station", (255, 255, 255))] + panel)

    # ------------------------------------------------------------------ two-zone mode
    def _two_zone(self, run_id, run: _RunState, people, cashier_zones, customer_zones, now, dt, frame) -> None:
        customers = [p for p in people if any(in_zone(p.box, z) for z in customer_zones)]
        customer_ids = {p.track_id for p in customers}
        panel = []

        for zone in cashier_zones:
            zid, zname = zone_id(zone), zone_name(zone)
            state = self._states.setdefault((run_id, zid), _StationState())
            cashiers = [p for p in people if in_zone(p.box, zone) and p.track_id not in customer_ids]
            n_cash, n_cust = len(cashiers), len(customers)

            # Customer wait timers (shared customer zones, tracked per cashier zone state).
            for p in customers:
                state.customer_since.setdefault(p.track_id, now)
                state.customer_seen[p.track_id] = now
            for tid in [t for t in state.customer_seen if t not in customer_ids]:
                state.customer_since.pop(tid, None)
                state.customer_seen.pop(tid, None)
                state.wait_alerted.discard(tid)
            waits = {t: now - s for t, s in state.customer_since.items()}
            max_wait = max(waits.values(), default=0.0)

            if n_cash > 0:
                state.empty_since = None
                if state.waiting_alert or state.away_alert:
                    logger.info(f"[{run_id}] cashier back at {zname!r}")
                    self._send(run_id, zid, zname, ATTENDED_CLASS_NAME, f"{zname}: cashier back at counter",
                               frame, "Low", n_cash, 0.0, extra={"customers": n_cust})
                    run.incidents.close(zid, "unattended_customers_waiting", now)
                    run.incidents.close(zid, "cashier_away", now)
                state.waiting_alert = state.away_alert = False
            else:
                if state.empty_since is None:
                    state.empty_since = now
                empty_for = now - state.empty_since
                if n_cust > 0 and empty_for >= BILLING_UNATTENDED_SECONDS and not state.waiting_alert:
                    state.waiting_alert = True
                    logger.info(f"[{run_id}] {zname!r} unattended {empty_for:.0f}s with {n_cust} customer(s)")
                    self._send(run_id, zid, zname, UNATTENDED_WAITING_CLASS_NAME,
                               f"{zname}: counter unattended, {n_cust} customer(s) waiting",
                               frame, "High", 0, empty_for, extra={"customers": n_cust})
                    run.incidents.open(zid, zname, "unattended_customers_waiting", now, peak=n_cust)
                elif state.waiting_alert:
                    run.incidents.bump(zid, "unattended_customers_waiting", n_cust)
                if empty_for >= BILLING_CASHIER_AWAY_SECONDS and not state.away_alert:
                    state.away_alert = True
                    logger.info(f"[{run_id}] cashier away from {zname!r} for {empty_for:.0f}s")
                    self._send(run_id, zid, zname, CASHIER_AWAY_CLASS_NAME,
                               f"{zname}: cashier away for {int(empty_for)}s",
                               frame, "Medium", 0, empty_for, extra={"customers": n_cust})
                    run.incidents.open(zid, zname, "cashier_away", now)

            for tid, wait in waits.items():
                if wait > BILLING_CUSTOMER_WAIT_SECONDS and tid not in state.wait_alerted:
                    state.wait_alerted.add(tid)
                    logger.info(f"[{run_id}] customer {tid} waiting {wait:.0f}s at {zname!r}")
                    self._send(run_id, zid, zname, CUSTOMER_WAIT_CLASS_NAME,
                               f"{zname}: customer waiting {int(wait)}s", frame, "Medium", n_cust, 0.0,
                               extra={"track_id": tid, "wait_seconds": round(wait, 1)})
                    run.incidents.point(zid, zname, "customer_wait_long", now, peak=wait)

            unattended = n_cash == 0
            run.sampler.observe(
                zid, zname, now, dt,
                avg={"customers_avg": n_cust},
                peak={"customers_max": n_cust, "wait_max": max_wait},
                add={"unattended_s": dt if unattended else 0.0,
                     "unattended_waiting_s": dt if (unattended and n_cust > 0) else 0.0},
            )
            color = RED if state.waiting_alert else AMBER if unattended else GREEN
            draw_zone(frame, zone, color, f"{zname}: " + ("EMPTY" if unattended else "cashier"))
            for p in cashiers:
                draw_person(frame, p.box, "cashier", GREEN)
            for p in customers:
                w = waits.get(p.track_id, 0.0)
                c = RED if w > BILLING_CUSTOMER_WAIT_SECONDS else AMBER if w > BILLING_CUSTOMER_WAIT_SECONDS / 2 else GREEN
                draw_person(frame, p.box, f"{int(w)}s", c)
            status = "cashier present" if not unattended else (
                f"UNATTENDED {int(now - state.empty_since)}s" if state.empty_since else "UNATTENDED")
            panel.append((f"{zname}: {status}  customers {n_cust}  longest wait {int(max_wait)}s", color))

        for zone in customer_zones:
            draw_zone(frame, zone, AMBER, f"{zone_name(zone)}: {len(customers)}")
        if frame is not None:
            draw_panel(frame, [("Cash counter", (255, 255, 255))] + panel)


if __name__ == "__main__":
    import argparse, os
    from retail_inference import RetailInferencePipeline
    parser = argparse.ArgumentParser(description="Standalone Billing Station Monitoring (Use Case 3)")
    parser.add_argument("--video", "-v", default="data/retail/usecase-2 billing .mp4", help="Video path")
    parser.add_argument("--output", "-o", default="outputs/usecase3_billing_counter.mp4", help="Output path")
    parser.add_argument("--alerts_dir", "-a", default="alerts", help="Directory to save alert snapshots")
    parser.add_argument("--max_frames", "-f", type=int, default=None, help="Max frames")
    args = parser.parse_args()
    if not os.path.exists(args.video) and os.path.exists("data/usecase-2 billing .mp4"):
        args.video = "data/usecase-2 billing .mp4"
    pipeline = RetailInferencePipeline()
    pipeline.run_billing_counter(args.video, args.output, alerts_dir=args.alerts_dir, max_frames=args.max_frames)

