import os
import time
import cv2
from concurrent.futures import ThreadPoolExecutor
from engine.logging_setup import logger

_executor = None
_all_alerts = []

def _get_alert_executor() -> ThreadPoolExecutor:
    global _executor
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="AlertExecutor")
    return _executor

def get_recent_alerts():
    return list(_all_alerts)

def send_detection_to_django(
    run_id: str,
    detection_data: dict,
    model_name: str,
    camera_id: str,
    frame=None,
    alert_title: str = "Alert",
    dedupe_key: str = "",
    extra_metadata: dict = None,
) -> None:
    now = time.time()
    meta = extra_metadata or {}
    snapshot_path = meta.get("snapshot_path")

    # If frame is provided and no snapshot path exists yet, save snapshot
    if frame is not None and not snapshot_path:
        alerts_dir = os.path.abspath("alerts")
        os.makedirs(alerts_dir, exist_ok=True)
        fname = f"{run_id}_{int(now)}_{camera_id}.jpg".replace(" ", "_")
        snapshot_path = os.path.join(alerts_dir, fname)
        cv2.imwrite(snapshot_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        meta["snapshot_path"] = snapshot_path

    alert_entry = {
        "timestamp": now,
        "run_id": run_id,
        "camera_id": camera_id,
        "title": alert_title,
        "class_name": detection_data.get("class_name", ""),
        "confidence": detection_data.get("confidence", 1.0),
        "dedupe_key": dedupe_key,
        "metadata": meta,
        "snapshot_path": snapshot_path,
    }
    _all_alerts.append(alert_entry)
    sev = meta.get("severity", "Medium")
    logger.warning(
        f"[ALERT] [{sev.upper()}] Camera: {camera_id} | Title: {alert_title} | "
        f"Class: {detection_data.get('class_name')} | Info: {meta}"
    )
    if snapshot_path:
        logger.info(f"[ALERT SNAPSHOT] Saved alert frame to: {snapshot_path}")

