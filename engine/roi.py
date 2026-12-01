"""ROI and zone geometry utilities."""

def _bbox_from_detection(det: dict):
    if not isinstance(det, dict):
        return None
    bbox = det.get("bbox")
    if bbox is None:
        return None
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        return float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    if isinstance(bbox, dict):
        try:
            return float(bbox["x1"]), float(bbox["y1"]), float(bbox["x2"]), float(bbox["y2"])
        except (KeyError, TypeError, ValueError):
            return None
    return None

def _valid_roi_zones(roi_zones) -> list[dict]:
    if not roi_zones:
        return []
    if isinstance(roi_zones, list):
        return [z for z in roi_zones if isinstance(z, dict)]
    if isinstance(roi_zones, dict):
        return [roi_zones]
    return []

def _point_in_polygon(px: float, py: float, points: list) -> bool:
    if len(points) < 3:
        return False
    inside = False
    n = len(points)
    p1x, p1y = points[0]
    for i in range(1, n + 1):
        p2x, p2y = points[i % n]
        if py > min(p1y, p2y):
            if py <= max(p1y, p2y):
                if px <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (py - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or px <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    return inside

def _point_in_zone_norm(px: float, py: float, zone: dict) -> bool:
    if not zone:
        return True  # Empty zone matches whole frame
    coords = zone.get("coordinates")
    ztype = zone.get("type", "polygon")
    
    # Direct points format
    if "points" in zone:
        pts = [(float(p[0]), float(p[1])) if isinstance(p, (list, tuple))
               else (float(p["x"]), float(p["y"])) for p in zone["points"]]
        return _point_in_polygon(px, py, pts)
    
    # Nested coords format
    if isinstance(coords, dict):
        if ztype == "rectangle" or "x1" in coords:
            x1 = min(float(coords.get("x1", 0)), float(coords.get("x2", 1)))
            x2 = max(float(coords.get("x1", 0)), float(coords.get("x2", 1)))
            y1 = min(float(coords.get("y1", 0)), float(coords.get("y2", 1)))
            y2 = max(float(coords.get("y1", 0)), float(coords.get("y2", 1)))
            return x1 <= px <= x2 and y1 <= py <= y2
        if "points" in coords:
            pts = [(float(p["x"]), float(p["y"])) for p in coords["points"]]
            return _point_in_polygon(px, py, pts)

    if "bbox" in zone:
        bx = zone["bbox"]
        if isinstance(bx, (list, tuple)) and len(bx) == 4:
            return bx[0] <= px <= bx[2] and bx[1] <= py <= bx[3]
        if isinstance(bx, dict):
            return bx.get("x1", 0) <= px <= bx.get("x2", 1) and bx.get("y1", 0) <= py <= bx.get("y2", 1)

    return True
