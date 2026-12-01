# Pose-window features and the rule-based concealment gate, used by
# engine.shoplifting_detection. Numpy only. Ported unchanged from the standalone
# shoplifting/src/pose_features.py so the scoring behaves exactly like the script.

import numpy as np

# COCO-17 indices
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 5, 6, 7, 8, 9, 10, 11, 12
FEAT_DIM = 36  # 17 joints * 2 + centre velocity (2)
CORE_JOINTS = (L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP)


def visible_frac(kp, joints=CORE_JOINTS, conf_thr=0.3):
    """Fraction of frames where all `joints` are confidently detected. Low values mean
    the person is heavily occluded (e.g. behind a counter) -- interpolated keypoints there
    are guesses, not evidence, and scoring them produces garbage-in-garbage-out alerts."""
    c = np.asarray(kp)[..., 2]
    return float((c[:, joints] >= conf_thr).all(axis=1).mean())


def smooth_xy(xy, k=5):
    """Centred rolling median over time to kill single-frame pose-estimator jitter
    (a wrist glitching a few px can otherwise look like a fast reach). A median (not a
    mean) is used so a genuine fast transition isn't blurred into a fake intermediate
    position. xy: (T,J,2)."""
    if k <= 1 or len(xy) < 2:
        return xy
    pad = k // 2
    xp = np.pad(xy, ((pad, pad), (0, 0), (0, 0)), mode="edge")
    out = np.empty_like(xy)
    for i in range(len(xy)):
        out[i] = np.median(xp[i:i + k], axis=0)
    return out


def clean_xy(kp, conf_thr=0.3, smooth_k=5):
    """Interpolate over low-confidence joints then temporally smooth. kp: (T,17,3) -> (T,17,2)."""
    xy, c = kp[..., :2].astype(np.float32).copy(), kp[..., 2]
    xy[c < conf_thr] = np.nan
    t = np.arange(len(xy))
    for j in range(17):
        for d in range(2):
            s = xy[:, j, d]
            ok = ~np.isnan(s)
            if not ok.any():
                s[:] = 0
            elif not ok.all():
                s[~ok] = np.interp(t[~ok], t[ok], s[ok])
    return smooth_xy(xy, smooth_k)


def normalize_window(kp, conf_thr=0.3, smooth_k=5):
    """kp: (T,17,3) pixel x,y,conf -> (T,36) translation/scale-invariant features."""
    xy = clean_xy(kp, conf_thr, smooth_k)
    center = xy[:, [L_SH, R_SH, L_HIP, R_HIP]].mean(1)
    torso = np.linalg.norm(xy[:, [L_SH, R_SH]].mean(1) - xy[:, [L_HIP, R_HIP]].mean(1), axis=1)
    scale = max(float(np.median(torso)), 1.0)
    rel = (xy - center[:, None, :]) / scale
    vel = np.zeros_like(center)
    vel[1:] = np.diff(center, axis=0) / scale
    return np.concatenate([rel.reshape(len(rel), -1), vel], 1).astype(np.float32)


def point_in_poly(pts, poly):
    """pts (N,2), poly (M,2) -> bool (N,) ray casting."""
    poly = np.asarray(poly, float)
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi, xj, yj = *poly[i], *poly[j]
        cond = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi)
        inside ^= cond
        j = i
    return inside


def concealment_score(kp, fps=25, conf_thr=0.3, shelf_zone=None, min_hold=0.4, max_gap=2.5,
                       exclude_zones=None, require_departure=False, min_departure=1.5, smooth_k=5,
                       body_zone_top=0.35, min_upright_cos=0.8):
    """Heuristic 0..1: arm reaches out (optionally into a shelf polygon), then a wrist
    stays over the waist/pocket area for >= min_hold seconds.
    A GATE, not a classifier: hands resting on the belly or holding a phone will also fire.

    body_zone_top: fraction of torso length below the shoulder line where the "conceal"
    zone starts (0=chest, 1=hip). Kept high (near the waist/pocket) on purpose -- a hand
    raised to chest/collar height while talking or gesturing should NOT count as
    concealment; only a hand settling near the waistband/pocket does.

    min_upright_cos: the "wrist at the waistband" zone assumes a roughly standing torso --
    it's WHERE a waistband/pocket physically is, relative to the shoulders, only when the
    person is upright. Crouching or bending over (picking something off a low shelf, tying a
    shoe) brings the wrist down near hip height through posture alone, with no concealment
    gesture at all, and geometrically lands right in that same zone. Gated on the torso
    vector's alignment with vertical (dot product with straight-down, normalized) so a bent-
    over frame is excluded from "inside" regardless of where the wrist itself measures --
    0.8 ~= torso within ~37 degrees of vertical.

    exclude_zones: list of polygons (e.g. staff counters) -- concealment is ignored while
    the person's torso centre is inside any of them.
    require_departure: if True, the score is damped unless the person's torso centre has
    moved (from where it was at the moment of the reach) by >= min_departure*torso by the
    time the hold is measured -- staff restocking/scanning stay roughly put, someone
    concealing an item and walking off does not. Uses the shelf polygon centroid as the
    reference point if given, otherwise the person's own position at the reach moment
    (scene/camera-agnostic -- no calibration needed).
    """
    kp = np.asarray(kp, float)
    T = len(kp)
    c = kp[..., 2]
    xy = clean_xy(kp, conf_thr, smooth_k)
    sh = xy[:, [L_SH, R_SH]].mean(1)
    hip = xy[:, [L_HIP, R_HIP]].mean(1)
    torso_vec = sh - hip
    torso = np.maximum(np.linalg.norm(torso_vec, axis=1), 1.0)
    # y grows downward in image coordinates, so an upright torso has hip below
    # shoulder, i.e. torso_vec[:, 1] very negative -- its magnitude fraction of
    # the full torso length is how "vertical" the torso currently is.
    upright = (np.abs(torso_vec[:, 1]) / torso) >= min_upright_cos
    center = (sh + hip) / 2
    excl = np.zeros(T, bool)
    if exclude_zones:
        for z in exclude_zones:
            excl |= point_in_poly(center, z)
    shelf_c = np.asarray(shelf_zone, float).mean(0) if shelf_zone is not None else None
    xs = xy[:, [L_SH, R_SH, L_HIP, R_HIP], 0]
    x0, x1 = xs.min(1) + 0.1 * torso, xs.max(1) - 0.1 * torso
    y0, y1 = sh[:, 1] + body_zone_top * torso, hip[:, 1] + 0.3 * torso
    reach = np.zeros(T, bool)
    inside = np.zeros(T, bool)
    for w in (L_WR, R_WR):
        ok = c[:, w] >= conf_thr
        wx, wy = xy[:, w, 0], xy[:, w, 1]
        in_body = ok & upright & (wx >= x0) & (wx <= x1) & (wy >= y0) & (wy <= y1)
        raised = wy < hip[:, 1] - 0.2 * torso                      # wrist lifted above hip level
        lateral = np.abs(wx - sh[:, 0]) > 0.8 * torso              # arm extended sideways
        r = ok & ~in_body & (raised | lateral) & (np.linalg.norm(xy[:, w] - sh, axis=1) / torso > 0.6)
        if shelf_zone is not None:
            r &= point_in_poly(xy[:, w], shelf_zone)
        reach |= r
        inside |= in_body
    hold, gap = max(int(min_hold * fps), 1), int(max_gap * fps)
    best, run, ok_run, reach_idx = 0.0, 0, False, 0
    for t in range(T):
        if inside[t] and not excl[t]:
            if run == 0:
                back = reach[max(0, t - gap): t + 1]
                ok_run = back.any()
                if ok_run:
                    reach_idx = max(0, t - gap) + int(np.flatnonzero(back)[-1])
            run += 1
            if ok_run:
                s = min(1.0, run / (2 * hold))
                if require_departure:
                    ref = shelf_c if shelf_c is not None else center[reach_idx]
                    d0 = np.linalg.norm(center[reach_idx] - ref)
                    d1 = np.linalg.norm(center[t] - ref)
                    if (d1 - d0) < min_departure * torso[t]:
                        s *= 0.3
                best = max(best, s)
        else:
            run = 0
    return best
