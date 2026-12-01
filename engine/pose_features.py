import sys
import os
# Re-export pose features from root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from pose_features import (
    L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP,
    FEAT_DIM, CORE_JOINTS,
    visible_frac, smooth_xy, clean_xy, normalize_window,
    point_in_poly, concealment_score
)

__all__ = [
    "L_SH", "R_SH", "L_EL", "R_EL", "L_WR", "R_WR", "L_HIP", "R_HIP",
    "FEAT_DIM", "CORE_JOINTS",
    "visible_frac", "smooth_xy", "clean_xy", "normalize_window",
    "point_in_poly", "concealment_score"
]
