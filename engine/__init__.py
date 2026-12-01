"""Retail Monitoring Inference Engine package."""

from . import retail_counts
from . import pose_features
from .logging_setup import logger
from .use_cases import (
    USE_CASE_OCCUPANCY,
    USE_CASE_BILLING,
    USE_CASE_SHOPLIFTING,
    USE_CASE_QUEUE,
    canonical_use_case,
)

__all__ = [
    "retail_counts",
    "pose_features",
    "logger",
    "USE_CASE_OCCUPANCY",
    "USE_CASE_BILLING",
    "USE_CASE_SHOPLIFTING",
    "USE_CASE_QUEUE",
    "canonical_use_case",
]
