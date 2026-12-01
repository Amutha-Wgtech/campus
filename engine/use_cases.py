"""Supported retail monitoring use case identifiers."""

USE_CASE_OCCUPANCY = "occupancy"
USE_CASE_BILLING = "billing"
USE_CASE_SHOPLIFTING = "shoplifting"
USE_CASE_QUEUE = "queue"

def canonical_use_case(use_case: str) -> str:
    if not use_case:
        return ""
    u = str(use_case).lower().strip()
    if "shoplift" in u or "theft" in u or "usecase1" in u or "usecase-1" in u:
        return USE_CASE_SHOPLIFTING
    if "queue" in u:
        return USE_CASE_QUEUE
    if "billing" in u or "counter" in u or "cashier" in u:
        return USE_CASE_BILLING
    if "occupan" in u or "crowd" in u or "people_count" in u or "usecase-4" in u or "usecase4" in u:
        return USE_CASE_OCCUPANCY
    return u
