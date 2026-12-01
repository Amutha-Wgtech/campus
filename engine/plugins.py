"""Base plugin interface for retail monitoring."""

class FramePlugin:
    def matches(self, use_case: str) -> bool:
        return True

    def process(self, run_id: str, detections: list, roi_zones, frame_shape: tuple, model_name: str, frame=None, use_case: str = "") -> None:
        pass
