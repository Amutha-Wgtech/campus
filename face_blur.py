"""Face detection and blurring utility using YOLO face detection model.

This module detects human faces in video frames and applies Gaussian blurring
to ensure privacy before downstream retail monitoring tasks.
"""

import os
import cv2
import numpy as np
from ultralytics import YOLO

class FaceBlurrer:
    def __init__(self, model_path: str = "face_yolov8n.pt", conf_threshold: float = 0.35,
                 blur_kernel_size: int = 51, *, device: str | None = None):
        """Initialize YOLO face detector for face blurring."""
        if not os.path.isabs(model_path):
            model_path = os.path.join(os.path.dirname(__file__), model_path)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Face model not found at {model_path}")
        self.model = YOLO(model_path)
        self.device = device
        self.conf_threshold = conf_threshold
        # Kernel size must be odd
        self.blur_kernel_size = blur_kernel_size if blur_kernel_size % 2 == 1 else blur_kernel_size + 1

    def detect_faces(self, frame: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        """Detect faces in a BGR frame.
        
        Returns:
            List of (x1, y1, x2, y2, confidence)
        """
        results = self.model(frame, verbose=False, conf=self.conf_threshold, device=self.device)
        faces = []
        if not results or not len(results[0].boxes):
            return faces
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            faces.append((x1, y1, x2, y2, conf))
        return faces

    def blur_faces(self, frame: np.ndarray, faces: list[tuple[int, int, int, int, float]] = None) -> np.ndarray:
        """Apply Gaussian blur to detected face regions in-place or on a copy."""
        if faces is None:
            faces = self.detect_faces(frame)
        h, w = frame.shape[:2]
        out_frame = frame.copy()
        for x1, y1, x2, y2, _ in faces:
            # Clamp coordinates
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            face_roi = out_frame[y1:y2, x1:x2]
            if face_roi.size == 0:
                continue
            # Dynamic kernel size based on face size
            kw = max(15, (x2 - x1) // 3)
            kh = max(15, (y2 - y1) // 3)
            kw = kw if kw % 2 == 1 else kw + 1
            kh = kh if kh % 2 == 1 else kh + 1
            blurred = cv2.GaussianBlur(face_roi, (kw, kh), 30)
            out_frame[y1:y2, x1:x2] = blurred
        return out_frame

def blur_video(input_path: str, output_path: str, model_path: str = "face_yolov8n.pt", max_frames: int = None) -> None:
    """Read a video, blur all detected faces, and save to output_path."""
    blurrer = FaceBlurrer(model_path)
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        total_frames = min(total_frames, max_frames)
        
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print(f"Blurring faces in {input_path} -> {output_path} ({total_frames} frames)...")
    count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        blurred_frame = blurrer.blur_faces(frame)
        out.write(blurred_frame)
        count += 1
        if count % 100 == 0 or count == total_frames:
            print(f"Processed {count}/{total_frames} frames ({(count/total_frames)*100:.1f}%)")
        if max_frames and count >= max_frames:
            break

    cap.release()
    out.release()
    print(f"Finished blurring faces. Saved to: {output_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Blur faces in video using YOLO face model")
    parser.add_argument("--input", "-i", type=str, required=True, help="Input video path")
    parser.add_argument("--output", "-o", type=str, required=True, help="Output video path")
    parser.add_argument("--model", "-m", type=str, default="face_yolov8n.pt", help="Face model path")
    parser.add_argument("--frames", "-f", type=int, default=None, help="Max frames to process")
    args = parser.parse_args()
    blur_video(args.input, args.output, args.model, args.frames)
