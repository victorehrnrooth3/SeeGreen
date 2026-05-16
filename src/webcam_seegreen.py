"""SeeGreen Phase 1: live webcam test of the Stage 1 coarse detector.

Same skeleton as ``src/webcam_detect.py`` but loads the SeeGreen-trained
weights at ``models/seegreen_detector_v1.pt``. Use this once Phase 1 training
has produced a model file. Press ``q`` to quit.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

MODEL_PATH = Path("models/seegreen_detector_v1.pt")


def open_webcam(preferred_index: int = 0) -> cv2.VideoCapture:
    """Open a webcam, falling back across common Windows backends and indices."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    for backend in backends:
        for index in (preferred_index, 1, 2):
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                return cap
            cap.release()
    raise RuntimeError(
        "Could not open any webcam. Check Windows camera privacy settings "
        "(Settings -> Privacy & security -> Camera) and that no other app "
        "is currently using the camera."
    )


def main() -> None:
    if not MODEL_PATH.exists():
        sys.exit(
            f"Model not found at {MODEL_PATH}.\n"
            "Train it first via Phase 1 (Documentation/PHASE_1_coarse_detector.md), "
            "then copy the best weights with:\n"
            "    Copy-Item runs/detect/seegreen_v1/weights/best.pt models/seegreen_detector_v1.pt"
        )

    model = YOLO(str(MODEL_PATH))
    cap = open_webcam()

    fps_alpha = 0.9
    smoothed_fps = 0.0
    last_t = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            results = model.predict(frame, conf=0.4, verbose=False)
            annotated = results[0].plot()

            now = time.perf_counter()
            inst_fps = 1.0 / max(now - last_t, 1e-6)
            last_t = now
            smoothed_fps = fps_alpha * smoothed_fps + (1 - fps_alpha) * inst_fps
            cv2.putText(
                annotated,
                f"{smoothed_fps:5.1f} fps  [seegreen_v1]",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("SeeGreen Phase 1", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
