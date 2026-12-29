"""OpenCV HUD overlays for detected face boxes and emotion probability bars."""

from __future__ import annotations

import cv2


def draw_face(frame, box: tuple[int, int, int, int], text: str) -> None:
    """Draw bounding box and clamped header text above a detected face."""
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 1)
    cv2.putText(
        frame,
        text,
        (x1, max(25, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
    )


def draw_emotion_bars(frame, probs, labels: list[str], x: int, y: int) -> None:
    """Draw horizontal per-class emotion probability bars adjacent to a face box."""
    for idx, label in enumerate(labels):
        yy = y + idx * 20
        bar_width = max(0, min(100, int(round(100.0 * float(probs[idx])))))
        cv2.rectangle(frame, (x, yy), (x + 100, yy + 15), (80, 80, 80), 1)
        cv2.rectangle(frame, (x, yy), (x + bar_width, yy + 15), (0, 255, 0), -1)
        cv2.putText(
            frame,
            label,
            (x + 105, yy + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
        )
