import cv2
import numpy as np

from src.core.context import BallDetection, ProcessingContext

SOURCE_COLORS = {
    "model": (0, 255, 0),
    "roi": (255, 200, 0),
    "predicted": (0, 165, 255),
}


class TrackingOverlay:
    def __init__(self, context: ProcessingContext) -> None:
        self.context = context

    def draw(self, frame: np.ndarray, detection: BallDetection | None) -> np.ndarray:
        output = frame.copy()

        if detection is None:
            cv2.putText(
                output,
                "ball: not detected",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            return output

        x1, y1, x2, y2 = detection.bbox
        center = (int(detection.x), int(detection.y))
        trail = self.context.update_trail(detection.track_id, center)
        color = SOURCE_COLORS.get(detection.source, (0, 255, 0))

        for idx in range(1, len(trail)):
            alpha = idx / len(trail)
            thickness = max(1, int(alpha * 4))
            trail_color = (color[0], int(color[1] * alpha), int(color[2] * alpha))
            cv2.line(output, trail[idx - 1], trail[idx], trail_color, thickness, cv2.LINE_AA)

        if detection.source == "predicted":
            cv2.circle(output, center, 8, color, 2, cv2.LINE_AA)
        else:
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            cv2.circle(output, center, 4, color, -1, cv2.LINE_AA)

        if detection.source == "predicted":
            label = f"predicted id={detection.track_id}"
        else:
            label = f"{detection.source} id={detection.track_id} conf={detection.conf:.2f}"

        cv2.putText(
            output,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
        return output
