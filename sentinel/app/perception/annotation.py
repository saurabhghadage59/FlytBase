"""Annotated preview frame generation without modifying original images."""

from __future__ import annotations

import logging
from pathlib import Path

from sentinel.app.perception.detection_models import Detection

logger = logging.getLogger("sentinel.perception.annotation")

CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "person": (68, 200, 255),      # Warm amber-gold
    "car": (248, 189, 56),         # Cyan-blue
    "truck": (115, 115, 239),      # Soft red
    "bus": (22, 115, 249),         # Orange
    "motorcycle": (129, 185, 16),  # Teal-green
    "bicycle": (94, 197, 34),      # Green
}
DEFAULT_COLOR_BGR = (200, 200, 200)


class FrameAnnotator:
    """Renders bounding boxes, class names, and confidence % onto frame copies."""

    def annotate(
        self,
        original_image_path: Path | str,
        detections: list[Detection],
        output_path: Path | str,
    ) -> str:
        """Create an annotated copy of ``original_image_path`` at ``output_path``."""
        import cv2

        src = Path(original_image_path)
        dst = Path(output_path)
        if src.resolve() == dst.resolve():
            raise ValueError("Annotated output path must never overwrite original image.")

        image = cv2.imread(str(src))
        if image is None:
            raise ValueError(f"Unable to read original frame image: {src.name}")

        dst.parent.mkdir(parents=True, exist_ok=True)

        for det in detections:
            x1 = int(round(det.x_min))
            y1 = int(round(det.y_min))
            x2 = int(round(det.x_max))
            y2 = int(round(det.y_max))
            color = CLASS_COLORS_BGR.get(det.class_name, DEFAULT_COLOR_BGR)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

            label = f"{det.class_name} {det.confidence * 100:.1f}%"
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.55
            thickness = 1
            (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)
            top = max(th + baseline + 4, y1)
            cv2.rectangle(
                image,
                (x1, top - th - baseline - 6),
                (x1 + tw + 8, top),
                color,
                -1,
            )
            cv2.putText(
                image,
                label,
                (x1 + 4, top - baseline - 2),
                font,
                scale,
                (15, 20, 30),
                thickness,
                cv2.LINE_AA,
            )

        ok = cv2.imwrite(str(dst), image)
        if not ok:
            raise ValueError(f"Failed to write annotated image: {dst.name}")
        return str(dst)
