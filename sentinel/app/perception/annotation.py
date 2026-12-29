"""Annotated preview frame generation without modifying original images."""

from __future__ import annotations

import logging
from pathlib import Path

from sentinel.app.perception.detection_models import Detection
from sentinel.app.yaml_config import load_zones_from_yaml

logger = logging.getLogger("sentinel.perception.annotation")

ZONE_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "main_gate": (255, 200, 70),
    "parking": (80, 210, 120),
    "restricted_gate": (80, 80, 255),
    "perimeter": (0, 190, 255),
    "warehouse": (220, 150, 90),
    "control_room_exterior": (60, 60, 240),
}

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
        img_h, img_w = image.shape[:2]

        # Draw configured image-space zone polygons with subtle translucent fill
        import numpy as np

        zone_map = load_zones_from_yaml()
        overlay = image.copy()
        for z_id, z_cfg in zone_map.items():
            if len(z_cfg.polygon) < 3:
                continue
            is_norm = all(0.0 <= pt[0] <= 1.0 and 0.0 <= pt[1] <= 1.0 for pt in z_cfg.polygon)
            pts = np.array(
                [
                    [
                        int(round(pt[0] * img_w)) if is_norm else int(round(pt[0])),
                        int(round(pt[1] * img_h)) if is_norm else int(round(pt[1])),
                    ]
                    for pt in z_cfg.polygon
                ],
                dtype=np.int32,
            )
            z_color = ZONE_COLORS_BGR.get(z_id.value, (180, 180, 180))
            cv2.fillPoly(overlay, [pts], z_color)
        cv2.addWeighted(overlay, 0.10, image, 0.90, 0, image)

        for z_id, z_cfg in zone_map.items():
            if len(z_cfg.polygon) < 3:
                continue
            is_norm = all(0.0 <= pt[0] <= 1.0 and 0.0 <= pt[1] <= 1.0 for pt in z_cfg.polygon)
            pts = np.array(
                [
                    [
                        int(round(pt[0] * img_w)) if is_norm else int(round(pt[0])),
                        int(round(pt[1] * img_h)) if is_norm else int(round(pt[1])),
                    ]
                    for pt in z_cfg.polygon
                ],
                dtype=np.int32,
            )
            z_color = ZONE_COLORS_BGR.get(z_id.value, (180, 180, 180))
            cv2.polylines(image, [pts], isClosed=True, color=z_color, thickness=1, lineType=cv2.LINE_AA)
            lx = int(pts[:, 0].min()) + 6
            ly = int(pts[:, 1].min()) + 16
            cv2.putText(
                image,
                z_cfg.display_name.upper(),
                (lx, ly),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                z_color,
                1,
                cv2.LINE_AA,
            )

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
