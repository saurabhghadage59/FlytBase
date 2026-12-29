"""Pretrained Ultralytics YOLO object detector wrapper with CPU fallback."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

from sentinel.app.config import PROJECT_ROOT
from sentinel.app.perception.detection_models import (
    SUPPORTED_COCO_CLASSES,
    Detection,
    FrameDetectionResult,
)

logger = logging.getLogger("sentinel.perception.detector")

ALLOWED_CLASS_NAMES: frozenset[str] = frozenset(SUPPORTED_COCO_CLASSES.values())


def default_model_weights() -> str:
    """Prefer exported ``yolo11s.onnx`` when present, then custom YOLO11n, else ``yolo11n.pt``."""
    env_w = os.getenv("SENTINEL_YOLO_WEIGHTS", "").strip()
    if env_w:
        return env_w
    onnx_s = PROJECT_ROOT / "models" / "yolo11s.onnx"
    if onnx_s.is_file():
        return str(onnx_s)
    root_onnx = PROJECT_ROOT / "yolo11s.onnx"
    if root_onnx.is_file():
        return str(root_onnx)
    custom = PROJECT_ROOT / "models" / "sentinel_yolo11n_custom.pt"
    if custom.is_file():
        return str(custom)
    return "yolo11n.pt"


class DetectorInitializationError(RuntimeError):
    """Raised when the object detection model fails to load or initialize."""


class DetectorConfig(BaseModel):
    """Runtime configuration for the pretrained YOLO detector."""

    model_weights: str = Field(default_factory=default_model_weights)
    confidence_threshold: float = Field(default=0.35, ge=0.01, le=0.99)
    img_size: int = Field(default=640, ge=160, le=1920)
    device: str = "auto"  # "auto" | "cpu" | "cuda" | "0"
    enable_tracking: bool = True
    detect_all_coco: bool = False
    supported_classes: dict[int, str] = Field(
        default_factory=lambda: dict(SUPPORTED_COCO_CLASSES)
    )


class DetectorProtocol(Protocol):
    """Protocol enabling deterministic mocked detectors in unit tests."""

    @property
    def active_device(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    def initialize(self) -> None: ...

    def detect(self, image_path: Path | str, frame_id: str) -> FrameDetectionResult: ...


def resolve_execution_device(requested: str) -> str:
    """Detect whether CUDA is genuinely usable; otherwise fall back to CPU."""
    req = requested.strip().lower()
    if req == "cpu":
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0" if req in {"auto", "cuda", "0"} else requested
    except Exception:
        pass
    if req not in {"auto", "cpu"}:
        logger.warning(
            "Requested device '%s' is unavailable; falling back to CPU.", requested
        )
    return "cpu"


class YoloObjectDetector:
    """Lightweight pretrained Ultralytics YOLO detector for Stage 5."""

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()
        self._model: Any = None
        self._device: str = "cpu"
        self._model_version: str = self.config.model_weights

    @property
    def active_device(self) -> str:
        return self._device

    @property
    def model_name(self) -> str:
        return self._model_version

    def initialize(self) -> None:
        """Lazily load pretrained YOLO weights once and verify execution device."""
        if self._model is not None:
            return
        try:
            import ultralytics
            from ultralytics import YOLO

            self._device = resolve_execution_device(self.config.device)
            if str(self.config.model_weights).lower().endswith(".onnx"):
                self._model = YOLO(self.config.model_weights, task="detect")
            else:
                self._model = YOLO(self.config.model_weights)
            # Align supported class-ID mapping dynamically with model.names
            model_names = getattr(self._model, "names", None)
            if isinstance(model_names, dict):
                if self.config.detect_all_coco:
                    self._active_classes = {
                        int(k): str(v).lower() for k, v in model_names.items()
                    }
                else:
                    self._active_classes = {
                        int(k): str(v).lower()
                        for k, v in model_names.items()
                        if str(v).lower() in ALLOWED_CLASS_NAMES
                    }
            else:
                self._active_classes = dict(self.config.supported_classes)
            weights_label = Path(self.config.model_weights).name
            self._model_version = (
                f"{weights_label} (ultralytics {ultralytics.__version__})"
            )
            logger.info(
                "Initialized YOLO detector '%s' on device='%s'.",
                self._model_version,
                self._device,
            )
        except Exception as exc:
            raise DetectorInitializationError(
                f"Failed to initialize YOLO detector '{self.config.model_weights}': {exc}"
            ) from exc

    def reset_tracker(self) -> None:
        """Reset Ultralytics predictor/tracker state between independent video runs."""
        if self._model is not None and hasattr(self._model, "predictor"):
            self._model.predictor = None

    def _infer_and_parse(self, source: Any, frame_id: str) -> FrameDetectionResult:
        """Run YOLO track/predict on a file path or BGR numpy array and parse detections."""
        if self._model is None:
            self.initialize()

        active_classes = getattr(self, "_active_classes", self.config.supported_classes)
        class_filter = None if self.config.detect_all_coco else list(active_classes.keys())
        if self.config.enable_tracking:
            try:
                results = self._model.track(
                    source=source,
                    conf=self.config.confidence_threshold,
                    imgsz=self.config.img_size,
                    device=self._device,
                    classes=class_filter,
                    tracker="bytetrack.yaml",
                    persist=True,
                    verbose=False,
                )
            except Exception as exc:
                logger.warning("Tracking unavailable (%s); falling back to detection.", exc)
                results = self._model.predict(
                    source=source,
                    conf=self.config.confidence_threshold,
                    imgsz=self.config.img_size,
                    device=self._device,
                    classes=class_filter,
                    verbose=False,
                )
        else:
            results = self._model.predict(
                source=source,
                conf=self.config.confidence_threshold,
                imgsz=self.config.img_size,
                device=self._device,
                classes=class_filter,
                verbose=False,
            )

        detections: list[Detection] = []
        if results:
            res = results[0]
            img_h, img_w = res.orig_shape[:2]
            boxes = res.boxes
            if boxes is not None and len(boxes) > 0:
                xyxy_list = boxes.xyxy.cpu().tolist()
                cls_list = boxes.cls.cpu().tolist()
                conf_list = boxes.conf.cpu().tolist()
                raw_ids = (
                    boxes.id.int().cpu().tolist()
                    if getattr(boxes, "id", None) is not None
                    else [None] * len(xyxy_list)
                )
                det_seq = 1
                for xyxy, cls_val, conf_val, tid in zip(xyxy_list, cls_list, conf_list, raw_ids):
                    cls_id = int(cls_val)
                    cls_name = active_classes.get(cls_id)
                    if cls_name is None:
                        continue
                    x1, y1, x2, y2 = (float(v) for v in xyxy)
                    # Clamp to exact image bounds only to prevent 1e-4 float overshoot
                    x1 = max(0.0, min(float(img_w), x1))
                    y1 = max(0.0, min(float(img_h), y1))
                    x2 = max(0.0, min(float(img_w), x2))
                    y2 = max(0.0, min(float(img_h), y2))
                    if x2 <= x1 or y2 <= y1:
                        continue
                    det_id = f"DET-{frame_id}-{det_seq:03d}"
                    detections.append(
                        Detection(
                            detection_id=det_id,
                            frame_id=frame_id,
                            class_id=cls_id,
                            class_name=cls_name,
                            confidence=round(max(0.0, min(1.0, float(conf_val))), 4),
                            x_min=round(x1, 2),
                            y_min=round(y1, 2),
                            x_max=round(x2, 2),
                            y_max=round(y2, 2),
                            image_width=int(img_w),
                            image_height=int(img_h),
                            track_id=int(tid) if tid is not None else None,
                        )
                    )
                    det_seq += 1

        return FrameDetectionResult(
            frame_id=frame_id,
            detections=detections,
            inference_device=self._device,
            model_name=self._model_version,
        )

    def detect_array(self, image_bgr: Any, frame_id: str) -> FrameDetectionResult:
        """Run inference on an in-memory BGR numpy frame without requiring disk I/O."""
        return self._infer_and_parse(image_bgr, frame_id)

    def detect(self, image_path: Path | str, frame_id: str) -> FrameDetectionResult:
        """Run genuine pixel inference on a single extracted frame image."""
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Frame image not found: {path.name}")
        return self._infer_and_parse(str(path), frame_id)
