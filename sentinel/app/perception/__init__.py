"""Stage 5 real video perception pipeline package."""

from sentinel.app.perception.annotation import FrameAnnotator
from sentinel.app.perception.detection_models import (
    SUPPORTED_COCO_CLASSES,
    VEHICLE_CLASSES,
    Detection,
    FrameDetectionResult,
)
from sentinel.app.perception.detector import (
    DetectorConfig,
    DetectorInitializationError,
    DetectorProtocol,
    YoloObjectDetector,
    resolve_execution_device,
)
from sentinel.app.perception.frame_extractor import (
    ExtractedFrame,
    FrameExtractionConfig,
    FrameExtractor,
)
from sentinel.app.perception.perception_adapter import PerceptionAdapter
from sentinel.app.perception.processing_service import (
    ProcessingResult,
    VideoProcessingService,
)
from sentinel.app.perception.video_reader import RawVideoFrame, VideoReader
from sentinel.app.perception.video_validator import (
    SUPPORTED_VIDEO_EXTENSIONS,
    VideoMetadata,
    VideoValidationError,
    VideoValidator,
)

__all__ = [
    "Detection",
    "DetectorConfig",
    "DetectorInitializationError",
    "DetectorProtocol",
    "ExtractedFrame",
    "FrameAnnotator",
    "FrameDetectionResult",
    "FrameExtractionConfig",
    "FrameExtractor",
    "PerceptionAdapter",
    "ProcessingResult",
    "RawVideoFrame",
    "SUPPORTED_COCO_CLASSES",
    "SUPPORTED_VIDEO_EXTENSIONS",
    "VEHICLE_CLASSES",
    "VideoMetadata",
    "VideoProcessingService",
    "VideoReader",
    "VideoValidationError",
    "VideoValidator",
    "YoloObjectDetector",
    "resolve_execution_device",
]
