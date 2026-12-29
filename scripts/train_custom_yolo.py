"""Extract frames from Video/, generate pseudo-labels, train YOLO11n, and export versioned weights.

Note:
    Training labels are generated automatically using pretrained ``yolo11n.pt``
    (pseudo-labeling) and split chronologically (80% train / 20% val) to avoid
    frame leakage. Validation metrics reflect agreement with pseudo-labels,
    not human-annotated ground truth.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO

from sentinel.app.config import PROJECT_ROOT

logger = logging.getLogger("sentinel.scripts.train_custom_yolo")

# Target classes for Sentinel custom model (contiguous 0-indexed)
TARGET_CLASSES: dict[int, tuple[int, str]] = {
    0: (0, "person"),
    2: (1, "car"),
    1: (2, "bicycle"),
    3: (3, "motorcycle"),
    5: (4, "bus"),
    7: (5, "truck"),
}


def prepare_dataset(
    video_path: Path,
    dataset_dir: Path,
    *,
    frame_stride: int = 12,
    conf_threshold: float = 0.35,
) -> dict[str, int]:
    """Extract frames chronologically and write YOLO-format train/val splits."""
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)

    for split in ("train", "val"):
        (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    sampled: list[tuple[int, object]] = []
    idx = 0
    while True:
        ok, img = cap.read()
        if not ok or img is None:
            break
        if idx % frame_stride == 0:
            sampled.append((idx, img))
        idx += 1
    cap.release()

    split_at = max(1, int(len(sampled) * 0.8))
    teacher = YOLO(str(PROJECT_ROOT / "yolo11n.pt"))

    counts = {"train_images": 0, "val_images": 0, "train_boxes": 0, "val_boxes": 0}
    for pos, (orig_idx, img) in enumerate(sampled):
        split = "train" if pos < split_at else "val"
        stem = f"frame_{orig_idx:05d}"
        img_out = dataset_dir / "images" / split / f"{stem}.jpg"
        lbl_out = dataset_dir / "labels" / split / f"{stem}.txt"
        cv2.imwrite(str(img_out), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        results = teacher.predict(
            source=img,
            conf=conf_threshold,
            imgsz=640,
            device="cpu",
            classes=list(TARGET_CLASSES.keys()),
            verbose=False,
        )
        lines: list[str] = []
        if results and results[0].boxes is not None:
            h, w = img.shape[:2]
            boxes = results[0].boxes
            for xyxy, cls_v in zip(boxes.xyxy.cpu().tolist(), boxes.cls.cpu().tolist()):
                coco_id = int(cls_v)
                if coco_id not in TARGET_CLASSES:
                    continue
                custom_id, _ = TARGET_CLASSES[coco_id]
                x1, y1, x2, y2 = (float(v) for v in xyxy)
                cx = max(0.0, min(1.0, ((x1 + x2) / 2.0) / w))
                cy = max(0.0, min(1.0, ((y1 + y2) / 2.0) / h))
                bw = max(0.001, min(1.0, (x2 - x1) / w))
                bh = max(0.001, min(1.0, (y2 - y1) / h))
                lines.append(f"{custom_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        lbl_out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        counts[f"{split}_images"] += 1
        counts[f"{split}_boxes"] += len(lines)

    names = {custom_id: name for _, (custom_id, name) in sorted(TARGET_CLASSES.items(), key=lambda kv: kv[1][0])}
    data_yaml = {
        "path": str(dataset_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": names,
    }
    (dataset_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    return counts


def train_model(
    video_path: Path,
    *,
    epochs: int = 5,
    imgsz: int = 480,
    batch: int = 8,
) -> dict[str, object]:
    """Run full YOLO11n fine-tuning and export ``models/sentinel_yolo11n_custom.pt``."""
    dataset_dir = PROJECT_ROOT / "data" / "training" / "yolo_sentinel_video"
    prep_counts = prepare_dataset(video_path, dataset_dir)
    logger.info("Prepared dataset: %s", prep_counts)

    runs_dir = PROJECT_ROOT / "models" / "yolo_sentinel"
    model = YOLO(str(PROJECT_ROOT / "yolo11n.pt"))
    train_res = model.train(
        data=str(dataset_dir / "data.yaml"),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device="cpu",
        project=str(runs_dir),
        name="v1",
        exist_ok=True,
        workers=0,
        plots=False,
        verbose=False,
    )

    best_weights = runs_dir / "v1" / "weights" / "best.pt"
    exported = PROJECT_ROOT / "models" / "sentinel_yolo11n_custom.pt"
    exported.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, exported)

    metrics = {}
    if hasattr(train_res, "results_dict") and isinstance(train_res.results_dict, dict):
        metrics = {k: round(float(v), 4) for k, v in train_res.results_dict.items()}

    summary = {
        "source_video": video_path.name,
        "label_source": "pseudo_labels_from_pretrained_yolo11n_conf_0.35",
        "epochs": epochs,
        "imgsz": imgsz,
        "device": "cpu",
        "dataset_counts": prep_counts,
        "exported_weights": str(exported.relative_to(PROJECT_ROOT)),
        "validation_metrics": metrics,
    }
    summary_path = PROJECT_ROOT / "models" / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    src = PROJECT_ROOT / "Video" / "vidssave.com Intelligence-led drone operation leads to arrest of smash-and-grab suspects 720P.mp4"
    res = train_model(src)
    print(json.dumps(res, indent=2))
