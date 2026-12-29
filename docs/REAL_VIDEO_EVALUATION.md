# Real Video Evaluation (Stage 5)

## Source Video & Usage

- **File:** `person-bicycle-car-detection.mp4` (`6,031,199` bytes)
- **Origin:** `intel-iot-devkit/sample-videos` public GitHub repository (sample CV benchmark clip permitted for testing/demonstration).
- **Properties:** `768 × 432`, `12.0 FPS`, `647` total frames, `53.917s` duration, MP4 container.

## Processing Configuration

- **Model:** `yolo11n.pt` (`ultralytics 8.4.264`, `torch 2.16.0+cpu`, `cv2 5.1.0`)
- **Execution backend:** `cpu` (`torch.cuda.is_available() == False` on installed default CPU wheel).
- **Sampling interval:** `2.0s` (max `30` frames) → **`27` extracted frames**, **`27` processed**.
- **Confidence threshold:** `0.25` | **Inference image size:** `640`
- **Processing duration:** `7.355s`

## Results (Real Inference — Separate from Synthetic Dataset)

- **Output database:** `data/processing/real_video_experiment.db` (kept separate from `data/sentinel.db`).
- **Total detection instances:** `13` (detection instances across frames, **not** unique tracked objects).
  - `person`: `8`
  - `car`: `4`
  - `bicycle`: `1`
- **Frames with zero detections:** `17`
- **Core records generated:** `27` `frames`, `27` `observations`, `27` `video_frames`, `13` `detections`.

## Visible Limitations & Honest Notes

- No ground-truth bounding-box annotations were supplied for this video; therefore **no precision, recall, mAP, or accuracy metrics are claimed**.
- CPU execution was used because the default pip wheel installed `torch 2.16.0+cpu`.
- Object tracking is not implemented in Stage 5; counts represent per-frame detection instances only.
- Several frames had zero detections because the scene is an elevated sparse view with small/distant subjects or empty walkways at sampled 2.0s intervals.
