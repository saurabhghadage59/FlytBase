# Stage 8 Report — Evaluation, Regression & Performance

## Regression Suite

- Command: `python -m pytest -v`
- Result: **`56 passed in 4.06s`** (Stages 1–6: config, schemas, dataset, ingestion, database, temporal intelligence, scoring & alerts, dashboard query service, real video perception, and Stage 6 end-to-end video-to-intelligence integration).
- Streamlit `AppTest`: **`12/12` renders passed with `exceptions=[]`** across both `Real Video Experiment (YOLO11n)` and `Synthetic Regression Dataset`.

## Real-Video Performance (CPU Backend)

- Hardware: Windows 11, AMD Ryzen 7 5800H, 16 GB RAM, NVIDIA RTX 3050 (4 GB VRAM; PyTorch wheel installed is `torch 2.16.0+cpu`, `cuda_available=False`).
- Sample video: `person-bicycle-car-detection.mp4` (`768×432`, `12.0 FPS`, `53.917s`, `647` frames).
- Sampling: `2.0s` interval → `27` frames extracted and processed with `yolo11n.pt` (`imgsz=640`, `conf=0.25`).
- End-to-end perception duration: **`7.355s`** (~`0.27s` per sampled frame including frame extraction, YOLO11n CPU inference, annotation rendering, and SQLite persistence).
- Not claimed as real-time; designed for reliable offline uploaded-video analysis.

## Video Source & Licensing Note

- Source: `https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/person-bicycle-car-detection.mp4`
- Intel IoT DevKit sample videos are publicly hosted for CV benchmarking/testing. Redistribution rights should be verified before bundling any third-party clip inside a public repository/deployment; prefer letting reviewers upload their own permitted clips in production deployments.
