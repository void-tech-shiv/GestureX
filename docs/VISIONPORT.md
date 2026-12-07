# GestureX — VisionPort practical track v0.1–v0.5
The teacher's VisionPort roadmap and the individual SLM W1–W12 are separate tracks. Preserve all existing SLM code. This track ends at INT8/PTQ; no training or DDP added.
Model: HaGRIDv2 authors' YOLOv10n gesture detector, https://github.com/hukenovs/hagrid#models . Original published link: https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/models/YOLOv10n_gestures.pt . Weight download and checkpoint compatibility have not been verified here. Obtain only trusted original weights and review the upstream license. Save as models/YOLOv10n_gestures.pt. Do not commit weights or participant data. This detector draws boxes; MediaPipe skeleton demo is a separate CPU model.

## Install
Python 3.11 venv. pip install -r requirements-vision.txt. For CUDA use the PyTorch official installation selector for your driver, then verify torch.cuda.is_available(). For TensorRT install a compatible NVIDIA runtime and exporter dependencies; follow https://docs.ultralytics.com/integrations/tensorrt/ . Runtime versions and actual engine build must be verified locally.

## v0.1 basic detection
    python -m gesturex.vision live --camera 0 --backend dshow --device cpu
Use camera_preview to identify physical camera; change index/backend if virtual. Q exits.

## v0.2 and v0.3 same workload
    python -m gesturex.vision bench --image data/sample.jpg --device cpu --out runs/vision-cpu
    python -m gesturex.vision bench --image data/sample.jpg --device 0 --out runs/vision-gpu
10 warmups, 3 x 200 by default, batch 1, fixed 320 input. Synchronized model.predict wall time, excluding image file decode/camera. Do not compare to MediaPipe timings.

## v0.4 export and compare
    python -m gesturex.vision export --mode onnx
    python -m gesturex.vision export --mode fp16
    python -m gesturex.vision bench --weights models/exports/gesture-fp16.engine --image data/sample.jpg --device 0 --out runs/vision-fp16
FP16 means builder-selected precision, not necessarily every layer. Report artifact size and PyTorch allocator peak (not total GPU or TRT memory).

## v0.5 real PTQ
Prepare consented, annotated images under data/vision/images and corresponding YOLO labels under data/vision/labels (same relative paths, .txt). Class IDs must match checkpoint names. Create manifest with image path relative to data/vision, global subject ID, split train/val/test, background clean/clutter/moving. Use distinct people and no exact/near duplicates. Use train only for calibration (target 500 images; minimum 100 enforced), test only for final evaluation. Keep total local data including clips/caches <=25 GB. No unrelated COCO calibration.
    python -m gesturex.vision dataset --manifest data/vision/manifest.csv --root data/vision --out data/vision-seal
    python -m gesturex.vision export --mode int8 --data data/vision-seal/dataset.yaml
    python -m gesturex.vision bench --weights models/exports/gesture-int8.engine --image data/sample.jpg --device 0 --out runs/vision-int8
    python -m gesturex.vision eval --data data/vision-seal/dataset.yaml --device cpu --out runs/eval-fp32.json
    python -m gesturex.vision eval --weights models/exports/gesture-fp16.engine --data data/vision-seal/dataset.yaml --device 0 --out runs/eval-fp16.json
    python -m gesturex.vision eval --weights models/exports/gesture-int8.engine --data data/vision-seal/dataset.yaml --device 0 --out runs/eval-int8.json
Compare precision, recall, mAP50-95 and percentage-point drop on same held-out test. Per-subject accuracy, physical onset-to-action latency and video corpus requirements still need separate V2 evidence. Static image mAP is not gesture-onset accuracy. Engine size and speed may not improve. TensorRT engine is device/runtime specific; rebuild locally. No measured GPU or quantization results yet.
