# GestureX | Project 30 · V2
Cross-user and cluttered-background gesture interface — KL University DLAC (25CS3112E).

[Official workbook](https://y25btech.klef.in/slm/25CS3112E.html#p30)

Current scope: CO1–CO2, W1–W4. Target: subject-independent accuracy and physical gesture-onset-to-action p95 below 100 ms. No measured SLO achievement yet.

## Windows quick start
Use Python 3.11, not 3.14, for camera compatibility. From the repository:
    py -3.11 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements-camera.txt
    .\.venv\Scripts\python.exe -m pytest -q
    .\.venv\Scripts\python.exe -m gesturex.parity
Download the official MediaPipe task as gesture_recognizer.task (see W1). Run:
    .\.venv\Scripts\python.exe -m gesturex.camera --subject P01 --background clean --out runs/P01-clean.csv
Press Q to quit. The baseline is a UI-only action counter, not OS control.

## Versioned development snapshots
| Target | Scope | Evidence |
|---|---|---|
| v0.1 | [W1 webcam baseline](docs/W1.md) | Hardware baseline pending |
| v0.2 | [W2 data and CUDA](docs/W2.md) | Fixture only; real seal and GPU pending |
| v0.3 | [W3 autograd](docs/W3.md) | CPU checks; GPU proof pending |
| v0.4 | [W4 optimizers](docs/W4.md) | Synthetic smoke; actual training pending |

Separate W1–W4 commits record implementation progress. They are not completed weekly gates or stable releases. See [laboratory notebook](LAB_NOTEBOOK.md). No W5–W12 implementation.

Never commit raw participant recordings, private data, trained task binaries or unverified benchmark numbers. Use subject IDs, consent and local data storage. The raw clip cap is 25 GB; track total disk use separately. For V2 measure each held-out subject across clean, cluttered and moving backgrounds; include misses and wrong actions.

## Live gesture studio
Run `python -m gesturex.demo` for the Google-inspired hand skeleton, gesture score, two-hand preview and FPS dashboard. See [demo guide](docs/LIVE_DEMO.md). The original W1 measurement command remains unchanged.

## Integrated local lab dashboard
Install `python -m pip install -r requirements-app.txt` and run `python -m streamlit run app.py`. See [application guide](docs/APP.md). Live camera uses a local desktop window; benchmarks and reports appear in Streamlit.

## VisionPort practical track — v0.1 to v0.5
Separate from individual SLM weeks: pretrained YOLO gesture detection, baseline, CUDA, FP16/TensorRT and INT8/PTQ. See [setup and experiment protocol](docs/VISIONPORT.md). Implementation scaffolding only until checkpoint, real data and hardware are verified. No v0.6+.
