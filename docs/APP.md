# Integrated local CO2 lab dashboard
Install requirements-app.txt and run python -m streamlit run app.py. Localhost only.
Camera source controls launch existing native OpenCV tools, not embedded browser video. Close the camera preview with Q before starting another. DShow index 0 can be a virtual camera: verify the actual physical feed.
CPU image benchmark follows the class repeated-prediction protocol (10 warmups, 3 × 200 default), not the camera SLO. CPU/GPU comparison is the same PyTorch FP32 matmul workload with synchronized timing and numerical parity, not gesture inference. No invented GPU results.
W2–W4 panels expose evidence and existing scripts. Real dataset seal, physical latency, GPU-backed autograd, complete optimizer evidence and course gates remain pending. No ONNX/TensorRT implementation in this snapshot.
