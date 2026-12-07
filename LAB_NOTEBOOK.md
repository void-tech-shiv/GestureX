# 30·V2 laboratory notebook
Prior local starter CPU execution (before repository import):
- 12 passed (11 gradient cases + 1 subject-split fixture).
- CPU float64 PyTorch parity, 100 steps; maximum scaled loss difference 4.395e-16 and maximum absolute gradient difference 5.551e-17.
- 72 synthetic optimizer runs completed. No real model accuracy or timing asserted.
Remote CI provides independent verification of repository code. Pending: physical webcam p95, real corpus seal, CUDA ladders and profiler, GPU-backed dgrad and MNIST proof, real optimizer grid, LR divergence knee, fused GPU integration and benchmarks. No week gate fully passed.
