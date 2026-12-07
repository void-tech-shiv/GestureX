# GestureX live studio (W1 visualization)

Inspired by the [official MediaPipe Gesture Recognizer demo](https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer). Uses the pretrained task file already installed for W1. No new dependency beyond requirements-camera.txt.

From repository root:
```cmd
python -m gesturex.demo
```

Optional flags: --camera 0, --hands 1 or 2, --confidence 0.65, --model gesture_recognizer.task.
Q or Esc closes the demo; L toggles the hand skeleton. The display is mirrored; handedness is the recognizer's output.

The studio displays 21 predicted landmarks per hand, skeleton connections, gesture label, classification score, FPS and inference-only timing. Score is not measured accuracy. P95 is a rolling 120-inference window and excludes capture, exposure and display. FPS measures the processed loop, not the camera's native rate. This is a presentation demo only; no OS controls or CSV logging. Run the unchanged gesturex.camera for W1 timing logs and the W1 physical latency protocol for the actual SLO. The pretrained visualization does not satisfy W8 keypoint training/PCK requirements.

No webcam or GPU execution has been verified for this new module yet.
