# Video Event Replay

A local-only computer vision prototype for reviewing candidate events in a fixed, user-defined region: sustained lack of visible occupancy and possible handheld phone use. It accepts local recordings, produces an HTML review page and JSON metrics, and includes an event-level scoring utility. Predictions require human review and do not establish identity, intent, authorization, or misconduct.

## Quick start
Use Python 3.11 or 3.12 in a virtual environment. This example only replays fabricated bounding boxes; it does not need model weights.

```shell
python -m venv .venv
# Activate the virtual environment.
python app.py --out out_demo replay examples/detections.jsonl
python score.py out_demo/result.json examples/labels.json
```

Open `out_demo/index.html`. Use a new or empty output directory for each run.

## Optional recording inference

```shell
python -m pip install -r requirements-cpu.txt
python app.py --config config.json --out out_video scan approved_clip.mp4 --weights yolox_tiny.onnx --device cpu
python -m unittest discover -s tests -v
```

Obtain the [original raw-grid YOLOX-Tiny ONNX artifact](https://github.com/Megvii-BaseDetection/YOLOX/tree/main/demo/ONNXRuntime) separately and verify its provenance and terms before use. CUDA is optional: use a separate environment with `requirements-cuda.txt`, the matching NVIDIA drivers and [ONNX Runtime dependencies](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html), then pass `--device cuda`.

The settings and fixtures are for demonstration, not deployment thresholds. Use only authorized recordings. No identity matching, audio analysis, external calls, live stream connection, or storage of original frames is implemented. Results report candidate events, input health and offline processing time, not production readiness. Tested with synthetic inputs; field accuracy and performance have not been established. Third-party components are subject to their respective terms.
