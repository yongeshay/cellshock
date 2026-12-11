# Model weights

## `yolov8n.onnx`

- **What:** YOLOv8n ("nano") object detector by Ultralytics, exported to ONNX. Used by `engine/reframe.py` (`yolov8n:onnx`) to find people and objects when cropping footage to 9:16. It runs on `onnxruntime`; the `ultralytics` Python package is not a dependency.
- **Origin:** Ultralytics YOLOv8 pretrained COCO weights (https://github.com/ultralytics/ultralytics), exported to ONNX. The exact download URL was not recorded when the file was added (commit `064400f`, 9 Dec 2026).
- **Licence:** **AGPL-3.0** (GNU Affero General Public License v3.0), the licence Ultralytics publishes YOLOv8 code and model weights under. Ultralytics also sells an Enterprise License for use without AGPL obligations: https://www.ultralytics.com/license
- **What that means here:** under AGPL-3.0, free use requires the whole project that uses these weights to be released as open source under AGPL-3.0 (source available to everyone who uses it, including over a network). This repository is licensed under AGPL-3.0 for that reason: see [`LICENSE`](../../LICENSE) at the repository root. The alternatives would have been an Ultralytics Enterprise License or removing `yolov8n.onnx` and the YOLO detector from `engine/reframe.py`.

  This note records the obligation; it is not legal advice.
