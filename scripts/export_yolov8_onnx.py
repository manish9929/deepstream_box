#!/usr/bin/env python3
"""Export Ultralytics YOLO nano/small to static ONNX compatible with TensorRT 8.5 (DeepStream 6.3)."""

import argparse
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export YOLO to static ONNX (opset 12) for DeepStream 6.3 + TensorRT 8.5."
    )
    parser.add_argument(
        "--weights",
        default="yolov8n.pt",
        help="Path or Ultralytics model name (e.g. yolov8n.pt, yolov8s.pt).",
    )
    parser.add_argument(
        "--name",
        default="yolov8n",
        help="Output ONNX base name without extension (default: yolov8n).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Square input size (default: 640).",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=12,
        help="ONNX opset version compatible with TensorRT 8.5 (default: 12).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Destination directory for exported .onnx (default: models/<name>).",
    )
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "ultralytics is required on the export machine: pip install ultralytics onnx onnxsim"
        ) from exc

    model = YOLO(args.weights)
    exported_path = Path(
        model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=args.opset,
            simplify=True,
            dynamic=False,
            half=False,  # Keep FP32 ONNX; TensorRT 8.5 builds FP16 engine via network-mode=2
        )
    )

    out_dir = Path(args.out_dir) if args.out_dir else Path("models") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    target_name = f"{args.name}.onnx" if args.name else exported_path.name
    dest_path = out_dir / target_name
    if exported_path.resolve() != dest_path.resolve():
        shutil.move(str(exported_path), str(dest_path))

    print(f"Exported ONNX ready for DeepStream 6.3: {dest_path}")


if __name__ == "__main__":
    main()
