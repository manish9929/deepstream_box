#!/usr/bin/env python3
"""Export Ultralytics YOLO (YOLOv8 / YOLO26) to static ONNX compatible with TensorRT 8.5 (DeepStream 6.3)."""

import argparse
import shutil
from pathlib import Path

MAX_TRT85_OPSET = 17


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export YOLO to static ONNX (opset <= 17) for DeepStream 6.3 + TensorRT 8.5."
    )
    parser.add_argument(
        "--weights",
        default="yolov8n.pt",
        help="Path or Ultralytics model name (e.g. yolov8n.pt, yolo26m.pt).",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Output ONNX base name without extension (defaults to weights stem).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Square input size (default: 640).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=1,
        help="Static batch size (default: 1).",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=14,
        help="ONNX opset version <= 17 for TensorRT 8.5.2.2 (default: 14).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Destination directory for exported .onnx (default: models/<name>).",
    )
    args = parser.parse_args()

    if args.opset > MAX_TRT85_OPSET:
        raise SystemExit(
            f"Opset {args.opset} is unsupported by TensorRT 8.5 (max opset {MAX_TRT85_OPSET}). "
            "Use --opset 14 (recommended) or up to 17."
        )

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            f"Failed to import ultralytics ({exc}). Install dev deps: pip install -r requirements-dev.txt"
        ) from exc

    base_name = args.name or Path(args.weights).stem
    model = YOLO(args.weights)
    exported_path = Path(
        model.export(
            format="onnx",
            imgsz=args.imgsz,
            batch=args.batch,
            opset=args.opset,
            simplify=True,
            dynamic=False,
            half=False,  # Keep FP32 ONNX; TensorRT 8.5 builds FP16 engine via network-mode=2
        )
    )

    out_dir = Path(args.out_dir) if args.out_dir else Path("models") / base_name
    out_dir.mkdir(parents=True, exist_ok=True)
    dest_path = out_dir / f"{base_name}.onnx"
    if exported_path.resolve() != dest_path.resolve():
        shutil.move(str(exported_path), str(dest_path))

    print(f"Exported ONNX (opset={args.opset}) ready for DeepStream 6.3: {dest_path}")


if __name__ == "__main__":
    main()
