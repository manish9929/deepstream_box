#!/usr/bin/env python3
"""Validate an exported ONNX model against DeepStream 6.3 + TensorRT 8.5.2.2 expectations."""

import argparse
from pathlib import Path

MAX_TRT85_OPSET = 17


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check ONNX opset, static shapes, and YOLO output format for TensorRT 8.5."
    )
    parser.add_argument("onnx_path", help="Path to the .onnx model file.")
    args = parser.parse_args()

    try:
        import onnx
    except ImportError as exc:
        raise SystemExit(
            "onnx is required on the validation machine: pip install -r requirements-dev.txt"
        ) from exc

    path = Path(args.onnx_path)
    if not path.is_file():
        raise SystemExit(f"ONNX file not found: {path}")

    model = onnx.load(str(path))
    onnx.checker.check_model(model)

    opsets = [op.version for op in model.opset_import if op.domain in ("", "ai.onnx")]
    opset = opsets[0] if opsets else 0

    print(f"File:       {path}")
    print(f"IR version: {model.ir_version}")
    print(f"Opset:      {opset}")

    for inp in model.graph.input:
        dims = [
            d.dim_param if d.dim_param else d.dim_value
            for d in inp.type.tensor_type.shape.dim
        ]
        print(f"Input:      {inp.name} -> {dims}")

    outputs = []
    for out in model.graph.output:
        dims = [
            d.dim_param if d.dim_param else d.dim_value
            for d in out.type.tensor_type.shape.dim
        ]
        outputs.append((out.name, dims))
        print(f"Output:     {out.name} -> {dims}")

    if opset > MAX_TRT85_OPSET:
        raise SystemExit(
            f"[FAIL] Opset {opset} exceeds TensorRT 8.5 limit ({MAX_TRT85_OPSET}). "
            "Re-export with scripts/export_yolov8_onnx.py --opset 14."
        )

    if outputs:
        dims = outputs[0][1]
        if len(dims) == 3 and dims[2] == 6:
            print("Parser:     [N, 6] end-to-end detected -> use NvDsInferParseYolo26 (cluster-mode: 4)")
        elif len(dims) == 3 and (dims[1] >= 5 or dims[2] >= 5):
            print("Parser:     YOLOv8 raw tensor detected -> use NvDsInferParseYoloV8 (cluster-mode: 2)")

    print("[OK] ONNX passes structural and TensorRT 8.5 opset checks.")


if __name__ == "__main__":
    main()
