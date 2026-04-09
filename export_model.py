"""
export_model.py — Export trained YOLOv8 model to ONNX and (optionally) TensorRT.

Usage:
    python export_model.py --weights runs/detect/sar_uav/weights/best.pt
    python export_model.py --weights best.pt --format onnx
    python export_model.py --weights best.pt --format engine  # TensorRT
"""
import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLOv8 Model Export")
    p.add_argument("--weights", default="D:/MLModel/runs/detect/sar_uav/weights/best.pt",
                   help="Path to trained best.pt")
    p.add_argument("--format",  default="onnx",
                   choices=["onnx", "engine", "torchscript", "openvino"],
                   help="Export format")
    p.add_argument("--imgsz",   default=640, type=int)
    p.add_argument("--device",  default=0,   help="GPU id or 'cpu'")
    p.add_argument("--half",    action="store_true",
                   help="FP16 half-precision (ONNX/TensorRT, GPU only)")
    p.add_argument("--batch",   default=1,   type=int,
                   help="Static batch size for export (1 = real-time UAV deployment)")
    p.add_argument("--simplify", action="store_true", default=True,
                   help="Simplify ONNX graph (recommended)")
    p.add_argument("--dynamic", action="store_true",
                   help="Dynamic axes for ONNX (variable batch size)")
    return p.parse_args()


def print_deployment_hint(fmt: str, out_path: Path) -> None:
    print(f"\n{'─'*60}")
    print("  Deployment Instructions")
    print(f"{'─'*60}")

    if fmt == "onnx":
        print("""
  ONNX can be deployed on:
    • Edge devices (Jetson, RPi, x86) via ONNX Runtime
    • Cloud (AWS, Azure, GCP) via ONNX Runtime
    • Browser via ONNX.js

  Quick inference test with ONNX Runtime:
    pip install onnxruntime-gpu
    python -c "
    import onnxruntime as ort, numpy as np, cv2
    sess = ort.InferenceSession(r'{path}')
    img  = cv2.resize(cv2.imread('test.jpg'), (640, 640))
    inp  = (img[...,::-1].transpose(2,0,1)[None] / 255.).astype('float32')
    out  = sess.run(None, {{sess.get_inputs()[0].name: inp}})
    print(out[0].shape)  # (1, num_boxes, 11)
    "
""".format(path=out_path))

    elif fmt == "engine":
        print("""
  TensorRT Engine — ultra-low latency inference on Nvidia GPUs.
  Requirements: CUDA, cuDNN, TensorRT >= 8.x, Ultralytics.

  Deploy:
    from ultralytics import YOLO
    model = YOLO(r'{path}')
    results = model.predict('drone_frame.jpg', conf=0.25)
""".format(path=out_path))

    elif fmt == "openvino":
        print("""
  OpenVINO — optimised for Intel CPUs / integrated GPUs / VPU.
  Deploy on Intel Movidius NCS2 or regular Intel CPU:
    from ultralytics import YOLO
    model = YOLO(r'{path}')
    results = model.predict('frame.jpg')
""".format(path=out_path))

    print(f"{'─'*60}\n")


def main() -> None:
    args = parse_args()

    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"\n✗ Weights not found: {weights_path}")
        return

    print(f"\n{'='*60}")
    print("  YOLOv8 UAV SAR — Model Export")
    print(f"{'='*60}")
    print(f"  Weights : {weights_path}")
    print(f"  Format  : {args.format}")
    print(f"  ImgSz   : {args.imgsz}  |  Batch : {args.batch}")
    print(f"  FP16    : {args.half}")
    print(f"{'='*60}\n")

    model = YOLO(str(weights_path))

    exported = model.export(
        format   = args.format,
        imgsz    = args.imgsz,
        device   = args.device,
        half     = args.half,
        batch    = args.batch,
        simplify = args.simplify,
        dynamic  = args.dynamic,
    )

    out_path = Path(str(exported))
    print(f"\n  ✓ Model exported to: {out_path}")
    print_deployment_hint(args.format, out_path)


if __name__ == "__main__":
    main()
