"""
inference.py — Run YOLOv8 inference on images, image directories, or video files.

Usage:
    python inference.py --source image.jpg
    python inference.py --source D:/MLModel/search-and-rescue-2/test/images
    python inference.py --source D:/footage/drone_clip.mp4
    python inference.py --source D:/footage/drone_clip.mp4 --conf 0.15  # higher recall
"""
import argparse
from pathlib import Path
from ultralytics import YOLO

# Priority class that should be highlighted (incapacitated victim)
PRIORITY_CLASS = "laying_down"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLOv8 UAV SAR Inference")
    p.add_argument("--weights", default="D:/MLModel/runs/detect/sar_uav/weights/best.pt",
                   help="Path to trained weights")
    p.add_argument("--source",  required=True,
                   help="Image path, directory, or video file")
    p.add_argument("--conf",    default=0.25,  type=float,
                   help="Confidence threshold (lower = more detections, better recall)")
    p.add_argument("--iou",     default=0.45,  type=float, help="NMS IoU threshold")
    p.add_argument("--imgsz",   default=640,   type=int)
    p.add_argument("--device",  default=0,     help="GPU id or 'cpu'")
    p.add_argument("--save",    action="store_true", default=True,
                   help="Save annotated output")
    p.add_argument("--save-txt", action="store_true",
                   help="Save detection results as .txt files")
    p.add_argument("--project", default="D:/MLModel/runs/detect",
                   help="Output project directory")
    p.add_argument("--name",    default="inference_out",
                   help="Output run name")
    p.add_argument("--show",    action="store_true",
                   help="Display results in window (for images)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"\n✗ Weights file not found: {weights_path}")
        print("  Run training first:  python train.py")
        return

    source = Path(args.source)
    if not source.exists():
        print(f"\n✗ Source not found: {source}")
        return

    print(f"\n{'='*60}")
    print("  YOLOv8 UAV SAR — Inference")
    print(f"{'='*60}")
    print(f"  Weights : {weights_path}")
    print(f"  Source  : {source}")
    print(f"  Conf    : {args.conf}  |  IoU : {args.iou}")
    print(f"{'='*60}\n")

    model = YOLO(str(weights_path))

    results = model.predict(
        source     = str(source),
        conf       = args.conf,
        iou        = args.iou,
        imgsz      = args.imgsz,
        device     = args.device,
        save       = args.save,
        save_txt   = args.save_txt,
        project    = args.project,
        name       = args.name,
        show       = args.show,
        stream     = True,       # memory-efficient for large directories / video
    )

    total_detections = 0
    priority_alerts  = 0

    for result in results:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            continue
        total_detections += len(boxes)
        names = result.names
        for cls_id in boxes.cls.int().tolist():
            if names[cls_id] == PRIORITY_CLASS:
                priority_alerts += 1

    out_dir = Path(args.project) / args.name
    print(f"\n  Summary")
    print(f"  {'─'*40}")
    print(f"  Total detections       : {total_detections}")
    print(f"  'laying_down' alerts   : {priority_alerts}  ← potential incapacitated victims")
    print(f"  Annotated output saved : {out_dir}")

    if priority_alerts > 0:
        print(f"\n  ⚠  ALERT: {priority_alerts} potential incapacitated victim(s) detected!")
        print(f"  → Review 'laying_down' detections immediately.\n")


if __name__ == "__main__":
    main()
