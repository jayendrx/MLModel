"""
validate.py — Post-training evaluation: mAP, precision, recall, confusion matrix.

Usage:
    python validate.py --weights runs/detect/sar_uav/weights/best.pt
    python validate.py --weights best.pt --split test   # evaluate on test split
"""
import argparse
from pathlib import Path
import pandas as pd
from ultralytics import YOLO

CLASS_NAMES = ["Running", "Walking", "laying_down", "not_defined", "seated", "stands"]

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLOv8 UAV SAR Validation")
    p.add_argument("--weights", required=True,                  help="Path to best.pt")
    p.add_argument("--data",    default="D:/MLModel/data_uav.yaml")
    p.add_argument("--split",   default="test", choices=["val", "test"])
    p.add_argument("--imgsz",   default=640,    type=int)
    p.add_argument("--batch",   default=16,     type=int)
    p.add_argument("--device",  default=0,      help="GPU id or 'cpu'")
    p.add_argument("--conf",    default=0.25,   type=float, help="Confidence threshold")
    p.add_argument("--iou",     default=0.6,    type=float, help="NMS IoU threshold")
    return p.parse_args()


def print_metrics_table(results) -> None:
    """Pretty-print per-class and overall metrics."""
    metrics = results.results_dict

    print(f"\n{'─'*65}")
    print(f"  {'Metric':<30} {'Value':>10}")
    print(f"{'─'*65}")
    for key in ["metrics/precision(B)", "metrics/recall(B)",
                "metrics/mAP50(B)", "metrics/mAP50-95(B)"]:
        val = metrics.get(key, 0.0)
        label = key.replace("metrics/", "").replace("(B)", "")
        print(f"  {label:<30} {val:>10.4f}")
    print(f"{'─'*65}")

    # Per-class breakdown (from maps attribute)
    print(f"\n  Per-class mAP50-95:")
    print(f"  {'Class':<20} {'mAP50-95':>10}")
    print(f"  {'─'*32}")
    ap_per_class = results.box.maps       # numpy array, one value per class
    for cid, (name, ap) in enumerate(zip(CLASS_NAMES, ap_per_class)):
        flag = " ← PRIORITY" if name == "laying_down" else ""
        print(f"  {name:<20} {ap:>10.4f}{flag}")
    print(f"  {'─'*32}")
    print(f"  {'Mean (mAP50-95)':<20} {float(ap_per_class.mean()):>10.4f}")


def main() -> None:
    args = parse_args()

    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"✗ Weights not found: {weights_path}")
        return

    print(f"\n{'='*60}")
    print("  YOLOv8 UAV SAR — Model Validation")
    print(f"{'='*60}")
    print(f"  Weights : {weights_path}")
    print(f"  Split   : {args.split}")
    print(f"  Conf    : {args.conf}  |  IoU : {args.iou}")
    print(f"{'='*60}\n")

    model = YOLO(str(weights_path))

    results = model.val(
        data    = args.data,
        split   = args.split,
        imgsz   = args.imgsz,
        batch   = args.batch,
        device  = args.device,
        conf    = args.conf,
        iou     = args.iou,
        plots   = True,        # saves confusion_matrix.png, PR curve, etc.
        save_json = True,      # COCO-style JSON for further analysis
    )

    print_metrics_table(results)

    out_dir = Path(results.save_dir)
    print(f"\n  Confusion matrix & PR curves saved to: {out_dir}")
    print(f"\n  ── Recall Tip for Rescue ──────────────────────────────")
    print(f"  Low recall on 'laying_down'? Try:")
    print(f"    1. Lower --conf to 0.15 at inference time")
    print(f"    2. Add more 'laying_down' images (augment/collect)")
    print(f"    3. Use class weights (focal loss) — set fl_gamma > 0 in train.py")
    print(f"  ────────────────────────────────────────────────────────\n")


if __name__ == "__main__":
    main()
