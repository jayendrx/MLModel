"""
train.py — Complete YOLOv8 training pipeline optimised for UAV / aerial SAR imagery.

Usage:
    python train.py                          # full training (100 epochs)
    python train.py --epochs 1 --imgsz 320  # smoke-test
    python train.py --model yolov8m.pt      # larger model
"""
import argparse
from pathlib import Path
from ultralytics import YOLO


# ─── Default Hyperparameters (UAV-tuned) ──────────────────────────────────────
DEFAULTS = dict(
    # ── Core ──────────────────────────────────────────────────────────────────
    model      = "yolov8s.pt",       # small model; swap to yolov8m/l for more accuracy
    data       = "D:/MLModel/data_uav.yaml",
    project    = "D:/MLModel/runs/detect",
    name       = "sar_uav",
    epochs     = 100,
    patience   = 20,                 # early stopping (no improvement for N epochs)
    batch      = 16,                 # lower if OOM; increase if GPU has headroom
    imgsz      = 640,                # 640×640 standard; try 1280 for high-res drone footage

    # ── Optimiser ─────────────────────────────────────────────────────────────
    optimizer  = "AdamW",
    lr0        = 1e-3,               # initial LR
    lrf        = 0.01,               # final LR = lr0 * lrf
    momentum   = 0.937,
    weight_decay = 5e-4,
    warmup_epochs = 3.0,

    # ── Hardware ──────────────────────────────────────────────────────────────
    device     = 0,                  # GPU 0; set to "cpu" to force CPU
    workers    = 4,

    # ── UAV Augmentations ─────────────────────────────────────────────────────
    mosaic     = 1.0,    # tile 4 images together — great for small object diversity
    mixup      = 0.1,    # blend two images — helps robustness
    copy_paste = 0.1,    # copy-paste instances — boosts small object recall

    degrees    = 15.0,   # rotation (UAV yaw variation)
    translate  = 0.2,    # translation offset
    scale      = 0.6,    # scale jitter — simulates altitude changes
    shear      = 2.0,    # shear (slight perspective)
    perspective = 0.0005, # lens distortion

    flipud     = 0.3,    # vertical flip (nadir/oblique mixed shots)
    fliplr     = 0.5,    # horizontal flip

    hsv_h      = 0.015,  # hue jitter (time-of-day variation)
    hsv_s      = 0.7,    # saturation jitter (haze/smoke conditions)
    hsv_v      = 0.4,    # brightness jitter (day/night, clouds)

    # ── Recall Booster ────────────────────────────────────────────────────────
    # Lower conf threshold at inference time to catch more victims.
    # During training, this affects anchor assignment:
    iou        = 0.7,    # NMS IoU threshold

    # ── Saving ────────────────────────────────────────────────────────────────
    save       = True,
    save_period = 10,    # save checkpoint every N epochs
    plots      = True,
    val        = True,
)
# ──────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLOv8 UAV SAR Training Pipeline")
    p.add_argument("--model",   default=DEFAULTS["model"],   help="Pretrained weights (e.g. yolov8s.pt)")
    p.add_argument("--data",    default=DEFAULTS["data"],    help="Path to data.yaml")
    p.add_argument("--epochs",  default=DEFAULTS["epochs"],  type=int)
    p.add_argument("--batch",   default=DEFAULTS["batch"],   type=int)
    p.add_argument("--imgsz",   default=DEFAULTS["imgsz"],   type=int)
    p.add_argument("--device",  default=DEFAULTS["device"],  help="GPU id or 'cpu'")
    p.add_argument("--name",    default=DEFAULTS["name"],    help="Run name in project directory")
    p.add_argument("--resume",  action="store_true",         help="Resume from last checkpoint")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    print(f"\n{'='*60}")
    print("  YOLOv8 UAV SAR — Training Pipeline")
    print(f"{'='*60}")
    print(f"  Model  : {args.model}")
    print(f"  Data   : {args.data}")
    print(f"  Epochs : {args.epochs}  |  Batch : {args.batch}  |  ImgSz : {args.imgsz}")
    print(f"  Device : {args.device}")
    print(f"{'='*60}\n")

    # Load pretrained model (transfer learning from COCO)
    model = YOLO(args.model)

    # Merge defaults with CLI overrides
    train_args = {**DEFAULTS}
    train_args.update(
        model   = args.model,
        data    = args.data,
        epochs  = args.epochs,
        batch   = args.batch,
        imgsz   = args.imgsz,
        device  = args.device,
        name    = args.name,
        resume  = args.resume,
    )
    # Remove keys YOLO.train() doesn't accept
    train_args.pop("model", None)

    results = model.train(**train_args)

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\n{'='*60}")
    print(f"  Training complete!")
    print(f"  Best weights : {best_weights}")
    print(f"  Results dir  : {results.save_dir}")
    print(f"\n  Next step: python validate.py --weights \"{best_weights}\"")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
