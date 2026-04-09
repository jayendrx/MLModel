"""
uav_realtime.py — Real-time YOLOv8 inference on a webcam or RTSP drone stream.

Features:
  • FPS counter overlay
  • Colour-coded boxes per class (red = laying_down / incapacitated victim)
  • Audible alert + screen flash when laying_down is detected
  • Headless (no display) mode for edge devices

Usage:
    python uav_realtime.py                                         # webcam 0
    python uav_realtime.py --source rtsp://192.168.1.1/stream      # drone RTSP
    python uav_realtime.py --source D:/footage/clip.mp4            # video file
    python uav_realtime.py --source 0 --headless                   # no window (edge)
    python uav_realtime.py --weights custom.pt --conf 0.2          # custom model
"""
import argparse
import time
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# ─── Class colour palette (BGR) ───────────────────────────────────────────────
CLASS_COLORS = {
    "Running":      (0,   200,  0),    # green
    "Walking":      (0,   200, 200),   # yellow-green
    "laying_down":  (0,     0, 255),   # RED — priority victim
    "not_defined":  (200, 200,   0),   # cyan
    "seated":       (255, 165,   0),   # orange
    "stands":       (180, 180, 180),   # grey
}
DEFAULT_COLOR = (200, 200, 200)
# ──────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLOv8 UAV Real-Time Inference")
    p.add_argument("--weights",  default="D:/MLModel/runs/detect/sar_uav/weights/best.pt")
    p.add_argument("--source",   default="0", help="Webcam id, RTSP url, or video file")
    p.add_argument("--conf",     default=0.20, type=float, help="Lower = higher recall")
    p.add_argument("--iou",      default=0.45, type=float)
    p.add_argument("--imgsz",    default=640,  type=int)
    p.add_argument("--device",   default=0,    help="GPU id or 'cpu'")
    p.add_argument("--headless", action="store_true", help="No display window (edge/server)")
    p.add_argument("--save",     default="",   help="Optional path to save output video")
    p.add_argument("--alert-beep", action="store_true",
                   help="Print console beep when laying_down detected")
    return p.parse_args()


def draw_overlay(frame: np.ndarray, result, fps: float, priority_count: int) -> np.ndarray:
    """Draw bounding boxes, labels, FPS, and alert banner on frame."""
    names = result.names

    if result.boxes is not None:
        for box in result.boxes:
            cls_id = int(box.cls.item())
            conf   = float(box.conf.item())
            name   = names[cls_id]
            color  = CLASS_COLORS.get(name, DEFAULT_COLOR)

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            # Thicker box for priority
            thickness = 3 if name == "laying_down" else 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            label = f"{name} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    # FPS counter
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)

    # Alert banner
    if priority_count > 0:
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - 50), (w, h), (0, 0, 180), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
        msg = f"⚠  VICTIM ALERT: {priority_count} laying_down detected!"
        cv2.putText(frame, msg, (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    return frame


def open_source(source: str):
    """Open a cv2.VideoCapture from webcam id, RTSP, or file."""
    try:
        idx = int(source)
        cap = cv2.VideoCapture(idx)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # reduce latency
        return cap
    except ValueError:
        return cv2.VideoCapture(source)


def main() -> None:
    args = parse_args()

    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"\n✗ Weights not found: {weights_path}")
        print("  Run training first:  python train.py")
        sys.exit(1)

    print(f"\n{'='*60}")
    print("  YOLOv8 UAV SAR — Real-Time Inference")
    print(f"{'='*60}")
    print(f"  Weights : {weights_path}")
    print(f"  Source  : {args.source}")
    print(f"  Conf    : {args.conf}  |  Device : {args.device}")
    print(f"  Press Q to quit.")
    print(f"{'='*60}\n")

    model = YOLO(str(weights_path))

    cap = open_source(args.source)
    if not cap.isOpened():
        print(f"✗ Cannot open source: {args.source}")
        sys.exit(1)

    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps_out = cap.get(cv2.CAP_PROP_FPS) or 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.save, fourcc, fps_out, (w, h))
        print(f"  Saving output to: {args.save}")

    prev_time = time.time()
    fps = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # ── Inference ──────────────────────────────────────────────────
            results = model.predict(
                source = frame,
                conf   = args.conf,
                iou    = args.iou,
                imgsz  = args.imgsz,
                device = args.device,
                verbose = False,
            )

            result = results[0]
            names  = result.names

            # Count priority class
            priority_count = 0
            if result.boxes is not None:
                for cls_id in result.boxes.cls.int().tolist():
                    if names[cls_id] == "laying_down":
                        priority_count += 1

            # FPS
            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-6))
            prev_time = now

            # Draw
            frame = draw_overlay(frame, result, fps, priority_count)

            if writer:
                writer.write(frame)

            if not args.headless:
                cv2.imshow("YOLOv8 UAV SAR", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break

            if priority_count > 0 and args.alert_beep:
                print(f"\a⚠  ALERT: {priority_count} victim(s) detected (laying_down)!")

    except KeyboardInterrupt:
        print("\n  Interrupted by user.")

    finally:
        cap.release()
        if writer:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()
        print("  Stream closed.\n")


if __name__ == "__main__":
    main()
