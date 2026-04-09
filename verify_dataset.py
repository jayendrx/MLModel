"""
verify_dataset.py — Validates dataset structure, label format, and class distribution.
Usage:  python verify_dataset.py
"""
import os
import glob
from pathlib import Path
from collections import defaultdict

# ─── Configuration ────────────────────────────────────────────────────────────
DATASET_ROOT = Path("D:/MLModel/search-and-rescue-2")
SPLITS = ["train", "valid", "test"]
CLASS_NAMES = ["Running", "Walking", "laying_down", "not_defined", "seated", "stands"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# ──────────────────────────────────────────────────────────────────────────────


def check_split(split: str) -> dict:
    img_dir = DATASET_ROOT / split / "images"
    lbl_dir = DATASET_ROOT / split / "labels"

    images = sorted([p for p in img_dir.glob("*") if p.suffix.lower() in IMG_EXTS])
    labels = sorted(list(lbl_dir.glob("*.txt")))

    img_stems = {p.stem for p in images}
    lbl_stems = {p.stem for p in labels}

    missing_labels = img_stems - lbl_stems
    orphan_labels  = lbl_stems - img_stems
    class_counts   = defaultdict(int)
    format_errors  = []

    for lbl_path in labels:
        with open(lbl_path) as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    format_errors.append(f"{lbl_path.name}:{line_no} — expected 5 fields, got {len(parts)}")
                    continue
                try:
                    cls_id = int(parts[0])
                    coords = [float(x) for x in parts[1:]]
                    if not all(0.0 <= v <= 1.0 for v in coords):
                        format_errors.append(f"{lbl_path.name}:{line_no} — coordinates out of [0,1] range")
                    if cls_id < 0 or cls_id >= len(CLASS_NAMES):
                        format_errors.append(f"{lbl_path.name}:{line_no} — unknown class id {cls_id}")
                    else:
                        class_counts[cls_id] += 1
                except ValueError:
                    format_errors.append(f"{lbl_path.name}:{line_no} — non-numeric value")

    return {
        "images":          len(images),
        "labels":          len(labels),
        "missing_labels":  missing_labels,
        "orphan_labels":   orphan_labels,
        "class_counts":    dict(class_counts),
        "format_errors":   format_errors,
    }


def print_section(title: str) -> None:
    print(f"\n{'─'*55}")
    print(f"  {title}")
    print(f"{'─'*55}")


def main() -> None:
    print(f"\n{'='*55}")
    print("  YOLOv8 UAV SAR — Dataset Verification")
    print(f"{'='*55}")
    print(f"  Root : {DATASET_ROOT}")

    if not DATASET_ROOT.exists():
        print(f"\n  ✗ Dataset root not found: {DATASET_ROOT}")
        return

    all_class_totals = defaultdict(int)
    overall_ok = True

    for split in SPLITS:
        print_section(f"Split: {split.upper()}")
        r = check_split(split)

        print(f"  Images  : {r['images']}")
        print(f"  Labels  : {r['labels']}")

        if r["missing_labels"]:
            overall_ok = False
            print(f"  ✗ Images without labels ({len(r['missing_labels'])}): "
                  + ", ".join(list(r["missing_labels"])[:5])
                  + ("…" if len(r["missing_labels"]) > 5 else ""))
        else:
            print("  ✓ All images have matching label files")

        if r["orphan_labels"]:
            print(f"  ⚠ Orphan labels (no image): {len(r['orphan_labels'])}")

        if r["format_errors"]:
            overall_ok = False
            print(f"  ✗ Format errors ({len(r['format_errors'])}):")
            for e in r["format_errors"][:5]:
                print(f"      {e}")
            if len(r["format_errors"]) > 5:
                print(f"      … and {len(r['format_errors']) - 5} more")
        else:
            print("  ✓ All label files pass format check")

        print("\n  Class distribution:")
        for cid, name in enumerate(CLASS_NAMES):
            count = r["class_counts"].get(cid, 0)
            all_class_totals[cid] += count
            bar = "█" * min(count // max(max(r["class_counts"].values(), default=1), 1) * 20, 20)
            print(f"    [{cid}] {name:<15} {count:>5}  {bar}")

    print_section("Overall Class Totals")
    total_annotations = sum(all_class_totals.values())
    for cid, name in enumerate(CLASS_NAMES):
        count = all_class_totals[cid]
        pct = 100 * count / total_annotations if total_annotations else 0
        print(f"  [{cid}] {name:<15} {count:>6}  ({pct:5.1f}%)")

    print(f"\n  Total annotations : {total_annotations}")
    print(f"\n  {'✓ Dataset OK — ready for training!' if overall_ok else '✗ Issues found — fix before training.'}\n")


if __name__ == "__main__":
    main()
