"""
setup.py — Dependency installer for YOLOv8 UAV SAR pipeline.
Run once before using any other script:  python setup.py
"""
import subprocess
import sys

REQUIRED = [
    "ultralytics>=8.0.0",
    "opencv-python>=4.8.0",
    "matplotlib>=3.7.0",
    "pandas>=2.0.0",
    "seaborn>=0.12.0",
    "PyYAML>=6.0",
    "torch>=2.0.0",
    "torchvision>=0.15.0",
]

def install(package: str) -> None:
    print(f"  → Installing {package} …")
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", package, "--upgrade", "-q"],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        print(f"    ✗ Failed: {result.stderr.strip()}")
    else:
        print(f"    ✓ Done")


def main() -> None:
    python = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    print(f"\n{'='*55}")
    print(f"  YOLOv8 UAV SAR Pipeline — Dependency Setup")
    print(f"  Python {python}")
    print(f"{'='*55}\n")

    for pkg in REQUIRED:
        install(pkg)

    # Verify critical imports
    print("\nVerifying critical imports …")
    try:
        import ultralytics
        print(f"  ✓ ultralytics {ultralytics.__version__}")
    except ImportError:
        print("  ✗ ultralytics not found — try: pip install ultralytics")

    try:
        import torch
        cuda = torch.cuda.is_available()
        print(f"  ✓ torch {torch.__version__}  |  GPU: {'✓ ' + torch.cuda.get_device_name(0) if cuda else '✗ No GPU detected'}")
    except ImportError:
        print("  ✗ torch not found")

    try:
        import cv2
        print(f"  ✓ opencv {cv2.__version__}")
    except ImportError:
        print("  ✗ opencv not found")

    print("\nSetup complete! Next step:  python verify_dataset.py\n")


if __name__ == "__main__":
    main()
