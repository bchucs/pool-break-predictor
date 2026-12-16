"""Train the YOLO ball detector on a yolo_data.py dataset.

Hue augmentation is off: a ball's hue is its identity (the 3 and 5 differ
mostly by hue). Flips and mosaic are fine, the labels don't depend on them.

  uv run python train_yolo.py out/yolo_smoke/data.yaml --epochs 5 --model yolo11n.yaml
  (yolo11n.yaml = from scratch; yolo11n.pt = COCO-pretrained, downloads ~5 MB)
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("--model", default="yolo11n.yaml")
ap.add_argument("--epochs", type=int, default=50)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--name", default="balls")
ap.add_argument("--device", default="mps")
a = ap.parse_args()
YOLO(a.model).train(
    data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
    project=str(Path(__file__).resolve().parent / "out" / "runs"), name=a.name, exist_ok=True, plots=False, amp=False,
    hsv_h=0.0, hsv_s=0.2, hsv_v=0.3, fliplr=0.5, flipud=0.5, degrees=0, mosaic=1.0,
)
