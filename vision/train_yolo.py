"""Train the YOLO ball detector (yolo_data.py) or, with --pose, the pocket
finder (pocket_data.py).

Hue augmentation is off: a ball's hue is its identity (the 3 and 5 differ
mostly by hue). Flips and mosaic are fine, the labels don't depend on them.

  uv run python train_yolo.py out/yolo_smoke/data.yaml --epochs 5 --model yolo11n.yaml
  uv run python train_yolo.py out/pockets_smoke/data.yaml --pose --epochs 5 --name pockets
  (yolo11n.yaml = from scratch; yolo11n.pt = COCO-pretrained, downloads ~5 MB;
   with --pose the defaults are yolo11n-pose.yaml / yolo11n-pose.pt)

Pose: flips and mosaic are off. Pocket keypoints are named by their image
position (clockwise from top-left), and a mirror flip would reverse that order.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("--model")
ap.add_argument("--pose", action="store_true", help="train the 6-pocket table finder")
ap.add_argument("--epochs", type=int, default=50)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--name", default="balls")
ap.add_argument("--device", default="mps")
ap.add_argument("--scale", type=float, default=None,
                help="random zoom range (Ultralytics default 0.5). Balls on the flattened table "
                     "are always ~28 px, so ~0.15 fits the ball detector better")
a = ap.parse_args()
model = a.model or ("yolo11n-pose.yaml" if a.pose else "yolo11n.yaml")
aug = dict(fliplr=0.0, flipud=0.0, mosaic=0.0) if a.pose else dict(fliplr=0.5, flipud=0.5, mosaic=1.0)
if a.scale is not None:
    aug["scale"] = a.scale
YOLO(model).train(
    data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
    project=str(Path(__file__).resolve().parent / "out" / "runs"), name=a.name, exist_ok=True, plots=False, amp=False,
    hsv_h=0.0, hsv_s=0.2, hsv_v=0.3, degrees=0, **aug,
)
