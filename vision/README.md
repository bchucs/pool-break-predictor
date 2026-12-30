# vision: top-down photo → ball positions

Goal: take a top-down photo of a pool table and output a row in the same format
as the break dataset (`b{id}_x`, `b{id}_y`, `b{id}_status`, meters, portrait
table, head rail at y=0; dimensions read from `../data/breaks_100k/_meta.json`),
so the solids-or-stripes model can run on it.

Separate uv project so it doesn't touch the main `pyproject.toml`:

```bash
cd vision && uv sync
uv run python pipeline.py photo.jpg --debug out/labeled.jpg   # [--flip] [--corners x1,y1,...]
uv run python synth.py --n 30 --out out/synth                  # synthetic photos from real break layouts
uv run python eval_synth.py out/synth --debug out/debug        # accuracy on them
```

## Training data and models (current plan)

- **Ball detector**: YOLO11, 4 classes (cue, eight, solid, stripe), on the
  flattened table. `yolo_data.py` builds the data, `train_yolo.py` trains.
- **Table finder**: YOLO11-pose, one 'table' box + 6 pocket keypoints, on the raw
  photo. `pocket_data.py` builds the data, `train_yolo.py --pose` trains,
  `pockets.py` turns keypoints into the warp (no cushion-width guess).
  Keypoints are named by image position (clockwise from top-left corner, then
  side pockets by x+y) because the table is 180°-symmetric.
- Break end isn't needed: the solids/stripes model gets trained with 180° and
  mirror flips instead.

Training data now comes from pooltool's 3D renderer (`render3d.py`,
`render3d_data.py`): pooltool's 7-foot table with random cloth, rail, casting, pocket
and diamond colors, one of five solids/stripes ball sets, and phone-like shots
(`phone_camera`: 0-58° tilt from a long side, wide lens, landscape and portrait,
all six pockets in frame), with ceiling-light glare, exposure/blur/noise and
random backgrounds. Each render gives one pocket sample (raw photo) and one
ball sample (flattened with the true pockets plus jitter). Exact labels come
from projecting through the render camera. About 0.3 s per render.

```bash
# from the repo root (pooltool lives in the root env)
uv run --with opencv-python-headless python vision/render3d_data.py --n 5000 --out vision/out/data3d

# then train from vision/
cd vision
uv run python train_yolo.py out/data3d/pockets/data.yaml --pose --model yolo11n-pose.pt --epochs 80 --name pockets
uv run python train_yolo.py out/data3d/balls/data.yaml --model yolo11n.pt --epochs 80 --scale 0.15 --name balls
```

For the 20,000-render set (`colab/data3d_any.zip`) there are two notebooks that
train all three models: `colab/train_pool_vision.ipynb` for Google Colab, and
`kaggle/train_pool_vision.ipynb` for Kaggle, started from the command line with
`kaggle/kaggle.sh` (`data` once, then `train`; `fetch`, `progress`, `train` to
carry on after Kaggle's 12-hour limit). Both continue from the last saved epoch,
including progress copied over from the other one.

The raw photos also get labels for the rail's sights (the dots or diamonds), for
a third detector. `dots.py` fits the table to the pockets and sights together
(`pipeline.py --dot-weights`), and uses the pockets alone when a table has none.

After the ball detector, `pipeline.py` drops double detections (two boxes on one
ball, keeping the surer one) and `ball_height.py` corrects each position for the
ball's height above the cloth, using the camera position worked out from the
warp. Use uncropped photos: it assumes the lens center is the photo's center.
`eval3d.py score --no-height` turns the correction off, to compare.

Real photos: `pix2pockets_data.py` turns the pix2pockets dataset (CC BY 4.0,
credit Schiøtt, Petersen and Papadopoulos) into the same three sets, with the
pockets fitted from their rail sight labels. Download `8-Ball-Pool-3.zip` from
github.com/viktorseba/pix2pockets, unzip it into `out/pix2pockets/raw`, then
`uv run python pix2pockets_data.py fit out/pix2pockets/raw/8-Ball-Pool-3` (draws
contact sheets in `out/pix2pockets/sheets` to check) and
`uv run python pix2pockets_data.py build out/pix2pockets`. Add the `images/train` folders in
`out/pix2pockets/data` to the train lists and the `images/val` folders to the val
lists. Validation holds out whole events (`VAL_EVENTS`), because frames from one
event are near twins; never split these photos at random.

The older 2D painter (`synth.py`, `pocket_data.py`, `yolo_data.py`) still works
but looks nothing like a real table; it's kept for quick tests only.

## Pipeline (classical baseline)

1. **Table**: segment the cloth by its color, take the convex hull, fit a line
   to the middle of each side (corner pockets chamfer the corners) and
   intersect them. Homography to a 545×1041 px image of the playing surface
   (500 px/m) plus a 5 cm border, so balls against a rail stay in the picture. Manual `--corners`
   override for when segmentation fails.
2. **Orientation**: long side is made vertical automatically. Which end is the
   break end can't be told from a photo alone, so the user says so (`--flip`;
   in an app, "tap the break end").
3. **Balls**: on the warped image a ball is always ~14 px radius, so detection is
   circles of that size that aren't cloth.
4. **Identity by color and pattern, not the printed number** (numbers are often
   hidden): fraction of white pixels separates cue (mostly white), stripes
   (white caps plus a colored band) and solids (small white number spot); black
   fraction finds the 8; the ball's color picks the number within its group, with
   a one-to-one assignment so two balls can't both be "the 3".

Output: `balls` {id: (x, y)}, `unassigned` (detections it couldn't name), and
`row` in dataset columns. Balls not seen are marked pocketed.

## Baseline result (30 synthetic photos, break end given)

| | |
|---|---|
| table found | 30/30 |
| balls detected | 70% |
| group correct (cue / 8 / solid / stripe) | 65% |
| exact number correct | 59% |
| position error | median 2 mm, p90 4 mm |

Geometry is solid. Misses come from balls the same color as the cloth (green 6
and 14 on green, red 3 and maroon 7 on red), balls touching each other, and
cloth that's a similar color to the wood rail. That's what a learned detector
fixes.

## Model options for the detector / classifier

| Option | Pros | Cons |
|---|---|---|
| Classical CV (this baseline) | no data, no training, explainable | brittle to lighting, cloth-colored balls, clusters, glare |
| YOLO-style detector, 16 classes, on the warped table | fast, mature tooling, fine-tunes from a few hundred labels, runs on a phone | box centers are less precise than a keypoint model; Ultralytics YOLO is AGPL (RT-DETR / RF-DETR are Apache alternatives) |
| Heatmap / keypoint net (CenterNet-style U-Net) on the warped table | balls are a fixed size after warping, so this is a natural fit; sub-pixel centers; handles clusters; tiny model | custom training code |
| Two-stage: detector + small CNN classifier on ball crops | classifier trains easily on crops, color/pattern is local, easy to add more real examples | two models to maintain |
| General vision LLM on the photo | zero training | positions too imprecise for the model; slow and costly per image |

The table warp stays classical (it works), with a corner-keypoint model only if
real photos are too cluttered.

## Data

- **Synthetic**: `synth.py` already paints photos from the 100k simulated
  layouts with random cloth, rails, camera angle, lighting, blur and noise, with
  exact labels for free. It's a 2D painter; pooltool's 3D renderer (panda3d)
  could give more realistic shading, glare and shadows.
- **Real**: roughly 100–300 top-down phone photos of real tables in different
  rooms, labeled with ball id and center. Labeling is quick on the warped image
  (click a center, pick an id), and the baseline can pre-label so it's mostly
  corrections. Also ~30 held out as the real test set.
