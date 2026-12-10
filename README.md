# Augmentor

YOLO dataset augmentation with OpenCV. Same controls and box math as
Augment Lab, but it runs on every CPU core in native code. Comes as a
desktop GUI and a command-line tool that share one engine.

```powershell
pip install -r requirements.txt
```

## GUI

Double-click **Start Augmentor.cmd** or run `python gui.py`. Choose the
dataset folder, pick the label format, adjust the sliders, flip between
Original / Augmented / Shuffle to preview with boxes, then
"Choose output & generate". Progress and speed show at the bottom left;
Cancel stops after the images in flight.

## Command line

```powershell
python augment.py C:\data\my-dataset --out D:\datasets --copies 3
```

Dataset layout: `images/` (optionally `train/`, `val/` inside), `labels/`
mirroring it, and `classes.txt`. Images without a label are treated as
background images. The output is a new timestamped folder next to the source
(or under `--out`) with the same layout and `_aug_NN` suffixes.

## Options

| flag | default | meaning |
|---|---|---|
| `--format bbox\|obb` | bbox | `class cx cy w h` or `class x1 y1 … x4 y4` |
| `--copies` | 3 | augmented copies per image |
| `--rotation` | 15 | max rotation in degrees, either way |
| `--hflip` / `--vflip` | 50 / 0 | flip chance in % |
| `--brightness` / `--contrast` / `--saturation` | 18 / 15 / 20 | ± % around 100 |
| `--hue` | 8 | max hue rotation in degrees |
| `--blur` | 0.8 | max gaussian sigma in px |
| `--noise` | 4 | max uniform noise amount (0–100) |
| `--min-visibility` | 0 | drop boxes with less than this fraction visible after clipping |
| `--quality` | 92 | JPEG/WebP quality |
| `--workers` | all cores | parallel processes |
| `--seed` | 8241 | makes runs reproducible |
| `--draw-boxes` | off | burn boxes into the images to check alignment |
| `--name` | auto | output folder name |

Rotation keeps the original image size, so corners may be cut off, exactly
as the browser tool did. Boxes are flipped, rotated, then clipped to the
image; box format boxes become the axis-aligned bounds of the rotated box.
