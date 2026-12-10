#!/usr/bin/env python
"""Fast YOLO dataset augmentation with OpenCV.

Same knobs and box math as Augment Lab (the browser tool), but it runs on all
CPU cores with native OpenCV/numpy code.

Example:
    python augment.py my-dataset --out D:/datasets --copies 3 --rotation 15
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
BOX_COLORS = [
    (208, 246, 156), (120, 201, 255), (255, 201, 145), (212, 168, 247),
    (255, 181, 212), (142, 157, 255), (125, 232, 205),
]


@dataclass(frozen=True)
class Settings:
    copies: int
    rotation: float
    hflip: float
    vflip: float
    brightness: float
    contrast: float
    saturation: float
    hue: float
    blur: float
    noise: float
    min_visibility: float
    quality: int
    draw_boxes: bool
    fmt: str


@dataclass(frozen=True)
class Transform:
    angle: float
    flip_x: bool
    flip_y: bool
    brightness: float
    contrast: float
    saturation: float
    hue: float
    blur: float
    noise: float


def make_transform(s: Settings, rng: np.random.Generator) -> Transform:
    def rng_range(amount: float, center: float = 0.0) -> float:
        return center + (rng.random() * 2 - 1) * amount

    return Transform(
        angle=rng_range(s.rotation),
        flip_x=rng.random() * 100 < s.hflip,
        flip_y=rng.random() * 100 < s.vflip,
        brightness=rng_range(s.brightness, 100) / 100,
        contrast=rng_range(s.contrast, 100) / 100,
        saturation=rng_range(s.saturation, 100) / 100,
        hue=rng_range(s.hue),
        blur=rng.random() * s.blur,
        noise=rng.random() * s.noise,
    )


# ----------------------------------------------------------------------------
# Labels
# ----------------------------------------------------------------------------

def parse_labels(text: str, fmt: str) -> list[tuple[int, np.ndarray]]:
    """Return a list of (class_id, points[4,2] normalized)."""
    expected = 9 if fmt == "obb" else 5
    out: list[tuple[int, np.ndarray]] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != expected:
            continue
        try:
            values = [float(v) for v in parts]
        except ValueError:
            continue
        if not all(math.isfinite(v) for v in values):
            continue
        cls = int(values[0])
        if fmt == "obb":
            pts = np.array(values[1:], dtype=np.float64).reshape(4, 2)
        else:
            cx, cy, w, h = values[1:]
            pts = np.array(
                [[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                 [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]],
                dtype=np.float64,
            )
        mn, mx = pts.min(axis=0), pts.max(axis=0)
        if mx[0] - mn[0] <= 0 or mx[1] - mn[1] <= 0:
            continue
        out.append((cls, pts))
    return out


def format_labels(annotations: list[tuple[int, np.ndarray]], fmt: str) -> str:
    lines = []
    for cls, pts in annotations:
        if fmt == "obb":
            lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in pts.reshape(-1)))
        else:
            mn, mx = pts.min(axis=0), pts.max(axis=0)
            cx, cy = (mn + mx) / 2
            w, h = mx - mn
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def transform_boxes(
    annotations: list[tuple[int, np.ndarray]],
    t: Transform,
    width: int,
    height: int,
    fmt: str,
    min_visibility: float,
) -> list[tuple[int, np.ndarray]]:
    """Flip then rotate about the image centre, in pixel space; clip to image."""
    rad = math.radians(t.angle)
    c, s = math.cos(rad), math.sin(rad)
    out = []
    for cls, pts in annotations:
        px = (pts[:, 0] - 0.5) * width
        py = (pts[:, 1] - 0.5) * height
        if t.flip_x:
            px = -px
        if t.flip_y:
            py = -py
        tx = (px * c - py * s) / width + 0.5
        ty = (px * s + py * c) / height + 0.5
        moved = np.stack([tx, ty], axis=1)

        mn, mx = moved.min(axis=0), moved.max(axis=0)
        clipped_min = np.maximum(mn, 0)
        clipped_max = np.minimum(mx, 1)
        w, h = clipped_max - clipped_min
        if w <= 0.001 or h <= 0.001:
            continue
        full_area = (mx[0] - mn[0]) * (mx[1] - mn[1])
        if full_area > 0 and (w * h) / full_area < min_visibility:
            continue

        if fmt == "obb":
            pts_out = np.clip(moved, 0, 1)
        else:
            cx, cy = (clipped_min + clipped_max) / 2
            pts_out = np.array(
                [[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                 [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]]
            )
        out.append((cls, pts_out))
    return out


# ----------------------------------------------------------------------------
# Pixels
# ----------------------------------------------------------------------------

def color_matrix(t: Transform) -> tuple[np.ndarray, np.ndarray]:
    """Combined 3x3 matrix + offset emulating CSS brightness/contrast/saturate/hue-rotate.

    Works on BGR float images in 0..1. Returns (M, offset) so that out = in @ M.T + offset.
    """
    # Luminance weights (Rec. 601) in RGB order.
    lr, lg, lb = 0.213, 0.715, 0.072

    # hue-rotate matrix (RGB order), per the SVG/CSS filter spec.
    h = math.radians(t.hue)
    ch, sh = math.cos(h), math.sin(h)
    hue = np.array([
        [lr + ch * (1 - lr) + sh * (-lr), lg + ch * (-lg) + sh * (-lg), lb + ch * (-lb) + sh * (1 - lb)],
        [lr + ch * (-lr) + sh * 0.143, lg + ch * (1 - lg) + sh * 0.140, lb + ch * (-lb) + sh * (-0.283)],
        [lr + ch * (-lr) + sh * (-(1 - lr)), lg + ch * (-lg) + sh * lg, lb + ch * (1 - lb) + sh * lb],
    ])
    sat = t.saturation
    saturate = np.array([
        [lr + (1 - lr) * sat, lg - lg * sat, lb - lb * sat],
        [lr - lr * sat, lg + (1 - lg) * sat, lb - lb * sat],
        [lr - lr * sat, lg - lg * sat, lb + (1 - lb) * sat],
    ])

    m = saturate @ hue  # applied after brightness/contrast, in CSS order
    # brightness: v*b ; contrast: (v-0.5)*c+0.5  -> v*b*c + (0.5 - 0.5*c)
    scale = t.brightness * t.contrast
    offset_scalar = 0.5 - 0.5 * t.contrast
    m_total = m * scale
    offset = m @ np.full(3, offset_scalar)

    # Convert RGB-ordered matrix to BGR-ordered channels.
    perm = np.array([2, 1, 0])
    m_bgr = m_total[perm][:, perm]
    offset_bgr = offset[perm]
    return m_bgr.astype(np.float32), offset_bgr.astype(np.float32)


def render(image: np.ndarray, t: Transform, rng: np.random.Generator) -> np.ndarray:
    height, width = image.shape[:2]

    out = image
    if t.flip_x:
        out = cv2.flip(out, 1)
    if t.flip_y:
        out = cv2.flip(out, 0)

    if abs(t.angle) > 1e-6:
        rad = math.radians(t.angle)
        c, s = math.cos(rad), math.sin(rad)
        cx, cy = width / 2, height / 2
        # Same convention as the box math: [x', y'] = R @ [x, y] with y down.
        matrix = np.array(
            [[c, -s, cx - c * cx + s * cy],
             [s, c, cy - s * cx - c * cy]],
            dtype=np.float64,
        )
        out = cv2.warpAffine(
            out, matrix, (width, height),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
        )

    needs_color = (
        abs(t.brightness - 1) > 1e-4 or abs(t.contrast - 1) > 1e-4
        or abs(t.saturation - 1) > 1e-4 or abs(t.hue) > 1e-4
    )
    if needs_color or t.noise > 0:
        f = out.astype(np.float32) * (1.0 / 255.0)
        if needs_color:
            m, offset = color_matrix(t)
            f = cv2.transform(f, m) + offset
        if t.blur > 0.05:
            f = cv2.GaussianBlur(f, (0, 0), sigmaX=t.blur)
        if t.noise > 0:
            amp = t.noise * 2.55 / 255.0
            noise = rng.uniform(-amp, amp, size=(height, width, 1)).astype(np.float32)
            f += noise
        out = np.clip(f * 255.0 + 0.5, 0, 255).astype(np.uint8)
    elif t.blur > 0.05:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=t.blur)

    return out


def draw_boxes(image: np.ndarray, annotations, classes: list[str], fmt: str) -> None:
    h, w = image.shape[:2]
    thickness = max(2, round(min(w, h) / 260))
    scale = max(0.4, min(w, h) / 1400)
    for cls, pts in annotations:
        color = BOX_COLORS[cls % len(BOX_COLORS)]
        poly = (pts * [w, h]).round().astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(image, [poly], True, color, thickness, cv2.LINE_AA)
        label = classes[cls] if cls < len(classes) else f"class {cls}"
        x, y = poly[:, 0, :].min(axis=0)
        cv2.putText(image, label, (int(x), max(12, int(y) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, max(1, thickness // 2), cv2.LINE_AA)
        if fmt == "obb":
            for p in poly[:, 0, :]:
                cv2.circle(image, tuple(int(v) for v in p), thickness + 1, color, -1, cv2.LINE_AA)


# ----------------------------------------------------------------------------
# I/O (unicode-safe on Windows)
# ----------------------------------------------------------------------------

def read_image(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path: Path, image: np.ndarray, quality: int) -> None:
    ext = path.suffix.lower()
    params: list[int] = []
    if ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    elif ext == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, quality]
    elif ext == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    ok, buf = cv2.imencode(ext, image, params)
    if not ok:
        raise RuntimeError(f"Could not encode {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))


# ----------------------------------------------------------------------------
# Dataset discovery and worker
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Job:
    index: int
    image_path: Path
    label_path: Path | None
    rel_image: Path   # relative to images/
    rel_label: Path   # relative to labels/


def discover(src: Path) -> tuple[list[Job], Path | None]:
    images_dir = src / "images"
    labels_dir = src / "labels"
    if not images_dir.is_dir():
        raise SystemExit(f"No images/ folder in {src}")
    classes_file = next(
        (p for p in [src / "classes.txt", src / "classes.names"] if p.is_file()), None
    )
    jobs: list[Job] = []
    files = sorted(
        (p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: str(p).lower(),
    )
    for i, p in enumerate(files):
        rel = p.relative_to(images_dir)
        rel_label = rel.with_suffix(".txt")
        label = labels_dir / rel_label
        jobs.append(Job(i, p, label if label.is_file() else None, rel, rel_label))
    return jobs, classes_file


_WORKER: dict = {}


def _init_worker(settings: Settings, out_dir: str, classes: list[str], base_seed: int) -> None:
    cv2.setNumThreads(1)  # one process per core already; avoid oversubscription
    _WORKER.update(settings=settings, out=Path(out_dir), classes=classes, seed=base_seed)


def _process(job: Job) -> tuple[int, int, str | None]:
    s: Settings = _WORKER["settings"]
    out: Path = _WORKER["out"]
    classes: list[str] = _WORKER["classes"]
    try:
        image = read_image(job.image_path)
        if image is None:
            return job.index, 0, f"could not decode {job.image_path.name}"
        h, w = image.shape[:2]
        labels = (
            parse_labels(job.label_path.read_text(encoding="utf-8", errors="ignore"), s.fmt)
            if job.label_path else []
        )
        done = 0
        for copy in range(s.copies):
            rng = np.random.default_rng([_WORKER["seed"], job.index, copy])
            t = make_transform(s, rng)
            rendered = render(image, t, rng)
            boxes = transform_boxes(labels, t, w, h, s.fmt, s.min_visibility)
            if s.draw_boxes:
                draw_boxes(rendered, boxes, classes, s.fmt)
            suffix = f"_aug_{copy + 1:02d}"
            img_out = out / "images" / job.rel_image.with_name(job.rel_image.stem + suffix + job.rel_image.suffix)
            lbl_out = out / "labels" / job.rel_label.with_name(job.rel_label.stem + suffix + ".txt")
            write_image(img_out, rendered, s.quality)
            lbl_out.parent.mkdir(parents=True, exist_ok=True)
            lbl_out.write_text(format_labels(boxes, s.fmt), encoding="utf-8")
            done += 1
        return job.index, done, None
    except Exception as exc:  # report, don't kill the pool
        return job.index, 0, f"{job.image_path.name}: {exc}"



@dataclass
class RunResult:
    out_dir: Path
    done: int
    total: int
    seconds: float
    errors: list[str]
    cancelled: bool


def load_classes(classes_file: Path | None) -> list[str]:
    if not classes_file:
        return []
    return [line.strip() for line in classes_file.read_text(encoding="utf-8", errors="ignore").splitlines()
            if line.strip()]


def _print_progress(done: int, total: int, seconds: float) -> None:
    rate = done / seconds if seconds > 0 else 0
    print(f"\r{done}/{total}  {rate:,.1f} img/s  {seconds:,.1f}s", end="", flush=True)


def run(
    src: Path,
    settings: Settings,
    out_parent: Path | None = None,
    name: str | None = None,
    seed: int = 8241,
    workers: int | None = None,
    progress=None,
    should_cancel=None,
) -> RunResult:
    """Augment the dataset at `src`. `progress(done, total, seconds)` is called
    after every finished image; `should_cancel()` returning True stops the run."""
    src = Path(src).resolve()
    jobs, classes_file = discover(src)
    if not jobs:
        raise ValueError("No images found under images/.")
    classes = load_classes(classes_file)

    parent = (Path(out_parent) if out_parent else src.parent).resolve()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = parent / (name or f"{src.name}_augmented_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=False)
    if classes_file:
        shutil.copyfile(classes_file, out_dir / "classes.txt")

    total = len(jobs) * settings.copies
    workers = workers or os.cpu_count() or 1
    start = time.perf_counter()
    done = 0
    errors: list[str] = []
    cancelled = False
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(settings, str(out_dir), classes, seed),
    ) as pool:
        futures = [pool.submit(_process, job) for job in jobs]
        for fut in as_completed(futures):
            _, count, err = fut.result()
            done += count
            if err:
                errors.append(err)
            if progress:
                progress(done, total, time.perf_counter() - start)
            if should_cancel and should_cancel():
                cancelled = True
                for f in futures:
                    f.cancel()
                break
    return RunResult(out_dir, done, total, time.perf_counter() - start, errors, cancelled)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="dataset folder with images/, labels/, classes.txt")
    ap.add_argument("--out", type=Path, default=None,
                    help="parent folder for the output (default: next to the source)")
    ap.add_argument("--format", dest="fmt", choices=["bbox", "obb"], default="bbox")
    ap.add_argument("--copies", type=int, default=3)
    ap.add_argument("--rotation", type=float, default=15, help="max rotation in degrees (±)")
    ap.add_argument("--hflip", type=float, default=50, help="horizontal flip chance in %%")
    ap.add_argument("--vflip", type=float, default=0, help="vertical flip chance in %%")
    ap.add_argument("--brightness", type=float, default=18, help="± %% around 100")
    ap.add_argument("--contrast", type=float, default=15, help="± %% around 100")
    ap.add_argument("--saturation", type=float, default=20, help="± %% around 100")
    ap.add_argument("--hue", type=float, default=8, help="max hue rotation in degrees (±)")
    ap.add_argument("--blur", type=float, default=0.8, help="max gaussian blur sigma in px")
    ap.add_argument("--noise", type=float, default=4, help="max noise amount (0-100)")
    ap.add_argument("--min-visibility", type=float, default=0.0,
                    help="drop boxes whose visible area after clipping is below this fraction (0-1)")
    ap.add_argument("--quality", type=int, default=92, help="JPEG/WebP quality")
    ap.add_argument("--seed", type=int, default=8241)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--draw-boxes", action="store_true",
                    help="burn the transformed boxes into the images (for checking, not training)")
    ap.add_argument("--name", default=None, help="output folder name (default: <source>_augmented_<stamp>)")
    args = ap.parse_args(argv)

    src: Path = args.source.resolve()
    if not src.is_dir():
        ap.error(f"{src} is not a folder")

    settings = Settings(
        copies=args.copies, rotation=args.rotation, hflip=args.hflip, vflip=args.vflip,
        brightness=args.brightness, contrast=args.contrast, saturation=args.saturation,
        hue=args.hue, blur=args.blur, noise=args.noise, min_visibility=args.min_visibility,
        quality=args.quality, draw_boxes=args.draw_boxes, fmt=args.fmt,
    )

    print(f"source: {src}  format: {settings.fmt}  copies: {settings.copies}  workers: {args.workers}")
    try:
        result = run(src, settings, out_parent=args.out, name=args.name, seed=args.seed,
                     workers=args.workers, progress=_print_progress)
    except ValueError as exc:
        raise SystemExit(str(exc))
    print()
    print(f"done: {result.done} images in {result.seconds:.1f}s "
          f"({result.done / max(result.seconds, 1e-9):.1f} img/s) -> {result.out_dir}")
    for err in result.errors:
        print(f"  ! {err}", file=sys.stderr)
    return 1 if result.errors else 0


if __name__ == "__main__":
    sys.exit(main())
