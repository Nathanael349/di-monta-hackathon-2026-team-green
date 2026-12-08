"""
Prepare a YOLO dataset from Label Studio exports or recorded RealSense frames,
and train a detector / segmentation model (e.g. ``Bolt`` and ``Knob``).

Usage:
    # 1. Build data/yolo_dataset/ from a Label Studio "YOLO with Images" export:
    python scripts/train_yolo.py prepare --source data/project-1

    # 2. Train and export best weights to data/models/best.pt:
    python scripts/train_yolo.py train --model yolo11n-seg.pt --epochs 100 --imgsz 640
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import yaml

DEFAULT_CLASSES = {0: "Bolt", 1: "Knob"}
DEFAULT_DATASET_DIR = Path("data/yolo_dataset")
DEFAULT_OUT_WEIGHTS = Path("data/models/best.pt")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _load_classes(source: Path | None) -> dict[int, str]:
    if source is not None:
        classes_txt = source / "classes.txt"
        if classes_txt.exists():
            lines = [line.strip() for line in classes_txt.read_text().splitlines() if line.strip()]
            if lines:
                return dict(enumerate(lines))
    return dict(DEFAULT_CLASSES)


def _find_pairs(source: Path) -> list[tuple[Path, Path | None]]:
    """Find image files in ``source`` (or ``source/images``) and match their ``.txt`` labels."""
    img_dir = source / "images" if (source / "images").is_dir() else source
    lbl_dir = source / "labels" if (source / "labels").is_dir() else source

    images = sorted(img_dir.glob("*_color.png"))
    if not images:
        images = sorted(
            p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )

    pairs: list[tuple[Path, Path | None]] = []
    for img in images:
        lbl = lbl_dir / f"{img.stem}.txt"
        pairs.append((img, lbl if lbl.exists() else None))
    return pairs


def _stratified_split(
    pairs: list[tuple[Path, Path | None]], val_ratio: float, seed: int
) -> tuple[list[tuple[Path, Path | None]], list[tuple[Path, Path | None]]]:
    """Split pairs into train/val while keeping every class in both splits when possible."""
    rng = random.Random(seed)
    groups: dict[str, list[tuple[Path, Path | None]]] = defaultdict(list)
    for img, lbl in pairs:
        key = "unlabeled"
        if lbl is not None:
            first_line = next((ln.strip() for ln in lbl.read_text().splitlines() if ln.strip()), "")
            if first_line:
                key = first_line.split()[0]
        groups[key].append((img, lbl))

    train_pairs: list[tuple[Path, Path | None]] = []
    val_pairs: list[tuple[Path, Path | None]] = []
    for key in sorted(groups):
        items = list(groups[key])
        rng.shuffle(items)
        n_val = max(1, round(len(items) * val_ratio)) if len(items) > 1 else 0
        val_pairs.extend(items[:n_val])
        train_pairs.extend(items[n_val:])
    return train_pairs, val_pairs


def prepare_dataset(
    source: Path | None,
    dataset_dir: Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Path:
    """Create YOLO folder layout, write dataset.yaml, and optionally split images/labels."""
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    for split in ("train", "val"):
        (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    classes = _load_classes(source)
    yaml_path = dataset_dir / "dataset.yaml"
    config = {
        "path": str(dataset_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": classes,
    }
    yaml_path.write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"Wrote {yaml_path} with classes {classes}")

    if source is not None:
        pairs = _find_pairs(source)
        if not pairs:
            print(f"No images found in {source}; created empty dataset folders.")
            return yaml_path

        train_pairs, val_pairs = _stratified_split(pairs, val_ratio=val_ratio, seed=seed)
        for split, split_pairs in (("train", train_pairs), ("val", val_pairs)):
            for img, lbl in split_pairs:
                shutil.copy2(img, dataset_dir / "images" / split / img.name)
                if lbl is not None:
                    shutil.copy2(lbl, dataset_dir / "labels" / split / lbl.name)

        n_lbl = sum(1 for _, lbl in pairs if lbl is not None)
        print(
            f"Prepared {len(train_pairs)} train and {len(val_pairs)} val images "
            f"({n_lbl}/{len(pairs)} labeled) in {dataset_dir}"
        )
    return yaml_path


def train_model(
    dataset_yaml: Path,
    base_model: str,
    epochs: int,
    imgsz: int,
    batch: int,
    device: str | None,
    out_weights: Path,
) -> Path:
    """Train an Ultralytics YOLO model and copy best.pt to ``out_weights``."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit('ultralytics is not installed. Run: pip install -e ".[vision]"') from exc

    if not dataset_yaml.exists():
        raise SystemExit(f"{dataset_yaml} not found. Run: python scripts/train_yolo.py prepare")

    if not Path(base_model).exists() and "/" not in base_model:
        cached = Path("data/models") / base_model
        cached.parent.mkdir(parents=True, exist_ok=True)
        base_model = str(cached)

    model = YOLO(base_model)
    results = model.train(
        data=str(dataset_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(Path("data/runs").resolve()),
        name="knob_and_m6",
        exist_ok=True,
        # Augmentations helpful for small datasets of metallic bolts & knobs
        degrees=15.0,
        translate=0.1,
        scale=0.35,
        fliplr=0.5,
        hsv_v=0.3,
    )
    best_src = Path(results.save_dir) / "weights" / "best.pt"
    if not best_src.exists():
        raise SystemExit(f"Training finished, but {best_src} was not created.")
    out_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_src, out_weights)
    print(f"Saved best weights to {out_weights}")
    return out_weights


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="create YOLO dataset layout and dataset.yaml")
    p_prep.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Label Studio export dir (with images/ + labels/) or folder of frames",
    )
    p_prep.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    p_prep.add_argument("--val-ratio", type=float, default=0.2)

    p_train = sub.add_parser("train", help="train YOLO and export data/models/best.pt")
    p_train.add_argument(
        "--data", type=Path, default=DEFAULT_DATASET_DIR / "dataset.yaml", help="dataset.yaml"
    )
    p_train.add_argument(
        "--model",
        default="yolo11n-seg.pt",
        help="pretrained checkpoint (yolo11n-seg.pt for polygon labels, yolo11n.pt for boxes)",
    )
    p_train.add_argument("--epochs", type=int, default=100)
    p_train.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="image size (640 for fast training; 1280 for small M6 bolts on D455 frames)",
    )
    p_train.add_argument("--batch", type=int, default=8)
    p_train.add_argument(
        "--device", default=None, help="cuda device (0), 'mps' (Apple Silicon), or 'cpu'"
    )
    p_train.add_argument("--out", type=Path, default=DEFAULT_OUT_WEIGHTS)

    args = parser.parse_args(argv)
    if args.cmd == "prepare":
        prepare_dataset(args.source, args.dataset_dir, val_ratio=args.val_ratio)
    else:
        train_model(
            dataset_yaml=args.data,
            base_model=args.model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            out_weights=args.out,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
