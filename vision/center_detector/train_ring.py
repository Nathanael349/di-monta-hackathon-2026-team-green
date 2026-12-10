"""Ring model: from a colour crop around the lock, the 14.5 mm key-cylinder ring as an ellipse.

    python train_ring.py   # held-out test by capture minute, then the final model

Colour only (no depth input): depth was used once, in label_rings.py, to pick which ring is the
14.5 mm one. At run time: crop 128 px around the centre detector's point -> ring centre, axes,
angle. Distance from the camera = fx * 14.5 mm / ring diameter in px (major axis), with no depth.

Augmentation: any rotation, scale 0.4-2x (rings of about 12-90 px, i.e. the D455 at 0.3-1 m),
the crop off-centre by up to 24 px (the detector's error), colour, blur, noise. The ellipse is
carried through the same warp, so the labels stay exact.
"""

import json
import os
import re
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
S = 128  # crop size, px
SCALE = np.array([2, 2, 40, 40, 40], np.float32)  # targets of order 1
STEPS = int(os.environ.get("STEPS", 2500))
FEATURES = os.environ.get("FEATURES", "rgb")  # or "rgb_lpf_hpf": + blurred gray and edge channels
OUT = "ring_model.pt" if FEATURES == "rgb" else f"ring_model_{FEATURES}.pt"
PRED: list = []  # every held-out prediction, for comparing / averaging variants
dev = "cuda" if torch.cuda.is_available() else "cpu"


def ellipse_matrix(a, b, ang_deg):
    r = np.radians(ang_deg)
    rot = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
    return rot @ np.diag([a * a, b * b]) @ rot.T


def decode(p):
    """Network output -> (cx, cy, a, b, angle) in crop px, a >= b."""
    p = np.asarray(p, float) / SCALE
    cx, cy = (p[0] + 0.5) * S, (p[1] + 0.5) * S
    m = np.array([[p[2], p[3]], [p[3], p[4]]]) * S * S
    w, v = np.linalg.eigh(m)
    w = np.maximum(w, 1e-6)
    return (
        cx,
        cy,
        float(np.sqrt(w[1])),
        float(np.sqrt(w[0])),
        float(np.degrees(np.arctan2(v[1, 1], v[0, 1]))),
    )


def sample(img, ring, rng, scale=None, jitter=24.0, rot=None, aug=True):
    cx, cy, a, b, ang = ring
    s = scale if scale is not None else float(np.exp(rng.uniform(np.log(0.4), np.log(2.0))))
    th = rot if rot is not None else rng.uniform(-180, 180)
    lin = cv2.getRotationMatrix2D((0, 0), th, s)[:, :2]
    off = rng.uniform(-jitter, jitter, 2) if jitter else np.zeros(2)
    t = np.array([S / 2, S / 2]) + off - lin @ np.array([cx, cy])
    aff = np.column_stack((lin, t))
    crop = cv2.warpAffine(
        img,
        aff,
        (S, S),
        flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    m = lin @ ellipse_matrix(a, b, ang) @ lin.T
    c = aff @ np.array([cx, cy, 1.0])
    if aug:
        crop = crop.astype(np.float32)
        crop = crop * rng.uniform(0.6, 1.4) + rng.uniform(-30, 30)
        crop = crop * rng.uniform(0.85, 1.15, 3)
        if rng.random() < 0.4:
            k = int(rng.choice([3, 5]))
            crop = cv2.GaussianBlur(crop, (k, k), 0)
        crop = crop + rng.normal(0, rng.uniform(0, 8), crop.shape)
        crop = np.clip(crop, 0, 255).astype(np.uint8)
    y = np.array([c[0] / S - 0.5, c[1] / S - 0.5, m[0, 0] / S**2, m[0, 1] / S**2, m[1, 1] / S**2])
    return crop, (y * SCALE).astype(np.float32)


def to_tensor(crops):
    x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    x = (x[:, [2, 1, 0]] - mean) / std  # BGR -> RGB
    if FEATURES == "rgb":
        return x
    # same recipe as the centre detector: low = gray blurred (sigma 5), high = gray - low (edges)
    lh = []
    for c in crops:
        g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        low = cv2.GaussianBlur(g, (0, 0), 5.0)
        lh.append(np.stack([(low - 0.5) / 0.5, np.clip((g - low) * 5.0, -1, 1)]))
    return torch.cat([x, torch.from_numpy(np.stack(lh))], 1)


def make_net():
    try:
        net = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    except Exception:  # offline without cached weights
        net = torchvision.models.resnet18()
    net.fc = torch.nn.Linear(512, 5)
    if FEATURES != "rgb":
        conv = torch.nn.Conv2d(5, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            conv.weight[:, :3] = net.conv1.weight
            conv.weight[:, 3:] = net.conv1.weight.mean(1, keepdim=True).repeat(1, 2, 1, 1) * 0.25
        net.conv1 = conv
    return net.to(dev)


def train(items, seed=0):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = make_net()
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=STEPS)
    net.train()
    for _ in range(STEPS):
        batch = [sample(*items[i], rng) for i in rng.integers(len(items), size=64)]
        x = to_tensor([c for c, _ in batch]).to(dev)
        y = torch.from_numpy(np.stack([t for _, t in batch])).to(dev)
        loss = torch.nn.functional.smooth_l1_loss(net(x), y, beta=0.05)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return net.eval()


@torch.no_grad()
def evaluate(net, items, rng):
    """Centre error (px at the image's own scale) and major-axis error (%), crop off by 12 px."""
    ce, de = [], []
    for img, ring in items:
        for scale in (0.5, 1.0):
            crop, y = sample(img, ring, rng, scale=scale, jitter=12, rot=0, aug=False)
            p = decode(net(to_tensor([crop]).to(dev))[0].cpu().numpy())
            t = decode(y)
            PRED.append({"scale": scale, "pred": p, "truth": t})
            ce.append(np.hypot(p[0] - t[0], p[1] - t[1]) / scale)
            de.append(abs(p[2] - t[2]) / t[2] * 100)
    return np.array(ce), np.array(de)


def main():
    rows = [json.loads(s) for s in (HERE / "ring_annotations.jsonl").read_text().splitlines()]
    items = [(cv2.imread(str(ROOT / r["image"])), r["ring"]) for r in rows]
    # frames a few seconds apart look alike: hold out whole capture minutes, not single frames
    minute = [re.search(r"T(\d{4})", r["image"]).group(1) for r in rows]
    groups = sorted(set(minute))
    folds = [groups[i::4] for i in range(4)]
    rng = np.random.default_rng(1)
    ce, de = [], []
    for k, held in enumerate(folds):
        tr = [it for it, m in zip(items, minute, strict=True) if m not in held]
        te = [it for it, m in zip(items, minute, strict=True) if m in held]
        net = train(tr, seed=k)
        c, d = evaluate(net, te, rng)
        ce += list(c)
        de += list(d)
        print(
            f"fold {k}: {len(te)} held-out frames, centre median {np.median(c):.1f} px, "
            f"diameter median {np.median(d):.1f} %",
            flush=True,
        )
    ce, de = np.array(ce), np.array(de)
    print(
        f"held out, all: centre median {np.median(ce):.1f} px (90 %: {np.percentile(ce, 90):.1f}),"
        f" diameter median {np.median(de):.1f} % (90 %: {np.percentile(de, 90):.1f})"
    )
    (HERE / f"runs/ring_heldout_{FEATURES}.json").write_text(json.dumps(PRED))
    if os.environ.get("SKIP_FINAL"):
        return
    net = train(items, seed=99)
    torch.save(
        {
            "state_dict": {k: v.half() for k, v in net.state_dict().items()},
            "S": S,
            "ring_mm": 14.5,
            "features": FEATURES,
        },
        HERE / f"runs/{OUT}",
    )
    print(f"saved runs/{OUT}")


if __name__ == "__main__":
    main()
