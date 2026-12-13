"""Train a two-output handle/nut center prototype with capture-session folds.

Outputs stay under runs/center_detector_session_cv. This script deliberately
starts from ImageNet only; it does not initialize from the earlier prototype,
which saw the validation images.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from PIL import Image
from torch import nn
from torch.nn import functional as F  # noqa: N812 (torch convention)
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
# FEATURES=rgb zeroes the LPF/HPF channels (same network) to measure what the filters add
FEATURES = os.environ.get("FEATURES", "rgb")
# EXTRA=d455 adds robot D455 frames with neither target as negatives and smaller target sizes
EXTRA = os.environ.get("EXTRA", "d455")
OUT = HERE / "runs" / f"center_detector_v2_{FEATURES}{'_' + EXTRA if EXTRA else ''}"
# sweep 112919 stop00-19 show only the cabinet front; from stop20 on the side edge (handle?) shows.
# The other sweeps and locate/ are kept out for testing false alarms on the robot camera.
D455_NEG = sorted(
    f for f in (ROOT / "data/sweep/20261209-112919/frames").glob("stop[01]?_*_color.png")
)
W, H, STRIDE = 640, 360, 4
TARGETS = ("handle_center", "nut_center")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
EPOCHS, STEPS, BATCH = (
    int(os.environ.get("EPOCHS", 20)),
    300,
    8,
)  # STEPS batches per epoch, sessions sampled evenly


def rows():
    out = [
        json.loads(s)
        for s in (HERE / "center_annotations.jsonl").read_text().splitlines()
        if json.loads(s).get("use_for_training", False)
    ]
    if EXTRA == "d455":
        out += [
            {
                "image": str(f.relative_to(ROOT)),
                "target": t,
                "visible": False,
                "capture_session": "d455_neg_112919",
            }
            for f in D455_NEG
            for t in TARGETS
        ]
    return out


def prep(row):
    rgb = np.asarray(Image.open(ROOT / row["image"]).convert("RGB"))
    h, w = rgb.shape[:2]
    scale = min(W / w, H / h)
    nw, nh = round(w * scale), round(h * scale)
    small = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((H, W, 3), 96, np.uint8)
    ox, oy = (W - nw) // 2, (H - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = small
    # negatives (target not in view) get a point far outside, so the heatmap stays empty
    xy = np.array(row.get("center", [-1e4, -1e4]), np.float32) * scale + [ox, oy]
    return canvas, xy


def augment(rgb, xy):
    # wide viewpoint range: v1 failed on a side view it had never seen
    a = random.uniform(-25, 25)
    s = random.uniform(0.3 if EXTRA == "d455" else 0.6, 1.6)
    m = np.vstack([cv2.getRotationMatrix2D((W / 2, H / 2), a, s), [0, 0, 1]])
    m[:2, 2] += [random.uniform(-0.25, 0.25) * W, random.uniform(-0.25, 0.25) * H]
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = (src + np.random.uniform(-0.12, 0.12, (4, 2)) * [W, H]).astype(np.float32)
    m = cv2.getPerspectiveTransform(src, dst) @ m
    image = cv2.warpPerspective(
        rgb, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )
    xy = cv2.perspectiveTransform(xy[None, None].astype(np.float64), m)[0, 0].astype(np.float32)
    f = image.astype(np.float32) / 255
    # light: the cell's lighting is unknown and the live frames were dim (lock found on 16/29 at
    # 0.4x with the old 0.7-1.3x range), so cover 0.3-2x, shadows lifted or crushed, tints
    f = np.clip((f - 0.5) * random.uniform(0.7, 1.3) + 0.5, 0, 1)
    f = np.clip(f * np.exp(random.uniform(np.log(0.3), np.log(2.0))), 0, 1)
    f = np.clip(f ** np.exp(random.uniform(np.log(0.6), np.log(1.7))), 0, 1)
    f *= np.array([random.uniform(0.75, 1.25) for _ in range(3)], np.float32)
    f += np.random.normal(0, random.uniform(0, 0.03), f.shape).astype(np.float32)
    image = np.clip(f * 255, 0, 255).astype(np.uint8)
    if random.random() < 0.2:
        image = cv2.GaussianBlur(image, (0, 0), random.uniform(0.4, 1.0))
    if random.random() < 0.2:
        glare = np.zeros((H, W), np.float32)
        rad = random.randrange(8, 38)
        cv2.circle(glare, (random.randrange(W), random.randrange(H)), rad, 1, -1)
        glare = cv2.GaussianBlur(glare, (0, 0), rad / 2)[..., None]
        image = np.clip(image * (1 - 0.2 * glare) + 255 * glare, 0, 255).astype(np.uint8)
    valid = 3 <= xy[0] < W - 3 and 3 <= xy[1] < H - 3
    return image, xy, valid


def features(rgb):
    f = rgb.astype(np.float32) / 255
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    low = cv2.GaussianBlur(gray, (0, 0), 5.0)
    high = np.clip((gray - low) * 5.0, -1, 1)
    rgb = (f - MEAN) / STD
    low = (low - 0.5) / 0.5
    if FEATURES == "rgb":
        low, high = low * 0, high * 0
    return (
        np.concatenate([rgb, low[..., None], high[..., None]], 2)
        .transpose(2, 0, 1)
        .astype(np.float32)
    )


class CenterSet(Dataset):
    def __init__(self, examples, augmenting):
        self.data = [(*prep(r), TARGETS.index(r["target"])) for r in examples]
        self.augmenting = augmenting
        n = {}
        for r in examples:
            n[r["capture_session"]] = n.get(r["capture_session"], 0) + 1
        self.weights = [1 / n[r["capture_session"]] for r in examples]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        rgb, xy, k = self.data[i % len(self.data)]
        visible = xy[0] > -1000  # negatives: target not in view
        if self.augmenting:
            rgb, xy, inside = augment(rgb, xy)
            visible = visible and inside
        heat = np.zeros((2, H // STRIDE, W // STRIDE), np.float32)
        if visible:
            yy, xx = np.mgrid[: H // STRIDE, : W // STRIDE]
            heat[k] = np.exp(
                -((xx - xy[0] / STRIDE) ** 2 + (yy - xy[1] / STRIDE) ** 2) / (2 * 1.5**2)
            )
        return (
            torch.from_numpy(features(rgb)),
            torch.from_numpy(heat),
            torch.tensor(k),
            torch.tensor(visible),
        )


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
        conv = nn.Conv2d(5, 64, 7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            conv.weight[:, :3] = r.conv1.weight
            conv.weight[:, 3:] = r.conv1.weight.mean(1, keepdim=True).repeat(1, 2, 1, 1) * 0.25
        self.stem = nn.Sequential(conv, r.bn1, r.relu, r.maxpool)
        self.c2, self.c3, self.c4, self.c5 = r.layer1, r.layer2, r.layer3, r.layer4
        self.lateral = nn.ModuleList(nn.Conv2d(c, 96, 1) for c in (64, 128, 256, 512))
        self.head = nn.Sequential(nn.Conv2d(96, 96, 3, padding=1), nn.ReLU(), nn.Conv2d(96, 2, 1))

    def forward(self, x):
        f2 = self.c2(self.stem(x))
        f3 = self.c3(f2)
        f4 = self.c4(f3)
        f5 = self.c5(f4)
        up = self.lateral[3](f5)
        for lat, feat, size in (
            (self.lateral[2], f4, (23, 40)),
            (self.lateral[1], f3, (45, 80)),
            (self.lateral[0], f2, (90, 160)),
        ):
            up = lat(feat) + F.interpolate(up, size=size, mode="bilinear", align_corners=False)
        return self.head(up)


def peak(hm):
    """Heatmap peak to a fraction of a cell: (x, y) in cells, height. A parabola through the log
    of the 3 cells each way is exact for the Gaussian the targets are drawn with."""
    iy, ix = np.unravel_index(hm.argmax(), hm.shape)
    xy = [float(ix), float(iy)]
    for d, (i, n) in enumerate(((ix, hm.shape[1]), (iy, hm.shape[0]))):
        if 0 < i < n - 1:
            at = (lambda j: hm[iy, j]) if d == 0 else (lambda j: hm[j, ix])
            a, b, c = (np.log(max(float(at(j)), 1e-6)) for j in (i - 1, i, i + 1))
            if a - 2 * b + c < 0:
                xy[d] += float(np.clip(0.5 * (a - c) / (a - 2 * b + c), -0.5, 0.5))
    return xy[0], xy[1], float(hm[iy, ix])


@torch.no_grad()
def infer(model, r, device):
    rgb, xy = prep(r)
    x = torch.from_numpy(features(rgb))[None].to(device)
    out = model(x)[0].float().cpu().numpy()
    k = TARGETS.index(r["target"])
    fx, fy, height = peak(out[k])
    p = np.array([fx * STRIDE, fy * STRIDE], np.float32)
    h, w = np.asarray(Image.open(ROOT / r["image"]).size)[::-1]
    scale = min(W / w, H / h)
    ox = (W - round(w * scale)) // 2
    oy = (H - round(h * scale)) // 2
    p = (p - [ox, oy]) / scale
    return p, height


def make_model(device):
    torch.manual_seed(73)
    np.random.seed(73)
    random.seed(73)
    return Net().to(device)


def train(examples, device, logpath):
    ds = CenterSet(examples, True)
    sampler = torch.utils.data.WeightedRandomSampler(ds.weights, STEPS * BATCH, replacement=True)
    loader = DataLoader(
        ds, batch_size=BATCH, sampler=sampler, num_workers=4, pin_memory=device == "cuda"
    )
    model = make_model(device)
    backbone = [p for n, p in model.named_parameters() if n.startswith(("stem", "c"))]
    head = [p for n, p in model.named_parameters() if not n.startswith(("stem", "c"))]
    opt = torch.optim.AdamW(
        [{"params": backbone, "lr": 3e-5}, {"params": head, "lr": 2e-4}], weight_decay=1e-4
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    logs = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = []
        for x, t, k, valid in loader:
            x, t, k, valid = x.to(device), t.to(device), k.to(device), valid.to(device)
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                pred = model(x)
                # both outputs learn from every image: handle and nut never share a frame here,
                # so a handle image also teaches "no nut" (without this both fire on either part)
                m = torch.ones((len(x), 2, 1, 1), device=device)
                loss = (((pred - t) ** 2) * m).sum() / (
                    m.sum() * pred.shape[-2] * pred.shape[-1] + 1e-6
                )
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach()))
        logs.append(f"epoch {epoch:02d}/{EPOCHS} loss={np.mean(losses):.6f}")
    Path(logpath).write_text("\n".join(logs) + "\n")
    return model.eval()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    allrows = rows()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    folds = []
    summary = []
    final_only = (
        os.environ.get("FINAL_ONLY") == "1"
    )  # deliverable model now, held-out scores from the full run
    for target, session in (
        [] if final_only else sorted({(r["target"], r["capture_session"]) for r in allrows})
    ):
        testrows = [r for r in allrows if r["target"] == target and r["capture_session"] == session]
        trainrows = [
            r for r in allrows if not (r["target"] == target and r["capture_session"] == session)
        ]
        if not any("center" in r for r in testrows):
            continue  # negatives-only session: nothing to locate
        if not any(r["target"] == target and "center" in r for r in trainrows):
            print(f"skip {session}: no other {target} session to train on")
            continue
        name = f"{target}_{session}"
        model = train(trainrows, device, OUT / f"fold_{name}.log")
        fold_dir = OUT / f"fold_{name}"
        fold_dir.mkdir(exist_ok=True)
        model.eval()
        errors = []
        negpeaks = []
        predrows = []
        for r in testrows:
            p, score = infer(model, r, device)
            row = {
                "image": r["image"],
                "target": target,
                "capture_session": session,
                "prediction": p.tolist(),
                "peak": score,
            }
            if "center" in r:
                gt = np.asarray(r["center"], float)
                err = float(np.linalg.norm(p - gt))
                errors.append(err)
                row.update(truth=gt.tolist(), error_px=err)
            else:
                negpeaks.append(score)
            predrows.append(row)
        (fold_dir / "predictions.json").write_text(json.dumps(predrows, indent=2) + "\n")
        folds.extend(predrows)
        line = (
            f"held out {name}: n={len(errors)}, median={np.median(errors):.1f}px, "
            f"p90={np.percentile(errors, 90):.1f}px, max={np.max(errors):.1f}px, "
            f"within 10px={np.mean(np.array(errors) < 10):.0%}"
            if errors
            else f"held out {name}: no positives"
        )
        if negpeaks:
            line += f", negatives={len(negpeaks)} max peak {max(negpeaks):.2f}"
        print(line, flush=True)
        summary.append(line)
    (OUT / "summary.txt").write_text("\n".join(summary) + "\n")
    (OUT / "session_cv.json").write_text(json.dumps(folds, indent=2) + "\n")
    # Train an all-reviewed-label model for visualization only. Nut has one capture session,
    # so this is not accompanied by a held-out nut score.
    final = train(allrows, device, OUT / "all_data_review_only.log")
    torch.save(
        {
            "state_dict": {
                k: v.half() if v.is_floating_point() else v
                for k, v in final.cpu().state_dict().items()
            },
            "keys": TARGETS,
            "features": FEATURES,
        },
        OUT / "center_detector.pt",
    )  # fp16: half the size
    final.eval()
    torch.onnx.export(
        final,
        torch.zeros(1, 5, H, W),
        str(OUT / "center_detector.onnx"),
        input_names=["rgb_lpf_hpf"],
        output_names=["center_heatmaps"],
        opset_version=17,
        dynamo=False,
    )
    print("saved all-label visualization model (not robot-ready) to", OUT)


if __name__ == "__main__":
    main()
