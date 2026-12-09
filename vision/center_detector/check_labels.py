"""Contact sheet of every label in one session, to check them before training.

    ../venv-train/bin/python check_labels.py handle_day1   -> previews/label_check_handle_day1.jpg

Each tile: zoom of the area round the click (1/7 of the image), red cross on the label, row number
on top
(the line in center_annotations.jsonl, counted from 1, to fix or delete). Negatives show the
whole frame with NEG. A good label sits on the middle of the metal key cylinder / nut.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
T, COLS = 240, 6
session = sys.argv[1]  # or a line range like 63-86
lines = (
    range(*[int(v) + k for k, v in enumerate(session.split("-"))]) if session[0].isdigit() else None
)

tiles = []
for n, line in enumerate((HERE / "center_annotations.jsonl").read_text().splitlines(), 1):
    r = json.loads(line)
    if (n not in lines) if lines else r["capture_session"] != session:
        continue
    img = cv2.imread(str(ROOT / r["image"]))
    if "center" in r:
        x, y = map(round, r["center"])
        h = round(max(img.shape[:2]) / 14)  # same field of view for phone photos and D405 frames
        pad = cv2.copyMakeBorder(img, h, h, h, h, cv2.BORDER_CONSTANT, value=(96, 96, 96))
        tile = cv2.resize(pad[y : y + 2 * h, x : x + 2 * h], (T, T), interpolation=cv2.INTER_CUBIC)
        cv2.drawMarker(tile, (T // 2, T // 2), (0, 0, 255), cv2.MARKER_CROSS, 24, 1)
    else:
        tile = cv2.resize(img, (T, round(T * img.shape[0] / img.shape[1])))
        tile = cv2.copyMakeBorder(tile, 0, T - tile.shape[0], 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(tile, "NEG", (5, T - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(tile, f"#{n}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    tiles.append(tile)

assert tiles, f"no labels for session {session}"
tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % COLS)
sheet = np.vstack([np.hstack(tiles[i : i + COLS]) for i in range(0, len(tiles), COLS)])
out = HERE / "previews" / f"label_check_{session}.jpg"
cv2.imwrite(str(out), sheet)
print(f"{len(tiles)} tiles -> {out}")
