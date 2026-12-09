"""Click the centre on capture frames; appends rows to center_annotations.jsonl.

    python3 label_centers.py captures/handle_day1 handle_center [--step 3]
    python3 label_centers.py captures/nut_day1 nut_center

Left click = centre here.  Enter = same spot as the last click.  n = target NOT in view
(negative example).  s = skip (blurred, unsure, occluded).  b = undo last row.  q = quit.
Frames already in the file are skipped, so you can stop and resume.
Uses system python3 (Tk); the training venv's OpenCV has no GUI.
"""

import argparse
import json
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageTk

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LABELS = HERE / "center_annotations.jsonl"
ZOOM = 1.5

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("target", choices=["handle_center", "nut_center"])
ap.add_argument(
    "--step", type=int, default=3, help="label every Nth frame (neighbours are near-duplicates)"
)
args = ap.parse_args()

folder = (HERE / args.folder).resolve()
session = folder.name
done = {json.loads(s)["image"] for s in LABELS.read_text().splitlines() if s.strip()}
frames = [
    p
    for p in sorted(folder.glob("*_color.png"))[:: args.step]
    if str(p.relative_to(ROOT)) not in done
]
print(f"{len(frames)} frames to label in {session}")

root = tk.Tk()
canvas = tk.Canvas(root, highlightthickness=0)
canvas.pack()
state = {"i": 0, "last": None, "written": []}


def show():
    if state["i"] >= len(frames):
        print("done")
        root.destroy()
        return
    img = Image.open(frames[state["i"]])
    img = img.resize((round(img.width * ZOOM), round(img.height * ZOOM)))
    state["tk"] = ImageTk.PhotoImage(img)
    canvas.config(width=img.width, height=img.height)
    canvas.delete("all")
    canvas.create_image(0, 0, anchor="nw", image=state["tk"])
    if state["last"]:
        x, y = (c * ZOOM for c in state["last"])
        canvas.create_oval(x - 6, y - 6, x + 6, y + 6, outline="yellow", width=2)
    root.title(
        f"{session} {args.target}  {state['i'] + 1}/{len(frames)}  "
        "click | Enter=last | n=not visible | s=skip | b=undo | q=quit"
    )


def write(center):
    row = {
        "image": str(frames[state["i"]].relative_to(ROOT)),
        "target": args.target,
        "capture_session": session,
        "use_for_training": True,
        "review_status": "clicked",
    }
    if center is None:
        row["visible"] = False
    else:
        row["center"] = [round(center[0], 1), round(center[1], 1)]
    with LABELS.open("a") as f:
        f.write(json.dumps(row) + "\n")
    state["written"].append(state["i"])
    state["i"] += 1
    show()


def click(e):
    state["last"] = (e.x / ZOOM, e.y / ZOOM)
    write(state["last"])


def key(e):
    k = e.keysym
    if k == "Return" and state["last"]:
        write(state["last"])
    elif k == "n":
        write(None)
    elif k == "s":
        state["i"] += 1
        show()
    elif k == "b" and state["written"]:
        lines = LABELS.read_text().splitlines()
        LABELS.write_text("\n".join(lines[:-1]) + "\n")
        state["i"] = state["written"].pop()
        show()
    elif k == "q":
        root.destroy()


canvas.bind("<Button-1>", click)
root.bind("<Key>", key)
show()
root.mainloop()
