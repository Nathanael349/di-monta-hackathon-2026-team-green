# Handle and nut centre detector

Finds the **handle's key cylinder** and the **nut** in a colour image, as a coarse locator: it says
where to start the mesh fit, which then does the precise work. Desk only so far, not run on the
robot.

| File | What |
|---|---|
| `predict.py` + `center_detector.pt` | our model (ResNet-18 heatmaps, 2 outputs): handle and nut |
| `yoloe_locate.py` + `yoloe_prompts.pt` | YOLOE, an open-vocabulary detector, prompted with example boxes: handle only |
| `train_center_detector.py` | training, with held-out folds by capture session |
| `label_centers.py`, `check_labels.py` | click labels, draw a sheet to check them |
| `center_annotations.jsonl` | the 86 labels |

```bash
python vision/center_detector/predict.py vision/center_detector/center_detector.pt FRAME_color.png
python vision/center_detector/yoloe_locate.py FRAME_color.png
```

`predict.py` gives the pixel, a confidence (heatmap peak) and, if `*_depth.png` and `*_meta.json`
sit next to the frame, the 3D point in the camera frame and, for wrist frames with hand-eye
`extrinsics` and `flange_posture`, in the robot base frame. Reads D455 and D405 metadata. From
Python: `m = predict.load(model_file)`, then `predict.locate(m, bgr, depth_raw, meta)`.

## How to use the answers

| Part | Act on | Thresholds |
|---|---|---|
| Handle | YOLOE, or our model | YOLOE conf ≥ 0.1, ours ≥ 0.35 |
| Nut | our model only | ≥ 0.2 |

Below the threshold the answer is `not found`: **the arm must not act on it**, take another view.
Our model also answers `not found` where the other part's output is as strong at the same spot,
so the lock is never reported on the nut, nor the nut on the lock (both may be in one view).
YOLOE's nut examples also match the key cylinder and bright metal inside the bottle hole, so it
is not used for the nut. Use the stage too: door closed, look for the handle; door open, the nut.
`predict.locate(..., only="handle_center")` (or `"nut_center"`) does this: the other output is then
ignored, so it can no longer veto the part. Without it, in dim light the nut output can fire on
the lock and hide it.

## How well it works (10 Dec)

Every score is for whole capture sessions the model never saw in training (6 sessions, held out
one at a time). "Wrong" = confident answer more than 50 px from the label.

| | Handle (65 frames) | Nut (19 frames) |
|---|---|---|
| Our model: found within 50 px | 72 %, median 6.8 px | 79 %, median 5.1 px |
| Our model at its threshold | 29 answers, 0 wrong | 7 answers, 0 wrong |
| YOLOE, conf ≥ 0.1, on the 53 D405 handle frames (examples from phone photos) | 36 answers, 0 wrong | not used |
| D455 robot frames without either part (37, never trained on) | highest 0.02 (ours), 0.04 (YOLOE) | highest 0.00 (ours) |

Our model was trained on plain RGB plus 40 D455 robot frames as "nothing here" (sweep 112919,
stop00-19); the false-alarm frames above are the other sweeps and `locate/`. Tried and dropped:
extra low-pass/high-pass input channels (handle 49 % instead of 60 % found without the D455
frames), and averaging YOLOE's front and side examples into one (6 wrong answers).

Each output also stays quiet on the other part: on the nut frames the handle output peaks at
0.32, on the handle frames the nut output at 0.16 (frames it trained on, so the true margin is
probably a little smaller). Before 10 Dec each output was only trained on its own part's images
and fired on both; `tests/test_center_detector.py` now checks this.

## Dim light (11 Dec model)

The lighting in the cell is unknown, so the model was retrained with brightness 0.3-2x, gamma
0.6-1.7 and colour tints (was 0.7-1.3x). Tested on the 29 D405 lock frames of 10 Dec, darkened
or tinted in software (lock found / false nut on it):

| Light | Before | Now |
|---|---|---|
| as recorded | 29 / 0 | 29 / 0 |
| x0.25 | 4 / 9 | 25 / 1 |
| x0.4 | 16 / 4 | 27 / 0 |
| x0.6 | 26 / 2 | 28 / 0 |
| gamma 1.6 | 21 / 0 | 25 / 0 |
| warm, cool | 27 / 1, 27 / 0 | 29 / 0, 29 / 0 |

Real nut frames: the dark close-up session 15/15 found (was 8/15), the other 15/15 (was 14/15).
Held out by session (median, within 10 px): handle day 1 (53) 4.1 px, 83 % (was 6.5 px, 66 %);
nut day 1 (15) 3.0 px, 87 % (was 4.8 px, 80 %); the small sessions about the same. The old
numbers were scored without the sub-pixel peak, so part of the gain is that. The 37 robot D455
frames without either part peak at 0.009 (handle) and 0.006 (nut). The table above (10 Dec) is the old model;
its 50 px and threshold columns were not re-run. Darkened frames are not a dimmed cell: check
on D455 frames with the lights down.

The ring model was retrained the same way and kept as it was: its distance got worse (diameter
error 5.8 % instead of 4.3 %) for no gain in its centre.

## Data and labels

Images are in `data/` (team drive), not in git. Each label line: `image`, `target`, `center`
(pixels), `capture_session`.

| Source | Sessions | Labels |
|---|---|---|
| Phone photos (`data/photos/`) | 3 handle (7 Dec, 8 Dec 14:14, 8 Dec 15:15), 1 nut | 15 handle, 4 nut |
| D405 handheld (`data/vision_metal_v1/captures/`, 9 Dec) | 1 handle, 1 nut | 53 handle + 1 negative, 15 nut |

On a side view the label is the centre of the cylinder's **end face**, not its axis. All labels
were checked at high zoom on 9 Dec; side views had been labelled 2 to 24 px too high (the
highlight on the rim) and were corrected.

## Limits

- **No robot frames of the handle or nut yet.** All examples are phone or handheld D405 frames at
  10 to 50 cm. Next slot: capture both parts from the robot's poses with the mounted camera
  (D455 now, maybe a D405 later) and the robot pose saved, label them and retrain.
- The nut has two sessions and answers on fewer than half the frames at its threshold.
- The thresholds come from these few sessions; check them on robot frames first.
- A detection is a pixel, not a pose: the mesh fit must confirm it.

## Model file and training

`center_detector.pt`: fp16, 23 MB, input plain RGB. Needs `torch` and `torchvision` (and
`ultralytics` for YOLOE; its weights, `yoloe-26l-seg.pt` 79 MB, download on first use), which the
team venv does not have: use a separate venv. Newer models go to the team drive, not into git:
every committed version stays in the history.

```bash
python vision/center_detector/train_center_detector.py   # held-out folds, then the final model
FINAL_ONLY=1 ...                                          # only the final model
```

Defaults are the shipped recipe (`FEATURES=rgb EXTRA=d455 EPOCHS=20`). About 7 min per model on
an RTX 4050 laptop GPU; output in `runs/` (not committed).

## The lock's ring and a live check in the slot

`ring.py` + `ring_model.pt`: from a colour crop around the lock's point, the 14.5 mm key-cylinder
ring as an ellipse. Its size gives the distance with no depth (`fx * 14.5 mm / diameter`), also
closer than the D455's minimum range. Held out (32 D405 frames, one session): centre 2.3 px,
distance about 6 % (90 % within 17 %); about 11 % on harder unseen frames. Use it to confirm the
distance, not to drive into contact.

On the robot's D455 (9 close looks of 11 Dec, run through `aruco_knob.see`): the edge fit takes
over on 8 of 9, the ring's distance is 3 % short of the marker plane (median 0.968, worst 0.959),
and repeat looks from one spot agree within 1-2 mm. A ring retrained with 8 of these frames
gave the same knob points (within 0.7 mm), so it was not swapped in. The 3 pose2 frames where
the detector peaks on the fence (0.39-0.43) are rejected by `see` (seen 73-77 deg off square).

`live_check.py` reports the ring's centre as the lock point (depth and base-frame point taken there):
on the 10 Dec D405 frames the detector's point sits 2-3 px low on front views and on the rim
highlight on side views. The detector only seeds the crop; if the ring lands more than 24 px
away (`ring.REACH`, its training range) the detector's point is kept and `ring_far` is set.
Where the depth has no value at that point (the D455 closer than about 0.5 m), the distance comes
from the ring's size instead and `depth_from` is `ring`. On the D405 frames that distance is 5-15 %
off the depth (short on front views, long on side views): about 2-4 cm at 0.3 m. Not enough to
drive into contact.

```bash
python vision/center_detector/live_check.py -n 5   # on the hardware PC, robot still
```

Prints what was found per frame (pixel, confidence, depth and ring distance, base-frame point) and
saves each frame with an overlay to `live_check/<time>/`. Needs the `vision` extra:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu  # CPU build, ~200 MB
pip install -e ".[vision]"
```
