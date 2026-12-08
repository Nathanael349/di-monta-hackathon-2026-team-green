# Camera calibration (hand-eye)

`camera_to_base` turns a point the camera sees into a robot target. For that it needs to know
where the camera sits: on a wrist camera that's `T_flange_cam`, the camera pose in the flange
frame. That's the **hand-eye** result, sent as `frame["extrinsics"]`.

- The organisers may already provide it. If `hw.rgbd()["extrinsics"]` is not `None`, our run
  **checks** it (`vs the server's extrinsics: … mm`).
- If it's `None`, or the check shows more than a few mm, use **our** result
  (`data/hand_eye.json`).
- The **intrinsics** (focal length, distortion) are the D455's factory calibration, sent with
  every frame. They're good; we don't recalibrate them.

## What you need

| | |
|---|---|
| **Printed ChArUco board** | `make calib-board` writes `data/calib/board.png`: 7 × 5 squares of 35 mm (245 × 175 mm), fits A4. Print at **100 % / "actual size"**, never "fit to page", on a laser printer, on **matte** paper (glossy paper reflects the lights). |
| **Rigid, flat backing** | Glue or tape the print flat onto something that doesn't bend: foam board, acrylic, aluminium plate or thick cardboard. No bubbles, no waves. A bent board gives a wrong result. |
| **Calliper or steel ruler** | After printing, measure one square and one marker (black square), e.g. over 5 squares and divide by 5. Printers scale by 1–2 %, and the error goes straight into every position. |
| **Tape or clamps** | The board must **not move** during the run. Fix it on the table where the object will be. |
| **The cell** | Robot powered on, camera working, a teammate at the pendant with a hand on the e-stop. |
| **About 15 min of the slot** | 5 min setup, ~3 min of robot motion, a few minutes to check. |

Good light, no direct glare on the board. The whole board must be inside the image in every view.

## Workflow

### At your desk, before the slot

```bash
make install                 # adds opencv-python-headless
make calib-sim               # rehearse: SimHardware + a virtual board, ends in "GOOD"
make calib-board             # data/calib/board.png → print, mount, measure
```

Note the measured sizes and pass them **every time**:

```bash
export CALIB_ARGS="--square 0.0351 --marker 0.0262"   # your measurements, in metres
```

A different board (e.g. A3): `CALIB_ARGS="--cols 9 --rows 6 --square 0.040 --marker 0.030"`,
then `make calib-board` again.

### In the slot

1. Tape the board flat, roughly where the object will be. For `make calib` (robot moves), the
   **TCP must stay inside the server's workspace box** (z ≥ 0.05 m above the robot base,
   `hw.info()["limits"]["workspace"]`). If the table is lower than that, put the board on a
   stable box so the TCP stays above about 0.10 m. `make calib` checks this first and moves
   nothing if the start pose is outside. With `make calib-manual` you move the robot with the
   pendant, so the box doesn't apply.
2. With the pendant or GUI, move the arm so the camera looks down at the board from **0.4–0.7 m**,
   with the board **centred** and fully in view (check the GUI's camera image). The D455 sees
   nothing closer than ~0.4 m.
3. Run it:
   ```bash
   make calib
   ```
   The robot moves in straight lines at 3 cm/s through 16 views. Each view tilts the camera ±20°
   about a point on the board, turns it about the view axis, or shifts it. Before each move it
   prints what it will do, and after each one it prints what it saw. At the end the robot goes
   back to the start pose, and the result is solved and saved to `data/hand_eye.json`. Every
   frame is kept in `data/calib/<time>/`.
   - A view the server refuses (workspace, joint limit) is skipped. 12+ good views are enough.
   - If the board leaves the image in some views: `CALIB_ARGS="… --angle 15"`.
   - If you'd rather move the robot yourself: `make calib-manual`. Move (with large, varied
     tilts), stop, Enter. Repeat ~15 times, then `q`.
4. Read the result:
   ```text
   board pose spread over all views: 0.9 mm, 0.34 deg   ← want ≤ 3 mm, ≤ 0.5°
   vs the server's extrinsics: 2.1 mm, 0.20 deg         ← if the server has one
   GOOD
   ```
   Views clearly worse than the rest (blur, captured while still moving, glare) are left out
   and listed (`frame 07 left out: …`), at most 30 % of them. RMS is the typical error; spread
   is the worst view.
   **Spread** is where the board ends up in the robot base frame, computed separately from each
   view. The board didn't move, so a good calibration puts it in the same place every time.
5. **Check physically** (recommended): detect a board corner, compute its base-frame position
   with `camera_to_base`, move the TCP 5 cm above it at low speed, and look at it. Within a few
   mm means you're done.
6. Commit `data/hand_eye.json` (it's small and is allowed by `.gitignore`). Frames in
   `data/calib/` stay local.

### NOT GOOD?

| What you see | Usual cause |
|---|---|
| large spread (mm and deg) | the board moved or bent, or views too similar: larger `--angle` / more manual tilts |
| `depth and board pose differ by … mm` | measured sizes wrong (`--square`/`--marker`), or glare on the board. Only checked from 0.5 m: the D455 has no reliable depth closer |
| `START pose is outside the server's workspace` | the board is too low for automatic mode: raise it on a box, or use `make calib-manual` |
| `board NOT found` | the board is partly outside the image, too far, or in glare |
| large difference to the server, small spread | one of the two is wrong: do the physical check (step 5) |

Solve again from saved frames, e.g. after fixing the measured sizes, without the robot:

```bash
make calib-solve RUN=data/calib/20261208_103347
```

`solve` also reads frames saved with the GUI's *Save frame*, so manual captures from an earlier
slot work too.

## Use the result

```python
from team_solution import calibration as cal
from team_solution import geometry as g

f = cal.use_hand_eye(hw.rgbd(), "data/hand_eye.json")  # extrinsics := ours
p_base = g.camera_to_base(p_cam, f)
```

Recalibrate if the camera mount is touched, loosened or replaced. A wrist camera that has
shifted by 1° puts targets ~1 cm off at 0.6 m.

## Static camera

If `camera_mount` is `"static"`, the camera doesn't move with the arm. Fix the board **on the
gripper or flange** instead of on the table, and use `make calib-manual`, moving the board through
the camera's view with varied tilts. The result is `T_base_cam`.
