# data/

Files from the cell, for working at your desk. **Only this file and your saved points
(`points*.json`) are committed**, nothing else (size). Share large files via the drive the organisers name.

After each slot you get a zip (`make slot-end` on the hardware PC). Unzip it here:

```text
data/
├── points_<date>_<time>.json   your points: GUI, *Save points (JSON)*. Commit this file
├── hand_eye.json         our camera calibration (make calib). Commit this file
├── calib/                calibration frames and board.png (not committed)
├── points.yaml           the same points, from the zip (not committed)
└── recordings/           frames saved with the GUI's *Save frame*
    ├── <time>_color.png  RGB
    ├── <time>_depth.png  16-bit; metres = value × depth_scale; 0 = no reading
    └── <time>_meta.json  intrinsics, depth_scale, robot posture, camera mount, hand-eye result
```

Then run your task on them, with no robot:

```bash
make sim SIM_ARGS="--points data/points.yaml --replay data/recordings"
```

`--points` also takes the `.json` file.

Keep the recordings of several slots side by side (`data/slot2_recordings/`, …) and pass
the folder you want. Model weights also go here.
