# The camera: Intel RealSense D455

```python
f = hw.rgbd()  # the newest frame; same at your desk (SimHardware) and in the slot
f["color"]  # H x W x 3 uint8, RGB
f["depth"]  # H x W uint16; metres = depth * f["depth_scale"]; 0 = no reading
f["intrinsics"]  # colour camera: fx, fy, cx, cy, width, height, model, distortion
f["joints"], f["tcp_posture"], f["flange_posture"]  # the robot at this frame
f["camera_mount"]  # "wrist" | "static"
f["extrinsics"]  # 4x4 hand-eye result (None = not calibrated)
```

**Capture at rest.** With a wrist camera, take a frame only after a move has `arrived`. A frame
taken while the arm moves does not match the posture it comes with.

## Depth is aligned to colour

The D455 has two cameras, a stereo depth pair and an RGB sensor, a few cm apart. Depth is
reprojected into the colour camera, so:

- `depth[v, u]` belongs to colour pixel `(u, v)`. A box or mask found in the colour image can be
  looked up in the depth image directly.
- Back-project with the **colour** intrinsics.
- `0` means **no reading**: shadows next to objects, image borders, shiny or black surfaces, and
  anything closer than about **0.4–0.6 m** (the D455's minimum range). Never treat it as 0 m;
  use the median of the valid pixels in a region.

## From a pixel to the robot base frame

```python
from team_solution import geometry as g

z = g.depth_at(f["depth"], f["depth_scale"], u, v)  # median of valid px, or None
p_cam = g.backproject(u, v, z, f["intrinsics"])  # m, camera frame: x right, y down, z fwd
p_base = g.camera_to_base(p_cam, f)  # m, robot base frame
```

`camera_to_base` uses the hand-eye result that comes with the frame:

- wrist camera: `T_base_cam = T_base_flange(flange_posture) @ extrinsics`
- static camera: `T_base_cam = extrinsics`

It raises `ValueError` while the camera is not calibrated (`extrinsics` is `None`). To check the
server's result or calibrate it ourselves, see [calibration.md](calibration.md).

From a base-frame point to a motion, e.g. 10 cm above the point with the current tool
orientation:

```python
target = hw.tcp_posture()
target[:3] = [p_base[0], p_base[1], p_base[2] + 0.10]
hw.move_posture(target)  # then approach with relative_posture(..., "tool") + linear=True
```

## Recording in your slot, working at your desk

Perception is easiest to develop at your desk, on real images from the cell:

1. In your slot, move to your viewing points and press *Save frame* in the GUI (several
   positions, lightings, object states). Each press saves `<time>_color.png`,
   `<time>_depth.png` (16-bit) and `<time>_meta.json` (intrinsics, depth scale, robot posture,
   hand-eye result).
2. At the end of the slot you get them, with `points.yaml`, as a zip. Unzip it into `data/`.
3. At your desk: `make sim SIM_ARGS="--points data/points.yaml --replay data/recordings"`. Each
   `hw.rgbd()` returns the next recorded frame, with the robot posture **recorded with it**, so
   `camera_to_base` gives the same positions as in the slot.

Without `--replay`, `SimHardware` returns a synthetic frame: a grey box 0.65 m away on a table at
0.8 m, enough to test that your pipeline runs.

For your own tests, load a recording directly:

```python
from team_solution.sim_hw import SimHardware

frames = SimHardware(replay="data/recordings")
f = frames.rgbd()  # first frame; call again for the next
```
