# The cell model

One model of the cell, used by two simulators:

- `team_solution/cell_model.py`: the geometry (table, robot, machine, door, module, tool, camera).
  Every number is tagged TAPE (team's tape measure), PHOTO (read from photos), SHEET (datasheet)
  or GUESS.
- `scripts/cell_sim.py`: MuJoCo, the whole job with physics (door, nut, module, fingers, stand).
- `gazebo/`: the same cell in Gazebo with the UR20 under ros2_control, to drive by hand
  (`gazebo/README.md`).

Desk only. **Nothing here has been tried on the machine.**

**Needs, once:** `make docker-build`, `make mujoco-model` (UR20 meshes into `data/ur20_mujoco/`)
and the module scan at `data/docs/model.stl` from the team drive. `data/` is never committed, so
without them the tests that need them are skipped.

## How the door is built

The door hangs on a hinge joint at its hinge edge, on the inner plate, left of the door as seen
from the robot (lock on the right). The cabinet is static, so the door is hinged to the world.
Closed it is shut; open it swings towards the robot. With the cabinet leaning 4 degrees to the lock
side, gravity closes it (about 5 Nm with a 25 kg door). In Gazebo the opening is limited at 105
degrees and a sprung wedge on an arm from the robot table holds it at 90.

## Checked against the tape measures and photos

| | model | measured |
|---|---|---|
| door width, height, bottom above floor | 60.5, 168, 23.5 cm | tape |
| handle | 8 cm long from 97 cm up, on the lock-side face | tape, photos |
| stud and nut | 15.5 cm from the hinge edge, 108 cm up (5 cm above the module's bottom) | tape; photos show the nut at the module's angled lower corner |
| module | 43.7 x 59.5 cm, bottom 103 cm above the door's bottom edge, 3.2 cm from the hinge edge | tape; the open-door photo gives 103 and 3 cm |
| module hole | 12.5 to 31.1 cm above the module's bottom | scan; tape adds up to 12.4 to 31.2 |
| table | 96 x 51 x 68 cm, 116 cm from the machine | tape |
| door open 90 deg, gap to the table | 62 cm | 63 cm, tape |
| hinge side, lock side | hinge left, lock right, seen from the robot | room and open-door photos |

**Module depth.** `cell_model` scales the scan to 6.5 cm deep overall. The 6.5 cm was taped on a
side rim, where the unscaled scan also reads 64 to 66 mm; overall the scan is 8.4 cm deep.
`scripts/module_physics.py` (`SCAN_DEPTH`, `true_depth()`) builds the module at the scanned depth,
and `cell_sim.py`, `carry.py` and `gazebo/` use that.

## What decides results and is not measured

| value | in the model | effect if wrong |
|---|---|---|
| tube centre above the module's bottom | 23.0 cm (photo; the scanned hole centre is 21.8) | 5 mm higher and the module cannot swing free; 10 mm lower leaves 16 mm of lift |
| how the module hangs on its bracket | two round pins in upward notches about 5 mm deep | bracket side seen in photos, module side not |
| door mass, closing force | 25 kg, 10 N at the free edge | catch load, how hard the nut may be pushed |
| arm and gripper give | 8 kN/m | removal results change with it |
| catch spring | 150 N/m | whether the door rides over the wedge |
| camera position and field of view | 78 mm off the tool axis, 58 deg | the hand-eye calibration replaces it |

## Not modelled

- The **lock**: a flush handle that springs out when one end is pressed, stands about 3 cm off the
  lock-side face, and is turned to release the latch. The model has a fixed block there.
- The **stay bars** on top of the door and their end stop (real stop angle not measured).
- The screw thread (the nut is a constraint that is released), cables, and force sensing.

## Results so far (simulation)

| step | MuJoCo (`cell_sim.py`) | Gazebo |
|---|---|---|
| door opened onto the catch | works (handle grip idealised) | works |
| nut off: 4 deg to plumb | works, period 1.2 s | swings about plumb, nothing damps it |
| removal fingers under the module | works | works |
| module taken off by the fingers | **fails**: tips off | **fails**: unhooks, then topples sideways |
| carry to a stand | fails | not tried |
