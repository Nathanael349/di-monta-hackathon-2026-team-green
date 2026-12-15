# The cell in MuJoCo

A MuJoCo world of our cell that answers like the **hardware server**. Your code, `make run` and
MoveIt drive it unchanged, at your desk, with no robot. Desk only.

| In the world | Source |
|---|---|
| UR20 | Universal Robots' CAD from ROS's `ur_description`: the textured visual meshes, and the collision meshes for contacts (kinematics match `geometry.fk` to 0.00 mm) |
| table, machine and door (hinge on the left seen from the robot, handle on the right) | the organisers' CAD in `models/`, placed as in `di.monta_Master_Assembly.stl`; contacts use each part's convex hull |
| robot base in the middle of the table's long side, 12.5 cm from the machine-side edge | photo (the robot isn't in the assembly); door mass is a guess |
| Schmalz **ECBPi 12 24V-DC M12-8** on the flange: Ø 76 × 88.6 mm, 775 g, plus a suction cup | [datasheet](https://www.schmalz.com/en/10.03.01.00314); adapter plate and cup are guesses |
| Intel RealSense **D455** on the wrist, placed by our hand-eye calibration, with the colour stream's intrinsics (1280 × 720, fx 647.2, fy 646.3, cx 643.7, cy 369.5) | calibration of 8.12.; `data/hand_eye.json` replaces it if present |

All values, with their sources, are at the top of `mujoco_cell/world.py`. Change what you
measure there. World frame = the controller's Base frame, so poses match `hw.tcp_posture()`.

## Run it

Once:

```bash
make install-sim     # MuJoCo in the venv
make mujoco-model    # the UR20 for MuJoCo (uses the ROS Docker image)
```

Then:

```bash
make mujoco                          # terminal 1: the window + a server on http://localhost:8081
make ros-mujoco                      # terminal 2: RViz + MoveIt, Execute moves the MuJoCo arm
make run URL=http://localhost:8081   # or your task, as on the robot
```

`MUJOCO_ARGS="--door 90"` starts with the door open. `make mujoco-headless` runs without a window.

## The door

The door hangs on its back edge at the cabinet's front frame, as in the CAD, and is latched. The
knob on its lock side turns about its stem: pushing its **top back** towards the cabinet, along
the door's side, by 15° releases the latch, and the latch's spring pushes the door ajar (about
10°, where the hinge friction stops it). Once opened and shut again, it latches. With the vacuum on (`hw.gripper("close")`),
the cup grips the door when it comes within 1 cm of it; `"open"` lets go.
`state()["door"]` gives the simulated truth: `deg`, `knob_deg`, `locked`, `gripped`.

The task that opens it is `team_solution/door.py`, a client of the hardware server like
`make run`. It moves with the server's calls only (`move_joints`, `move_path`, `gripper`,
`state`):

```bash
make mujoco-door                          # one window: the cell + the task, over HTTP
make mujoco-door MUJOCO_ARGS="--latch-deg 90"   # the door latches at 90° (or press Enter)
make mujoco-door MUJOCO_ARGS="--cabinet 0.05 -0.05 -3 2 -4"   # moved, turned, leaning
make mujoco                               # or as on the hardware PC: terminal 1, the cell
make door URL=http://localhost:8081       # terminal 2, the task
make door-plan                            # how close each stage comes to the cell and itself
```

Where things are comes from `team_solution/door_cell.json`, the CAD's poses in the robot's base
frame (`make door-cell` measures them; a test fails when the file and the model disagree). In
the simulation that is all: no camera. How far the door popped is the simulation's truth.

1. **Push the knob.** The cup meets the front edge of the knob's upper half, turned 50° away
   from the door and pitched 15° down, and pushes 7 mm back: the knob turns about 22° (it
   releases at 15°, stops at 30°). The ECBPi is 76 mm across and the knob sticks out 25 mm, so
   the turn keeps its body 1.8 cm off the door's edge. Then it backs off clear of the edge,
   which comes forward as the door pops (about 8.5°).
2. **Grip the door's free edge and swing it open in one go.** The cup comes in on a diagonal
   (out of the edge and in front of the door) onto the edge, 24 cm below the knob, its axis
   level, and the arm swings it along the arc about the hinge, a waypoint per 2°, asking
   `latched` every 4°, until it latches or reaches 100°. Then it lets go, leaves on the same
   diagonal and up, folds in and goes home.

Why the edge: holding the front, no arm configuration follows the door to 100° (past about 85°
the front faces away from the robot and the forearm, reaching round the door, hits it), and
the wrist's D455 hits the forearm from about 50°. The edge turns towards the robot as the door
opens. It is also forgiving: the edge is 11 cm deep and 1° moves it 1 cm across, so the cup
lands on it even if the door isn't where the task thinks. In the cell, with the door popped
9.4° and the task assuming anything from 3° to 15°, it gripped and opened the door; the door
ended about as far off 100° as the guess was off. The catch: the cup pulls the door sideways
to its axis, so the vacuum holds it by friction, not straight on.

**The plan is checked.** `plan_push` and `plan_open` return the stages (waypoints, the
door's angle at each, whether the cup may touch; and the way off the door from every angle the
swing can stop at); `open_door` runs them and
`mujoco_cell/door_plan.py` checks the same ones. It follows every stage as the server moves it
(joint interpolation, a check every 0.05 rad) and measures the distance from every part of the
arm, the ECBPi, the cup and the D455 to the door, knob, cabinet, table and floor, and between
arm links that aren't neighbours. Only the cup may touch the knob or the door, and only where
the stage says so. With the door popping 3-14° and latching at 90° or 100°:

| stage | to the cell | to itself |
|---|---|---|
| to the knob | 9.0 cm | 4.2 cm |
| push the knob, back off | 1.8 cm (ECBPi - door's edge) | 4.2 cm |
| to the door's edge | 10.4 cm | 4.2 cm |
| onto the edge, swing, off | 2.5 cm (ECBPi - door) | 4.2 cm |
| fold in, home | 7.4 cm | 4.2 cm |

A test keeps every stage 1.5 cm clear. The shapes are the parts' convex hulls, a little bigger
than the parts. `python -m mujoco_cell.door_plan --search` reruns the search that chose the grip
(edge heights, the cup's roll about its axis, arm configurations, each followed through the
whole swing).

**A cabinet away from the CAD.** On the robot, `--perceive` finds the cabinet by ICP; it
won't stand exactly where the CAD has it. The plan is then solved again, each waypoint pinned
to its twin in the checked plan: the cabinet is moved from the CAD's pose to the found one in 8
steps, each waypoint solved from where it was the step before, so the arm keeps the same shape
(elbow side, wrist) and only moves a little. A waypoint that would flip the elbow or move a
joint more than 90° stops the task. `make door-plan DOOR_PLAN_ARGS=--range` checks that over
every combination of the cabinet moved ±5 cm in x and y, turned ±3°, leaning ±4° away from
the robot and ±4° sideways, with the door popping 3° and 14° (486 plans, about 5 minutes on 16
cores). Every plan keeps 1.7 cm from the cell and 4.2 cm from itself; 27 can't be planned
because the arm can't reach that far: all but one with the door popping only 3°, and all leaning
away or 5 cm further (the knob and a nearly shut door's edge are at the UR20's full stretch).
Those stop before the arm moves. `CHECKED` in `team_solution/door.py` is that range; a cabinet
found outside it stops the task after homing, before any other motion. The door's opening is
also solved before the knob is pushed, so it won't unlatch a door it can't open (at the usual
10°; a 3° pop at a far cabinet is only found out after the push). See it in the simulation:
`make mujoco-door MUJOCO_ARGS="--cabinet DX DY YAW LEAN_AWAY LEAN_X"` (the task is told where
the cabinet is, as `--perceive` would find it), and its clearance with
`python -m mujoco_cell.door_plan --cabinet ...`.

Two things in the plan are there for the wrist's singularity (joint 5 at 0: the cup's axis
level and square to the arm's plane, where joints 4 and 6 turn freely). The swing passes through
it about 48° in; with the cup's axis kept level it goes straight through with the wrist still,
while an axis tilted with the cabinet's lean made the wrist turn half over within a few degrees
(the cup left the arc by 36 mm). The knob push sat on it, and a 4° lean spun joints 4 and 6 by
1.9 rad: it is pitched 15° down. If the cell's layout changes, run `--range` again.

`state()["door"]` is the simulation's truth. The task uses it in three places, marked *sim
only*: how far the door popped, whether the cup gripped (the ECBPi's signal isn't read yet), and
`sim_latched`, which stands in for the floor latch's sensor. On the robot the door latches when
you **press Enter** in the terminal; put your sensor's check in its place (`latched(hw)` in
`open_door`).

**With MoveIt.** `make door-moveit` runs the same task with its free moves (home, to the knob,
to the door's edge, home again) planned by MoveIt around the cell instead of the fixed joint
moves; see [ros_docker.md](ros_docker.md#the-door-task-with-moveit).

### Testing the localisation on the robot

`make locate` (`team_solution/locate.py`) tests the camera part alone. Teleop the arm to where
the D455 sees the cabinet's front (0.8-1.5 m away; it reads no depth nearer than 0.4 m), then:

```bash
make locate                                         # look only: no motion
make locate LOCATE_ARGS="--near"                    # + move to 0.5 m off the knob, refit
make locate LOCATE_ARGS="--near --push"             # + push the knob (the door task's plan)
make locate LOCATE_ARGS="--guess 0.2 0 10 --wide"   # the cabinet far from the CAD's pose
make locate LOCATE_ARGS="--record"                  # keep the frames for the desk
python -m team_solution.locate --replay data/locate/<time>/far   # at the desk
```

For each fit it logs where the cabinet is against the CAD (the numbers `CHECKED` limits), the
rms and inlier share, whether the door task would accept it, the knob's position, and which
hand-eye it used: the server's `extrinsics`, else `data/hand_eye.json`, else our slot-8.12.
calibration. It writes `data/locate/<time>/overlay_*.png`: the fitted CAD on the colour image
where the camera sees it, green where the measured depth agrees within 1.5 cm, red where not,
the knob yellow. Mostly green and on the cabinet: camera model, hand-eye and fit agree. Shifted
and red: check the hand-eye first. Every motion asks first and runs at `--scale` 0.1 by
default. The moves to the knob view and, before `--push`, to home are plain joint moves from
where you left the arm, **not collision-checked**: leave it with a free way home and watch.
From home, the push is the door task's checked plan, and it goes back home the way it came.

### Watching it in 3D

`--viz` (`team_solution/viz.py`, with [Rerun](https://rerun.io), as in ctrl_weld) shows a run
live: the arm (from its joints, 10 times a second, with the tool's shapes), the D455 where it
took each look with its colour and depth images, the depth cloud, the cabinet where the CAD has
it (grey) and where the fit put it (green, door blue, knob yellow), each stage's cup path, the
fit's numbers (rms, inliers, shift from the CAD, overlay agreement) and the log. Install it once
(`make install-viz`: `rerun-sdk` 0.39 or newer, needs internet), then:

```bash
make locate LOCATE_ARGS="--viz web"                  # open the URL it logs
make locate LOCATE_ARGS="--near --push --viz web"
make door DOOR_ARGS="--confirm --scale 0.1 --viz web"
make locate LOCATE_ARGS="--viz save:data/locate.rrd"   # a file: `rerun data/locate.rrd` later
```

`web` serves the viewer from the script itself (9090 for the page, 9876 for the data, or the
next free ports: it logs the URL to open, with the data port in it); it
keeps serving after the run until you press Enter. From a laptop:
`ssh -L 9090:localhost:9090 -L 9876:localhost:9876 <hardware PC>`, then the same URL. Other
modes: `web:<port>`, `spawn` (the native viewer), `connect[:url]` (one already running).
Without rerun, `--viz` logs a warning and the run goes on without the view; it never stops the
robot or changes a motion.

### On the robot

The robot gets the same commands. In your slot, with a hand on the e-stop, raising the speed
only after each step ran as expected:

```bash
make door DOOR_ARGS="--confirm --scale 0.1"     # then 0.5, then without --scale
```

`--confirm` asks before each stage (Enter = go). While the door opens, Enter = latched.

- **Where the cabinet is:** the CAD's poses, unless you correct them. `--perceive` does that with
  the D455 (`team_solution/perceive.py`, `cabinet.py`: the CAD fitted to the depth by ICP, from
  far and then close to the knob) and measures how far the door popped;
  `DOOR_ARGS="--perceive --dry-run --confirm --scale 0.1"` only looks and logs how far the
  cabinet is from the CAD. Without it the door is assumed to pop 10° (`POP_DEG`); in the cell
  the grip coped with the real pop 6° either side of that.
- **The clearance is the CAD's:** 2 cm at the knob is little if the cabinet stands 2 cm off.
- **The gripper:** the cell's server must drive the ECBPi with `gripper("close")` and `"open"`
  (a tool output, type `digital_output`); on the template it is set up for the 2FG7. That
  configuration is the organisers' to change.

In RViz: drag the goal, then **Plan** and **Execute** ([ros_docker.md](ros_docker.md)). In the
MuJoCo window: left-drag rotates, right-drag pans, scroll zooms. Double-click the door, then
Ctrl + right-drag to push it.

From Python:

```python
from team_solution.hw_client import HardwareClient

hw = HardwareClient("http://localhost:8081")
hw.move_joints([0.4, -1.4, 1.5, -1.6, -1.57, 0.2], speed=0.3)  # takes its real time
f = hw.rgbd()  # the D455's view: colour + depth (0 outside 0.4-6 m, as on the camera)
hw.gripper("close")  # suction on (tool output 0); "open": off
```

## Opening by the knob with the 2FG7

The cell can also be built with our cabinet's real lock and the OnRobot 2FG7 instead of the
CAD's rocker plate and the ECBPi (`--knob`). Both are modelled on what the real cell showed in
the slot of 10.12. (`data/session_20261210`, from the zip: `SESSION_SUMMARY.md`,
`KNOB_GRASP.md`). There, the arm gripped the knob, unlocked it and opened the door to 80.7°.

**The lock** is a T-handle where the CAD has its knob: on the door's lock-side edge, 1245 mm up
and 37.5 mm deep, its axis square to the edge. It is black, on a black plate, and has these
parts:
- a **bar**, 22 × 55 × 8 mm, rounded along its long edges, on a stem;
- the axis, through the bar's middle;
- the lock's **silver key cylinder** (14.5 mm) on the bar's face, on the axis. This is the
  "disc" the camera finds.

The lock turns only **clockwise** seen from the robot. Counter-clockwise it is blocked: on the
robot that was a protective stop at once. Clockwise it was open by 9.4°, where it went stiff
(its end stop, 123 N). In the sim:
- it unlocks at 8°;
- its end stop is at 10°;
- counter-clockwise it stops at 0.5°.

**The 2FG7** has these real numbers in the sim:
- Fingertips **160 mm** from the flange (its label: 16 + 99 + 45 mm).
- Fingers mounted inwards. The server's range is still set for outwards, so it reports the
  real gap **+ 33.9 mm** (33.9 with the fingers touching, 71 open: a 37 mm gap). The sim
  reports the same, and the task allows for it.
- The pads hold by friction along them: 2 × µ × the grip force, with µ = 1 (a guess). Pulled
  harder along the fingers, the knob slips out: `grip_detected` goes False and the reading
  drops, as on the robot, where 40 N slipped from 70°.

The 2FG7's numbers and the knob's sizes are in `team_solution/knob.yaml`, read by both the task
and the cell: put measured values there. **The camera** is the hand-eye of 10.12. (0.79 px rms),
in the sim and as the task's fallback (`cabinet.CALIBRATED_T_FLANGE_CAM`). The one of 8.12. was
7.8° off. `hw.state()` gives `tcp_force` (N, base frame), as the robot does: the force from the
held knob and the tool's contacts.

`team_solution/knob.py` opens the door by it, following "Plane-Constrained Monocular Grasping of
a T-Handle Cabinet Lock":

1. **Far look, 45 cm:** at where the CAD has the knob, slanted 30° towards the robot. Square to
   the edge is out of the UR20's reach. OpenCV finds the disc: `HoughCircles` gives candidates,
   and `fitEllipse` on its outline gives a sub-pixel centre. The disc's centre is where the
   camera's ray through that pixel meets the edge's plane from the CAD, moved out to the disc's
   face (`disc_height_mm`). The ray uses the intrinsics, the hand-eye, and the flange pose of the
   frame. No depth is used. Checks:
   - the disc's size must fit its distance (±15 %);
   - the view at most 35° off square;
   - the bar within 15° of upright (threshold, `connectedComponents`, `minAreaRect`).

   Without MoveIt, the arm turns joint 4 first, at home: in one joint move the forearm passes
   1.5 cm from wrist 2.
2. **Near look, square, 18 cm:** the camera's axis on the knob's, so the disc is a circle and
   the plane's offset no longer moves it sideways. 22 cm square was out of the robot's reach;
   18 cm is in reach where the cabinet stood on 10.12. Where it is not (the arm at full stretch),
   the near look is slanted 30° as the far one, 30 cm out. The two looks must agree within 1 cm.
3. **Grip, square:** the gripper's axis on the knob's, to `APPROACH` = 2°. Exactly square (0°)
   the door's swing takes joint 5 through 0 and brings the forearm to 1.1 cm of wrist 2 at 80°;
   2° keeps 1.8 cm. It stops 8 cm in front of the knob (free move), then goes straight in along
   the axis. Where that is out of reach (the cabinet where the CAD has it: full stretch), it
   slides onto the bar along its length from 15 cm below, still square.

   **Sideways, the knob is found by touch** (`knob.grasp`). On 10.12. the looks put the knob
   17 mm off sideways, across the bar, where the fingers close. The fingers open as wide as they
   go (37 mm, against the 22 mm bar), so they take the bar up to 7.5 mm off. First they go in
   **open**, slowly (`knob.touch(closed=False)`). If an open finger lands on the bar's front, the
   knob is 7.5–37 mm off. The arm backs out and tries again 15 mm to one side, then the other,
   then 30 mm (along the axis only: sliding up from below, there is no search). When nothing is in the way, the bar is between the fingers. If the knob is more
   than 5 mm nearer than the plane says, the open fingers pass on either side of the bar and
   meet the door's edge (in the sim, 20 mm behind the face). The next try beside it then meets
   the bar's front about 20 mm shallower. So a block more than 10 mm deeper than another one is
   the edge, and that position is centred (`EDGE_DEEPER`). Where the look's position is out of
   reach along the axis, the search starts at the nearest offset that is in reach
   (`knob.in_reach`).

   **The knob's depth is felt, not seen.** The square look can't see how far out the knob is,
   and the D455 has no depth at 18 cm: the depth comes from the plane, so from ICP. 5 mm off and
   the fingers close on nothing. So, once the bar is between the open fingers, the fingers go in
   **closed**, slowly (0.004 rad/s, ~3 mm/s), until the force rises 8 N: they have met the key cylinder's
   face. They back off slowly (0.002 rad/s, one watched motion) and stop once the force is
   under 4 N; that is the face (`knob.touch`, ~0.3 mm late). Then they go out, open, and in to grip at that depth: fast to 5 mm short of
   the face, then slowly, stopping at 12 N. Both stay under the 18 N that slides the knob in
   (below: the stop comes ~0.1 s late; at 0.02 rad/s and 12 N the sim's knob slid 1.6 mm in at
   rate 4 and 3.7 mm, keyed, at rate 8). On 10.12. the first approach found the knob the same
   way (it stopped on 32 N). The open touch comes first because the closed fingers are only
   16 mm wide. More than ~13 mm off, they land on the bar's rounded edge instead of the disc: a
   wrong depth, and in the sim the slanted push turned the knob past its unlock angle. Sliding
   up from below there is no touch: the depth is the plane's.

   The fingers close on the bar's **sides**: `grip_mm()` = (W − D)·cos 2° + D ≈ 22 mm, what the
   robot measured (21.8). The server reads `reading_mm()` ≈ 55.9 mm. **Off-centre** by e, the
   near finger meets the bar first and both stop (they are coupled). The reading is then the
   bar + 2|e|, and the force on the tool points to the bar's side (on 10.12. it was 25 N
   sideways). So when the reading is more than 1.5 mm too wide, the task opens the fingers,
   moves over by half the excess, towards the force (over 10 N; otherwise by the reading
   against the last), and closes again, up to 3 times. The disc's position found by the grip
   sets the knob's axis for the turn; the output's `grip_shift_mm` is how far that was from the
   look. Less than the bar, or nothing (33 mm): the task backs
   out.
4. **Turn** clockwise, one continuous path watched as it goes, at 0.05 rad/s, up to 15°. Held
   square, the end stop shows as torque about the knob's axis, not as force. Only the torque
   about the axis counts: the latch's pop gives ~3.7 N·m across it. And not its level but its
   rise above the **trend** of the turn's first degrees (`EndStop`): a line fitted to the torque
   against the angle from 1° to 4°, while the knob turns freely. Turned about an axis a little
   off the knob's (ICP's yaw 1° off), the torque grows with the angle (the rigid sim: about
   1 N·m per degree, which a fixed limit took for the end stop after 1°); the end stop is where
   it gets stiffer. It stops 1.5 N·m above the line (`TURN_TORQUE`, a guess to check on the
   robot), or on a 50 N force change; before the line is known, on 4.5 N·m (blocked). Then it
   eases off 1.5° so the strain doesn't load the grip. Turned less than 7°: it didn't open, so
   the task stops, still holding.
5. **Pull the door open to 90°,** holding the knob all the way. It goes in 5° chunks (the first
   one 2°):
   - Each chunk is planned from where the arm is. The door's angle comes from the gripper's
     pose, its turn about the hinge since the door was shut.
   - **The hinge is corrected from the force** (`HingeFit`). The arc is planned about the hinge
     from ICP; where that is off by *d*, the gripper leaves the door's arc by about
     *d*·(u(a) − u₀) (u: hinge → knob) and the door pushes the knob back along u. After the
     first 2° the task **measures the door's stiffness** along u (`probe`): it moves the knob
     0.2 mm **out** only (doubling up to 2 mm until the force changes by 8 N), never in. After
     each chunk the radial force change since the door was shut, over that stiffness, is how far
     off the arc the knob was; a least-squares fit of all the chunks so far, held to the ICP
     hinge (σ 10 mm against the force's σ 5 N), moves the hinge for the next chunk. A force stop
     while opening is one more such measurement: it refits and goes on, up to 3 in a row. Over
     3 cm from ICP's hinge, it stops: the cabinet's pose is wrong.
   - **The knob is never pressed into the door.** u is the knob's own axis: pushing the arm
     towards the hinge pushes the knob in. On the robot (11.12.) the knob slid in at ~18 N, and
     pushed in too far the lock is keyed: only a key opens the door. In open3 the radial force
     stayed at 14–19 N from 6° to 21° however far the fit moved the hinge: the knob was sliding,
     the force no longer measured the arc's error, and the fit, reading it as one, ran to 34 mm
     and stopped. Now:
     - every chunk is watched for the radial force pressing the knob in (`Pressing`): over
       `PUSH_STOP` (8 N) in two looks in a row it stops, draws the knob back out along u until
       the arm pulls (`ease_out`), counts that as a measurement and refits;
     - the arc is aimed `PULL` (4 N) outside the fitted door's (`HingeFit.pull`): the knob sits
       on its outer stop, where the force is linear in the arc's error;
     - the touch and the way in push the knob's face with at most 12 N (`TOUCH_FORCE`,
       `GRASP_FORCE`; `KNOB_SLIDE` 18 N).
   - Waypoints every 0.25°, and more where a joint would move over 1° between two. Between two
     waypoints the arm moves joint-linearly, off the door's arc, and pulls on the knob across
     it; finer waypoints keep the force flat. Near 45° the wrist passes its singularity (joint 5
     down to ~1–2.5°, 135 waypoints), as on the robot, and joints 4 and 6 turn half a turn by
     80°.
   - **Every path is one timed motion** (`run_trajectory`, `knob._timing`), not `move_path`.
     Without a blend, `move_path` stops at every waypoint, and the arc has one every 0.25°. The
     path is timed along its length: from rest, up to the speed (the fastest joint at 0.12 rad/s
     in contact, 0.6 free) at 0.5 rad/s², and back to rest. It is sampled every 20 ms and split
     under the server's 60 s. Robot time on the plan's own paths:

     | path | `move_path` (stops at each waypoint) | timed |
     |---|---|---|
     | the door, 0 → 90° (502 waypoints) | 150 s | 51 s |
     | the turn, 15° | 5.7 s | 2.6 s |
     | in to the grip | 4.3 s | 2.5 s |

     **On the robot, `run_trajectory` needs the speed slider at 100 %** (409 otherwise). `--scale`
     slows it through the times, so 0.1 is still 10 %.
   - Each move is watched: it stops on a 70 N force change from its start (changes, not values:
     the robot's estimate drifts ~30 N with `payload_kg` 0), on a safety stop or a failed motion.
     It counts as done only once the server has been seen busy with it, or the arm is at its
     end: the server checks a long path before it starts it (seconds), and until then
     `/api/motion` still holds the last move's "arrived". (Taken for done, the next chunk went
     off from the wrong place: 115 N, the grip lost, in the sim under load. The robot's
     "not_started" for a chunk it had run on 10.12. may be the same race.)
   - After each chunk the grip is checked. If the reading drops 1 mm, the knob is slipping and
     the task squeezes again with 80 N, once. If the grip is lost, the task lets go, backs out
     and stops.

   The force on the knob in the sim (as-found cabinet, the largest per 5° chunk):

   | approach | waypoints (door / joints) | mean | max |
   |---|---|---|---|
   | 10° | 0.5° / 2° | 23 N | 36 N |
   | 2° | 0.5° / 2° | 20 N | 34 N |
   | 10° | 0.25° / 1° | 9 N | 20 N |
   | **2°** | **0.25° / 1°** | **6 N** | **13 N** |
   | 2° | 0.1° / 0.5° | 4 N | 13 N |

   The waypoints matter most; holding square helps too.

   At 90° it lets go, backs 12 cm along the gripper's axis, and goes home.

### When the cabinet isn't quite where ICP says

The cabinet is placed by hand where it stood, and ICP finds it, both with some error. What the
task takes from ICP's pose: the edge's plane (the knob's axis and depth) and the hinge. What it
measures itself: the knob's place in the plane (the camera), its depth (the touch), the door's
stiffness (the probe) and the hinge (the force). `make knob-sweep` checks this in the sim with
no ICP (its error can't be reproduced there): the cabinet where it stood on 10.12., the task
told it off by DX DY (m) and YAW (deg, about the door's foot), with and without the hinge
correction (`--no-adapt` in `knob_demo`). With the open touch and the grip's centring added,
the grid with the correction was run again: the same 13 of 17 open, with the same forces.

| told off (dx mm, dy mm, yaw °) | hinge off | without the correction | with it: opened, force per chunk mean / max | hinge moved |
|---|---|---|---|---|
| 0, 0, 0 | 0 | 90°, 9 / 13 N | 90°, 10 / 22 N | 0.8 mm |
| ±5, 0, 0 | 5 mm | −5: stop at 49°; +5: 90°, 18 / 63 N | 90°, 10 / 15–28 N | 5.0 mm |
| ±10, 0, 0 | 10 mm | stop at 45–48° | 90°, 11 / 20–31 N | 10.0 mm |
| 0, ±5, 0 | 5 mm | 90°, 12–15 / 34 N | 90°, 10 / 21–23 N | 4–6 mm |
| 0, ±10, 0 | 10 mm | stop at 54–55° (118 N) | 90°, 10 / 17–20 N | 9–11 mm |
| 0, 0, ±1 | 5.6 mm | 90°, 15–21 / 50–53 N | 90°, 11–14 / 31–60 N | 5–6 mm |
| −5, +5, −1 | 6.9 mm | stop at 47° | 90°, 11 / 25 N | 6.9 mm |
| +5, +5, +1 | 12.4 mm | stop at 39° (125 N) | 90°, 15 / 70 N | 13.0 mm |
| 0, 0, ±2 | 11.3 mm | the turn stops at 1° | the turn stops at 1° | – |
| ±10, ±10, ±2 | 25 mm | the turn stops at 1° | the turn stops at 1° | – |

Every 1 cm and 1° error opens with the correction; without it, 1 cm doesn't. The depth
(dx, and the yaw at the knob) is the touch's: before it, 5 mm too shallow closed on nothing.
**2° of yaw is the limit:** turning about an axis 2° off the knob's, the torque grows faster
than linearly in the rigid sim and stops the turn at ~1°. How the real knob and pads give
across the axis decides the real limit. The force stays highest in the first chunks, before the
fit has seen enough of the door's arc (60–70 N peaks with 1° of yaw, under the 70 N stop).

**The looks off sideways** (`make knob-sweep KNOB_SWEEP_ARGS="--eye"`): the cabinet told
right, the camera's reported pose off along its x, so the looks put the knob that far off
across the bar. The task has to find it by touch:

| looks off | opened | force per chunk mean / max | moved sideways to grip | read |
|---|---|---|---|---|
| 0 | 90° | 9 / 12 N | 0 | 56.1 mm |
| ±3, ±7 (the open fingers take it) | 90° | 9–10 / 12–19 N | ∓2.9 … ∓7.1 mm, once | 55.9 mm |
| ±12, ±17 (the robot's 17), −22 (a finger on the bar, then beside) | 90° | 9 / 12–15 N | ∓11.9 … +21.9 mm | 55.9 mm |
| +22 | stopped at 36 N sliding up from below | – | – | – |

10 of 11 open to 90°, gripped within 0.1 mm of the knob's middle, with the forces of a run
without error. At +12 and +17 there is no plan for where the look has the knob, so the task
starts 15 mm beside it (`in_reach`). At +22 the look's knob is reachable only by sliding up
from below, and that way in has no sideways search: it stops on the bar at 36 N. With the
cabinet where the CAD has it, that is the only way in, so the knob must be within ±7.5 mm
there.

The sim models the door's give (`DOOR_PLAY_STIFF`, 15 N/mm, a guess: two spring slides under
its hinge). Rigid, as it was, a path 0.1 mm off the door's arc pulled 80 N; the robot went to
80° on a hinge known to ~1 cm. The probe measures the real one; the correction uses that.

The sim's knob slides into the door along its axis (the joint `knob_in`, as on the robot):
it holds up to `KNOB_PUSH` (18 N, real) as a stiff spring (stick-slip in `Latch`: MuJoCo's
`frictionloss` creeps, 8 N pushed it fully in in 2 s), slides past it, stays in when let go,
up to `KNOB_TRAVEL` (6 mm, a guess). Past `KNOB_KEYED` (3 mm, a guess) the lock is keyed: the
shut door stays locked whatever the knob does. `state()["door"]` reports `knob_in_mm`,
`knob_in_most_mm` and `keyed`. `--hinge DX DZ` (the server, `knob_demo`; `knob_sweep --hinge`)
moves the door's hinge off the CAD's with the shut door where it was: the door swings about
a line ICP can't see.

`make knob-sweep KNOB_SWEEP_ARGS="--hinge --adapt on --rate 4"` (the hinge off the CAD's, the
cabinet told right; rate 4: at 8 the stops come twice as late in sim time and the touch slid
the knob in). Pressing: the most radial force pressing the knob in, per chunk; in: how far the
sim's knob went in (mm, most):

| hinge off (mm, towards the knob / out of the front) | opened | chunk force mean / max | hinge moved | pressing | knob in |
|---|---|---|---|---|---|
| 0 / 0 | 90° | 5 / 12 N | 0.9 mm | 0.4 N | 0.21 mm |
| ±15 / 0, 0 / ±15 | 90° | 7–8 / 12–21 N | 14–16 mm | 0–8 N | 0.19–0.24 mm |
| ±15 / ±15 | 90° | 6–11 / 12–36 N | 20–22 mm | 3–9 N | 0.19–0.25 mm |
| 0 / +30 | 90° | 9 / 43 N | 29 mm | 11 N | 0.26 mm |
| +30 / 0 | stopped at 52° | – | over 30 mm (`HINGE_MAX`) | – | 0.22 mm |

The knob is never pushed past its friction (0.2–0.3 mm is the stuck knob's give) and never
keyed. The estimator from before this change, with the same gentle touch, does the same in 9 of
10: the sim's force has no drift and its knob gives 0.36 mm before it slides, so the old fit
converged before it pressed long. At 0 / +30 it peaked at 72 N and pushed the knob 1.2 mm in
(new: 43 N, 0.26 mm). The robot's failure (a force pinned at 18 N while the fit ran away) needs
sustained pressing, which `Pressing` now stops at 8 N.

### The force estimate's drift

The robot's `tcp_force` moves with the arm's pose when nothing touches it (11.12.,
`payload_kg` 0: z −40 N over the swing). `--measure-drift FILE` (`make knob-drift`): after the
door is open and the fingers let go, the arm sweeps the door's arc back to shut and open again
in free air, `DRIFT_BACK` (9 cm, as far out as "in front of the knob": 12 cm has no IK near
shut) along the gripper's axis, a waypoint every 5° (`DRIFT_EVERY`; 0.25° took ~70 s to solve),
still every 10° (`DRIFT_STEP`), and saves the force there. The door stays open, the arc is
outside its swing: 8 cm from the cell at least, the arm 1.8 cm from itself (`knob_plan`'s
check, a test). Watched at 30 N (`DRIFT_LIMIT`). `--drift FILE`: `Drift` takes the estimate's
change since shut out of what the hinge fit and `Pressing` read. In the sim the estimate has no
drift (the table reads 0).

### The knob's detector: the robot's and the sim's

On the robot the key cylinder is found by Rahul's centre detector (`feat/center-detector`'s
ResNet-18 heatmap model, run from its ONNX export by OpenCV: `team_solution/knob_net.py`); the
sim's plain grey disc means nothing to it (peak 0.00), so the sim keeps OpenCV's circle
(`find_disc`). `--detector auto` (the default of `knob` and `knob_workflow`) picks by the server:
the MuJoCo cell reports its door's truth, the robot doesn't.

### The whole workflow from an ArUco marker

`team_solution/knob_workflow.py`. The knob's side face comes from ICP by default: the depth
from **live1, live2, live3** merged (14.12.'s capture poses,
`data/captures/20261214-101113-live`: the camera ~0.9 m off the face; `--icp-poses` to change).
In the sim the cabinet came out within 0.5 mm and the knob within 0.3 mm. With `--aruco` the
face comes from a marker on it, seen from pose3:

1. Home, gripper open, to **pose3** (11.12.'s; `--poses FILE`, `--order pose3 pose2`): the
   marker (`DICT_4X4_50` id 0, 50 mm; `--marker-*`) by OpenCV ArUco and `solvePnP`
   (`IPPE_SQUARE`). The image is undistorted first (the D455's colour stream has
   `inverse_brown_conrady`, OpenCV's model for deprojecting). Not seen: pose2.
2. **Square to the face:** the flange's z into it, the camera on the marker's normal 30 cm out
   (26, 22 if out of reach). With the flange's axis on the marker, the fingers hid it from the
   camera, which sits 7.5 cm beside. Reached as the far look is: home, wrist 4 first. (ICP: on
   the normal through where its fit has the knob.)
3. **Wrist 3 round**, 45° at a time (8 stops at most). At each stop it looks for the marker
   again (square on: the face's normal, made horizontal, from these only) and for the knob
   (`knob.look`, the marker blacked out, within 20 cm of it). Two looks within 1 cm: the knob.
4. The cabinet is **placed** from the face's normal and the knob (`placed`). Wrist 3 back, then
   straight on: `open_by_knob(found=...)` goes from there to in front of the knob (no home, no
   far or near look; `--near-look`: the 18 cm look first), touch, grip, turn, door with the
   hinge fit. The direct move keeps 1.6 cm from the cell (the CAD cabinet, the slide from
   below) and 7.8 cm from the knob (11.12.'s, 10.12.'s cabinet).

Sim (11.12.'s cabinet, the marker 12 cm under the knob, `--aruco [BELOW]`): pose3 sees it 0.85 m
away, 68° off square (normal 2.2° off); the square looks (6°) get it to 0.6–1.2°. The knob is
found within 0.1 mm, and the cabinet's turn within 0.3° (−1.91° for −1.59°). The door then opens
to 90° with the same force as with the true cabinet (largest change 11.6 N against 10.4), in
4.8 min (5.3 with home and the two looks again). Left
tilted (the marker's 0.18°), the hinge leaned, and the held door reached the 70 N stop at 48°:
the normal is now horizontal. The moves keep 1.8 cm from the arm itself (the wrist-4-first
route, as the far look) and 13 cm from the knob during the turn of wrist 3.

```bash
make mujoco-knob-cell MUJOCO_ARGS="--aruco --cabinet 0.0571 0.0336 -1.594"   # terminal 1
make knob-workflow URL=http://localhost:8081 WORKFLOW_ARGS="--aruco"         # terminal 2: + RViz
make knob-workflow URL=http://localhost:8081                  # the default: the face from ICP
python -m team_solution.knob_workflow --url http://localhost:8081 --aruco --find-only  # no RViz
```

The face comes from ICP unless `--aruco` is given, on the robot and in the sim alike.

RViz (`config/workflow.rviz`) shows the run in order:

- **The point cloud** (`/workflow/cloud`, coloured): ICP's frames, plus the last look's within
  1 m of the camera (`LOOK_RANGE`). At a look the face is nearer than the D455's 0.4 m, so it
  has no depth there; what's left was the floor far beyond (in the sim), which looked like a
  scan off the arm. With `--aruco` (no ICP) the cloud is therefore nearly empty. It is meant
  for the robot; the sim's depth is only roughly like the D455's.
- **ICP's fit** (as `make icp-view` shows it for captures): the depth it used (grey), the
  cabinet's CAD where it puts it (pink points), its face and knob (magenta). With `--aruco`: the
  marker and its normal (blue).
- **The rough knob**, before the search (`rough`): a magenta blob where ICP (or the marker) puts
  it, and the search's 20 cm circle.
- **The knob found**: each look's (yellow; the task's own looks green), then the agreed one
  (green, its axis and bar).
- **The planned way**: the hinge where the CAD puts it from the knob (magenta) and the knob's way
  as the door opens (orange). While the door opens, the hinge where the force puts it
  (`hinge_fit`, green, mm from the CAD's) and the knob's way on about it (`plan`, green arc),
  updated each chunk.
- **The motions**: the one running (cyan, the TCP's path) and the earlier ones (grey). With the
  latch, the door's inner face from the latch's marker (blue) and the TCP square to it.

The TCP is a red sphere (`/workflow/tcp`, from the joints at 10 Hz): it runs along the cyan
path. The labels (rough knob, knob, hinge (CAD), hinge (force), the inner face) are on their
own topic, `/workflow/labels`, off in RViz (*Labels*: tick to show); the steps and the log go to
the terminal. `/workflow/camera` has each
look, annotated.

### The latch on the table: the door caught open (sim only)

`make latch-sim` (`mujoco_cell/latch_demo.py`, port 8082) runs the whole workflow in one window:
the knob workflow above, the door pulled past the latch and back onto it, then the door's inner
face from the latch's marker and the TCP square to it (`team_solution/latch_workflow.py`). The
robot's knob workflow is unchanged: `latch_workflow` only passes it `end_deg` 103 and the new
`back_deg`.

The latch is our CAD, `di.monta_01-005` (`models/base_latch/`: the mount plate with the bolt, the
bracket, the block), bolted on the side face of an aluminium profile from the robot's table,
under the door's sweep (the profile is a box: its STL is 9 MB). The bolt and the block point up,
the block's angled face on top, towards the door as it comes:

- the door's lower edge slides over the angled face and pushes the block down into the bracket
  (joint `latch_push`, sprung up, 30 mm at the GUESSed 30 mm overlap);
- past it, the block springs up behind the door; its back (CAD z = 40.8 mm, the plate's side) lies
  on the door's inner face, the magnet (`BaseLatch`, 40 N within 15 mm) pulls the door on;
- the bracket turns on the bolt (`latch_yaw`) to lie flat to the door.

It is placed so that it catches the door at 100° with 11.12.'s cabinet (`BASE_LATCH_CABINET`,
the demo's default); `--cabinet` moves the cabinet, not the latch. Every number of its mounting
and its springs is a GUESS (`world.BASE_LATCH_*`): measure them. `--base-latch` on the server
builds it too; `state()["door"]["base_latch"]` is its truth.

**The latch felt in the force.** While the door opens, `LatchFeel` (`open_by_knob`'s `watch`)
reads every force look. That is the force holding the door back against the knob's way, since
shut, corrected for drift, at the door's angle from the joints. From 80° the door opens 1° a
chunk. When the force stands `FEEL_RISE` (10 N) over its trend (the median of the 8° before) in
two looks in a row, the door is on the latch. When it falls back under half that, the block has
let go and the door is past. The opening ends 1° later, at most at 110°. Without a latch it opens
to 110° and warns. In the cell, the force is ~7 N to 99°, and the block going down at 80–90° adds
only ~2 N. It rises 17–20 N at 100–102°, as the door's lower edge crosses the block's corner, and
falls to 3 N past it: met at 100.0°, let go at 102.6–102.9°, stopped at 104°. `--no-feel` opens
to 103° instead. `--out FILE` saves the result with the force against the angle (`latch_samples`).

On the robot: the force is the UR20's estimate, noisy by about 4 N between looks. Its drift with
the pose is slow, and the 8° trend takes it out. The latch shows at the knob at about 2/3 of what
it takes to push the block down (the latch is 0.4 m from the hinge, the knob 0.6 m). So the
latch's spring must take more than ~15 N to push for `FEEL_RISE` 10 N to see it. Measure it
first, at `--scale 0.1` with `--out`, and set `FEEL_RISE` from the saved curve.

After the open, `latch_workflow`:

1. eases the door back towards 98° holding the knob: the force stops it on the latch (25 N);
2. looks at the latch's marker (`LATCH_ARUCO`: DICT_4X4_50 id 1, 35 mm, on the angled face;
   `docs/latch_aruco_marker.pdf`) from 0.8 m above it. The server keeps the TCP above z = 0.05 m,
   and the latch is 0.45 m under the robot's base, so the marker is only ~28 px across. Its free
   pose was off by up to 12°, so the latch's shape is used: the block stands upright and the face
   leans 60°, which leaves only its turn about the vertical to fit to the corners
   (`upright_marker`, 0.1 px rms). The depth inside the marker corrects its distance (the size
   in the image put it 25 mm short). The door's normal is the horizontal part of the marker's;
   the face is 36 mm behind the marker's centre;
3. brings the TCP square to the face, 10 cm off it, 0.7 m above the marker: home, 30 cm further
   out, then straight in. A joint move there swept the arm through the door and pushed it to
   106°; so did a look turned towards the door.

In the cell (the knob face from `--aruco`): the block pushed down 29.9 mm at 102° (29 N for that
chunk), back stopped at 25 N, the door held at 99.75° with the bracket turned 0.25°; the inner
face 0.26° and 0.3 mm from the truth. 3.5 min at `--rate 3`.

```bash
make latch-sim                                   # the window; the knob's face from ICP
make latch-sim LATCH_ARGS="--aruco"              # ... from the knob's marker
make latch-sim LATCH_ARGS="--headless --rate 3 --aruco"
make latch-sim-rviz                              # the window + RViz (knob_workflow --latch)
make latch-sim-rviz LATCH_SIM_ARGS="--rate 2" LATCH_ARGS="--aruco"
make latch-sim LATCH_ARGS="--no-team-parts"      # without the module etc.
make latch-sim LATCH_ARGS="--arm-tools fork nut_runner"  # the tools on the flange (looks)
make latch-sim LATCH_ARGS="--no-jobs"            # stop square to the door (no nut, no module)
python -m team_solution.latch_workflow --url http://localhost:8082 --latch-only   # steps 2-3
```

### Replaying a recorded run

`python -m mujoco_cell.replay CAPTURE_DIR turn15b open3 open5 --cabinet DX DY YAW [UP]` drives
the sim's arm through the joints the robot reported (`calls.jsonl`'s `state` samples, as timed
trajectories), holding the knob from the first run's first pose, and prints at each
`chunk_done` the radial force the robot read and the one the sim reads (each from its own force
at `open_start`), and how far the sim's knob went in. `--hinge DX DZ` puts the door's hinge off
the CAD's.

The arm shape is the robot's: `GRIP_SEED` and `FAR_SEED` are the joints of the real grip and far
look. From them, the sim's far look comes out within about 1.4° per joint of the robot's.

```bash
make mujoco-knob                                   # one window: the cell + the task
make mujoco-knob MUJOCO_ARGS="--as-found"          # the cabinet where it stood on 10.12.
make mujoco-knob MUJOCO_ARGS="--knob 0.02 -0.015"  # the knob 2 cm to the front, 1.5 cm lower
make knob-plan                                     # how close each move comes to the cell, itself
make knob-sweep                                    # the task told the cabinet a little off (~30 min)
make mujoco-knob MUJOCO_ARGS="--as-found --told 0 0.01 1"  # one such error, watched
make knob-sweep KNOB_SWEEP_ARGS="--eye"            # the looks off sideways, 0 to ±22 mm
make mujoco-knob MUJOCO_ARGS="--as-found --eye -0.017"     # the robot's 17 mm, watched
make mujoco-knob-cell MUJOCO_ARGS="--cabinet 0.0868 0.0083 1.91"  # or: terminal 1, the cell
make ros-mujoco                                    # terminal 2, MoveIt (headless: add rviz:=false)
make knob-moveit URL=http://localhost:8081 KNOB_ARGS="--cabinet 0.0868 0.0083 1.91"  # terminal 3
make knob URL=http://localhost:8080 KNOB_ARGS="--confirm --scale 0.1"   # the robot: YOUR SLOT
```

The ROS image needs OpenCV: run `make ros-setup` once to rebuild it. `make install` adds
`opencv-python-headless` to the venv.

**MoveIt** (`team_green_ros`'s `knob_task`) plans the free moves around the cell: home, both
looks, in front of the knob, and home with the door open. Its scene has these parts:
- the door without the CAD's rocker;
- the lock;
- the 2FG7 and D455 on the flange;
- a ceiling at 1.58 m, under the server's 1.6 m workspace.

The moves in contact (in, the turn, the pull, out) are this task's own lines and arcs.
`make knob-plan` checks them: every move keeps 1.5 cm from the cell and from the arm itself.
While holding the knob, the fingertips keep 1.5 cm off the door's edge, checked at 1 cm.

In the cell, with MoveIt and the as-found cabinet:
- the camera found the knob;
- the gripper read 55.7 mm;
- the knob turned 9.9° to its end stop;
- the door opened to 90.0°.

The force changes per chunk were 4–33 N; the robot logged 11–54 N.

**Seeing the detection in RViz:** `make knob-moveit` (with `make ros-mujoco` running) publishes
what OpenCV found; `plan.rviz` shows it:
- *Knob detection (task looks)*, `/knob/detection`: the frame of each look the task acts on,
  with the disc found (green circle and centre), the bar (green line), the search box round
  where the CAD has the knob (grey box, × at the CAD's position), or why it found nothing (red).
  The grip is planned from the green disc, not from the CAD: with the knob moved
  (`--knob 0.02 -0.015`) the × is 25 mm off and the circle is on the disc.
- *Knob camera (live)*, `/knob/camera`: the same detector on the wrist camera, 2 Hz
  (`KNOB_ARGS="--live-hz 5"`; 0: off). While gripping, the camera is above the knob and sees
  no disc.
- *Knob* markers, `/knob/markers`: the CAD's knob (grey), the looks' disc and bar (green), the
  live one (yellow), in 3D with the robot.

`knob.annotate(frame, cell, guess, look)` draws the same image without ROS.

In the cell, the fingers grip only if the bar is really between them: across the closing
direction within 15°, inside both fingers, and at least 4 mm of each pad on it. Then the knob is
welded to the tool and turns, and the door swings with it. `state()["door"]["held"]` says so.
Otherwise the fingers close on nothing: 33 mm read. Within 1 mm of centre, the reading is the
bar's (the fingers centre it). Off-centre by more than 1 mm, the reading is the bar + twice the
offset, nothing is welded, and `tcp_force` adds the grip's force towards
the bar (`TWOFG_CENTRED`, `squeeze`). `MujocoHardware.eye_error` (4x4, in the camera's frame)
puts an error into the extrinsics the server reports, so the looks see the knob off, as on the
robot (`run_case(eye=...)`, `--eye`). The fingers touch the knob (its bar and key
cylinder): `set_fingers` moves their geoms, so the 2FG7 cell has MuJoCo's mid-phase off (it
culls by each geom's box from the compile, where the fingers are open: closed, they went
through the knob). `tcp_force` is the force on the tool (the weld's had the knob's sign: it
only showed once the probe read the door pulling the wrong way). After each frame the arm keeps its
velocity: it was set to 0, and `tcp_force`, read from that state, showed a held door moving
against a still tool, ~45 N at 3°/s (the weld's damping). With the stops at every waypoint it
hid at 9–13 N; it showed once the door moved continuously.

**The real frames.** `tests/data/knob_real/` has the robot's far and near looks at the knob
(cropped). A test checks that the detector finds the disc there, where it did on the robot.

**Still to measure** (`knob.yaml`):
- the bar's length and thickness (8 mm is derived from the grip reading);
- the disc's height above the edge: the plane's offset, which sets the distance along the ray.

Still open from the slot:
- The vision was 17 mm off sideways (base −y) on the robot even after the depth correction. The
  cause may be the hand-eye or the D455's depth. The grip now finds the knob by touch from up
  to ~30 mm off (rehearsed with `--eye`), but the cause is still worth finding.
- The pads' friction (µ) is a guess.
- The payload is 0 kg on the robot, so its force estimate drifts. Ask the organisers to set it
  to ~1.3 kg.

## What it does and doesn't do

- **Same rules as the server.** It is `SimHardware` inside: joint limits, workspace box, speed
  caps, trajectory start tolerance, `409 busy` during a motion, `stop()`. A plan it refuses would
  be refused on the robot.
- **Motions take their real time** and play in the window. Joint moves and straight-line moves are
  shown as joint interpolation (the end pose is exact).
- **The arm is kinematic.** It goes where it's commanded and pushes the door aside if it hits it.
  Nothing stops it; collisions are yours to avoid, as on the robot.
- **The camera is ideal:** no lens distortion (`intrinsics.model` is `none`), no noise. `extrinsics`
  is the simulated truth, so `geometry.camera_to_base` works directly.
- **Suction grips the door only** (a ball joint at the cup's tip, no force limit): nothing else
  is picked up.
- **Suction always grips** within 1 cm (or pressed up to 2.5 cm in), whatever the seal. The real cup needs a flat, clean
  spot and some time to reach vacuum.
- **The latch and the knob are guesses:** the knob's travel (30°), spring and the 15° that
  release it; the latch's spring (60 N m/rad up to 10°) and the hinge friction (4 N m).
- **No floor latch:** `sim_latched` reads the door's angle. Upright, the hinge's friction holds
  the door where it is let go; with the cabinet leaning away it swings back shut, and it pops
  less (3.5° at a 2° lean).
- Not modelled: cables, other teams' points. The cabinet stands where the CAD has it unless the
  server is started with `--cabinet`.
