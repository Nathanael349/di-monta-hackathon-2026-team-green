"""
MoveItPlanner: the door task's free moves (home, to the knob, to the door's edge, home again)
planned by MoveIt (move_group, OMPL) around the cell. The contact moves stay the door task's
checked waypoints.

MoveIt's collision scene is the cell from ``team_solution.scene`` (``door_cell.json``): the
cabinet where it was found (``place``), its door at the angle of each plan, the table, the
floor, and the tool (ECBPi, cup, D455) attached to ``tool0``. Objects are given in the URDF's
``base`` frame, which is the controller's Base frame our joints and poses use.

It only plans: the door task runs the trajectory with ``hw.run_trajectory`` through the
hardware server, which checks it (speed, workspace, start) before anything moves.
"""

from __future__ import annotations

import threading

import numpy as np
from geometry_msgs.msg import Point, Pose
from moveit_msgs.msg import (
    AttachedCollisionObject,
    CollisionObject,
    Constraints,
    JointConstraint,
    MotionPlanRequest,
    MoveItErrorCodes,
    PlanningScene,
    PlanningSceneWorld,
    RobotState,
)
from moveit_msgs.srv import ApplyPlanningScene, GetMotionPlan
from sensor_msgs.msg import JointState
from shape_msgs.msg import Mesh, MeshTriangle, SolidPrimitive

from team_solution.door import CELL_FILE, DoorError
from team_solution.joint_trajectory import JOINT_NAMES, held_end, reorder, to_hw_trajectory
from team_solution.scene import Box, CellScene, Cylinder, padded

GROUP = "ur_manipulator"
FRAME = "base"  # URDF: the controller's Base frame
TOOL_LINK = "tool0"
TOUCH = ["tool0", "flange", "wrist_3_link"]  # the tool sits on these
MAX_SPEED = 1.0  # rad/s: joint_limits.yaml, the server's cap
GOAL_TOL = 1e-3  # rad
RETRIES = 3
# m: the tool's shapes grown by this. MoveIt pads the arm's links (joint_limits.yaml) but not
# objects attached to it: with the cup 1 cm off the door it called the state valid
TOOL_PAD = 0.025
# m: the hardware server refuses a TCP above 1.6 m (its workspace): a ceiling just under it. MoveIt
# took the knob task's way home over the top, to 1.601 m, and the server refused it
CEILING = 1.58


def quaternion(rot) -> tuple[float, float, float, float]:
    """(x, y, z, w) of a rotation matrix."""
    m = np.asarray(rot, float)
    w = np.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2
    x = np.copysign(x, m[2, 1] - m[1, 2])
    y = np.copysign(y, m[0, 2] - m[2, 0])
    z = np.copysign(z, m[1, 0] - m[0, 1])
    return float(x), float(y), float(z), float(w)


def pose(pos, rot=None) -> Pose:
    p = Pose()
    p.position.x, p.position.y, p.position.z = (float(v) for v in pos)
    q = quaternion(np.eye(3) if rot is None else rot)
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = q
    return p


def collision_object(name: str, shape, frame: str = FRAME) -> CollisionObject:
    """A ``team_solution.scene`` shape as a MoveIt collision object (added, or replaced)."""
    obj = CollisionObject(id=name, operation=CollisionObject.ADD)
    obj.header.frame_id = frame
    obj.pose = pose([0, 0, 0])
    if isinstance(shape, Box):
        obj.primitives = [
            SolidPrimitive(type=SolidPrimitive.BOX, dimensions=list(map(float, shape.size)))
        ]
        obj.primitive_poses = [pose(shape.pos, shape.rot)]
    elif isinstance(shape, Cylinder):
        dims = [float(shape.length), float(shape.radius)]  # CYLINDER_HEIGHT, CYLINDER_RADIUS
        obj.primitives = [SolidPrimitive(type=SolidPrimitive.CYLINDER, dimensions=dims)]
        obj.primitive_poses = [pose(shape.pos, shape.rot)]
    else:  # Mesh
        mesh = Mesh()
        mesh.vertices = [Point(x=float(a), y=float(b), z=float(c)) for a, b, c in shape.vertices]
        mesh.triangles = [MeshTriangle(vertex_indices=[int(i) for i in f]) for f in shape.faces]
        obj.meshes = [mesh]
        obj.mesh_poses = [pose([0, 0, 0])]
    return obj


def trajectory(names, points) -> tuple[list[float], list[list[float]]]:
    """MoveIt's ``JointTrajectory`` points as ``(times, positions)`` for ``hw.run_trajectory``."""
    positions = reorder(list(names), [list(p.positions) for p in points])
    times = [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in points]
    return held_end(*to_hw_trajectory(times, positions))


class PlanError(DoorError):
    """MoveIt can't plan it: the door task stops, as for any ``DoorError``."""


class MoveItPlanner:
    """``team_solution.door.Planner`` with MoveIt. ``node``: an rclpy node being spun."""

    def __init__(self, node, cell_file=CELL_FILE, planning_time: float = 5.0,
                 attempts: int = 10, timeout: float = 30.0, scene: CellScene | None = None,
                 tool: dict | None = None, extras=None) -> None:  # fmt: skip
        """``scene``: the cell (default: ``cell_file``'s); ``tool``: the shapes on tool0 (default:
        the scene's, the ECBPi); ``extras(cell, cabinet, door_deg)``: more objects that move with
        the door, ``{name: shape}`` (the knob task's lock)."""
        self.node, self.timeout = node, timeout
        self.planning_time, self.attempts = planning_time, attempts
        self.scene = scene or CellScene.load(cell_file)
        self.tool = tool if tool is not None else self.scene.tool
        self.extras = extras or (lambda cell, cabinet, deg: {})
        self.plan_srv = node.create_client(GetMotionPlan, "plan_kinematic_path")
        self.scene_srv = node.create_client(ApplyPlanningScene, "apply_planning_scene")
        self.cell, self.cabinet, self.door_deg = None, None, None

    # ------------------------------------------------------------- services

    def _call(self, client, request):
        if not client.wait_for_service(timeout_sec=self.timeout):
            raise PlanError(f"no {client.srv_name}: is move_group running (make ros-mujoco)?")
        done = threading.Event()
        future = client.call_async(request)
        future.add_done_callback(lambda _: done.set())
        if not done.wait(self.timeout):
            raise PlanError(f"{client.srv_name}: no answer in {self.timeout:g} s")
        return future.result()

    def _apply(self, scene: PlanningScene) -> None:
        if not self._call(self.scene_srv, ApplyPlanningScene.Request(scene=scene)).success:
            raise PlanError("move_group refused the planning scene")

    # ------------------------------------------------------------- the scene

    def place(self, cell, cabinet) -> None:
        """The whole scene: the cabinet moved by ``cabinet`` (None: the CAD's), the door shut,
        the table, the floor, and the tool on ``tool0``."""
        self.cell, self.cabinet = cell, cabinet
        world = {**self.scene.world(cell, cabinet, 0.0), **self.extras(cell, cabinet, 0.0),
                 "ceiling": Box(np.array([4.0, 4.0, 0.02]), np.array([0, 0, CEILING + 0.01]),
                                np.eye(3))}  # fmt: skip
        tool = []
        for name, shape in self.tool.items():
            att = AttachedCollisionObject(link_name=TOOL_LINK, touch_links=TOUCH)
            att.object = collision_object(name, padded(shape, TOOL_PAD), TOOL_LINK)
            tool.append(att)
        scene = PlanningScene(is_diff=True)
        scene.world = PlanningSceneWorld(
            collision_objects=[collision_object(k, v) for k, v in world.items()]
        )
        scene.robot_state = RobotState(is_diff=True, attached_collision_objects=tool)
        self._apply(scene)
        self.door_deg = 0.0
        self.node.get_logger().info(f"planning scene: {', '.join(world)}, tool on {TOOL_LINK}")

    def _door(self, deg: float) -> None:
        if self.door_deg is not None and abs(deg - self.door_deg) < 0.5:
            return
        door = {
            "door": self.scene.world(self.cell, self.cabinet, deg)["door"],
            **self.extras(self.cell, self.cabinet, deg),
        }
        scene = PlanningScene(is_diff=True)
        scene.world = PlanningSceneWorld(
            collision_objects=[collision_object(k, v) for k, v in door.items()]
        )
        self._apply(scene)
        self.door_deg = deg

    # ------------------------------------------------------------- planning

    def request(self, start, goal, speed: float) -> MotionPlanRequest:
        req = MotionPlanRequest(group_name=GROUP, pipeline_id="ompl")
        req.num_planning_attempts = self.attempts
        req.allowed_planning_time = self.planning_time
        scale = float(np.clip(speed / MAX_SPEED, 0.01, 1.0))
        req.max_velocity_scaling_factor = req.max_acceleration_scaling_factor = scale
        req.start_state = RobotState(is_diff=True)
        req.start_state.joint_state = JointState(name=JOINT_NAMES, position=list(map(float, start)))
        req.goal_constraints = [
            Constraints(joint_constraints=[
                JointConstraint(joint_name=n, position=float(q), tolerance_above=GOAL_TOL,
                                tolerance_below=GOAL_TOL, weight=1.0)
                for n, q in zip(JOINT_NAMES, goal, strict=True)
            ])
        ]  # fmt: skip
        return req

    def plan(self, start, goal, door_deg: float, speed: float):
        if self.cell is None:
            raise PlanError("place() the cabinet first")
        self._door(door_deg)
        # OMPL is random: a path it found can fail MoveIt's own check after smoothing
        # (ValidateSolution); a new try usually doesn't
        for _ in range(RETRIES):
            req = GetMotionPlan.Request(motion_plan_request=self.request(start, goal, speed))
            res = self._call(self.plan_srv, req).motion_plan_response
            if res.error_code.val == MoveItErrorCodes.SUCCESS:
                break
            self.node.get_logger().warn(f"no valid path (MoveIt error {res.error_code.val}): again")
        else:
            raise PlanError(f"MoveIt found no valid path in {RETRIES} tries "
                            f"(error {res.error_code.val})")  # fmt: skip
        jt = res.trajectory.joint_trajectory
        times, positions = trajectory(jt.joint_names, jt.points)
        if np.abs(np.subtract(positions[-1], goal)).max() > 10 * GOAL_TOL:
            raise PlanError("MoveIt's path doesn't end at the goal")
        return times, positions
