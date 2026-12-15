"""MoveItPlanner's messages: the cell's shapes, poses and trajectories as MoveIt takes them."""

import numpy as np
from builtin_interfaces.msg import Duration
from moveit_msgs.msg import CollisionObject
from shape_msgs.msg import SolidPrimitive
from team_green_ros.moveit_planner import (
    TOOL_PAD,
    MoveItPlanner,
    collision_object,
    quaternion,
    trajectory,
)
from trajectory_msgs.msg import JointTrajectoryPoint

from team_solution.door import CELL_FILE, HOME, DoorCell
from team_solution.geometry import rotvec_to_matrix
from team_solution.joint_trajectory import JOINT_NAMES
from team_solution.scene import Box, CellScene, Cylinder, padded


def _matrix(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def test_quaternion_is_the_rotation():
    rng = np.random.default_rng(0)
    for _ in range(50):
        r = rotvec_to_matrix(rng.normal(size=3) * 2)
        assert np.allclose(_matrix(*quaternion(r)), r, atol=1e-9)


def test_the_cell_and_the_tool_become_collision_objects():
    scene = CellScene.load(CELL_FILE)
    world = scene.world(DoorCell.load(), None, 30.0)
    door = collision_object("door", world["door"])
    assert door.operation == CollisionObject.ADD and door.header.frame_id == "base"
    assert len(door.meshes[0].triangles) == len(world["door"].faces)
    cup = collision_object("cup", padded(scene.tool["cup"], TOOL_PAD), "tool0")
    prim = cup.primitives[0]
    assert prim.type == SolidPrimitive.CYLINDER
    want = scene.tool["cup"]
    assert np.allclose(prim.dimensions, [want.length + 2 * TOOL_PAD, want.radius + TOOL_PAD])
    assert isinstance(scene.tool["d455"], Box) and isinstance(want, Cylinder)


def test_moveits_trajectory_becomes_the_servers():
    names = JOINT_NAMES[::-1]  # MoveIt may order the joints otherwise
    pts = []
    for i, t in enumerate((0.0, 0.5, 1.25)):
        q = np.add(HOME, 0.1 * i)
        at = Duration(sec=int(t), nanosec=int(t % 1 * 1e9))
        pts.append(JointTrajectoryPoint(positions=list(q[::-1]), time_from_start=at))
    times, positions = trajectory(names, pts)
    assert np.allclose(times, [0.0, 0.5, 1.25, 1.55])  # the end held 0.3 s (REAL 14.12.)
    assert np.allclose(positions[-2:], [np.add(HOME, 0.2)] * 2)


def test_the_request_goes_to_the_goal_within_the_speed():
    class Node:  # what MoveItPlanner needs of a node, without ROS running
        def create_client(self, *a):
            return None

    req = MoveItPlanner(Node()).request(HOME, np.add(HOME, 0.3), speed=0.3)
    assert req.group_name == "ur_manipulator"
    assert abs(req.max_velocity_scaling_factor - 0.3) < 1e-9
    goal = {c.joint_name: c.position for c in req.goal_constraints[0].joint_constraints}
    assert np.allclose([goal[n] for n in JOINT_NAMES], np.add(HOME, 0.3))


def test_the_knob_tasks_scene_has_the_2fg7_the_lock_and_a_ceiling_under_the_servers_limit():
    from team_green_ros.knob_task import planner
    from team_green_ros.moveit_planner import CEILING

    class Node:
        def create_client(self, *a):
            return None

        def get_logger(self):
            class Log:
                def info(self, *a):
                    pass

            return Log()

    p = planner(Node())
    sent = []
    p._apply = sent.append
    p.place(DoorCell.load(), None)
    world = {o.id: o for o in sent[0].world.collision_objects}
    tool = {a.object.id for a in sent[0].robot_state.attached_collision_objects}
    assert {"lock", "ceiling", "door", "cabinet"} <= set(world)
    assert tool == {"twofg_body", "finger_a", "finger_b", "d455"}
    assert world["ceiling"].primitive_poses[0].position.z - 0.01 == CEILING < 1.6
    p._door(90.0)  # the lock moves with the door
    assert {o.id for o in sent[1].world.collision_objects} == {"door", "lock"}
