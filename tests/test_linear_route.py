"""The straight route (capability level): a pose target is reached along the straight line with the shortest
turn when the arm can follow it; the planner's joint path is the fallback."""

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from worldrua.base.controller import motion
from worldrua.base.controller.executor import Replan

REACH = 0.4  # metres of grasp-point travel per radian of joints 0, 1, 2 (the scripted arm)


def rz(angle):
    return Rotation.from_euler("z", angle).as_matrix()


class LineArm:
    """A scripted arm: joints 0-2 move the grasp point along x, y, -z; joint 5 turns it about z. Its inverse
    kinematics is exact, returns the solution nearest the seed first, and can be given a hole or a branch flip."""

    def __init__(self, hole=None, flip_at=None):
        self.hole, self.flip_at, self.calls = hole, flip_at, 0
        self.path_diagnostics, self._path_searches = {}, {}

    def fk(self, arm, q):
        q = np.asarray(q, float)
        return np.array([REACH * q[0], REACH * q[1], 1.0 - REACH * q[2]]), rz(q[5])

    def ik_candidates(self, arm, seed, p, r):
        self.calls += 1
        if self.hole and self.hole[0] <= p[0] <= self.hole[1]:
            raise Replan("left target is not reachable with the requested orientation: no IK solution")
        yaw = math.atan2(r[1, 0], r[0, 0])
        yaw += 2 * math.pi * round((seed[5] - yaw) / (2 * math.pi))  # the turn nearest the seed
        q = np.array([p[0] / REACH, p[1] / REACH, (1.0 - p[2]) / REACH, 0.0, 0.0, yaw])
        if self.flip_at is not None and self.calls == self.flip_at:
            q[3] += 2.0  # the solver's nearest solution is on another branch
        return [q]


START = np.zeros(6)


def test_a_reachable_target_is_approached_in_a_straight_line_with_the_shortest_turn():
    b = LineArm()
    goal_p, goal_r = np.array([0.10, 0.0, 1.0]), rz(math.radians(40))
    knots = motion.linear_path(b, "left", START, goal_p, goal_r)
    assert len(knots) == 5 == b.calls  # 10 cm at 2 cm a knot, 40 degrees at 8 a knot
    points = np.array([b.fk("left", q)[0] for q in knots])
    assert np.allclose(points[:, 0], [0.02, 0.04, 0.06, 0.08, 0.10]) and np.allclose(points[-1], goal_p)
    offsets = np.cross(points - b.fk("left", START)[0], goal_p - b.fk("left", START)[0])
    assert np.abs(offsets).max() < 1e-9  # every knot lies on the line
    assert np.allclose(np.degrees(knots[:, 5]), [8, 16, 24, 32, 40])
    path = motion.plan_path(b, "left", START, goal_p, goal_r)
    record = b.path_diagnostics["left"]
    assert np.allclose(path, knots) and record["route"] == "linear" and record["rejection"] is None
    assert record["grasp_sweep_m"] < 1e-6 and record["path_rotation_deg"] == pytest.approx(40, abs=0.5)
    assert "left" not in b._path_searches  # no planner search was needed


def test_no_straight_route_where_a_knot_has_no_solution_or_the_joints_would_jump():
    goal = (np.array([0.10, 0.0, 1.0]), np.eye(3))
    assert motion.linear_path(LineArm(hole=(0.05, 0.07)), "left", START, *goal) is None
    assert motion.linear_path(LineArm(flip_at=3), "left", START, *goal) is None
    far = (np.array([1.5, 0.0, 1.0]), np.eye(3))  # more knots than a straight route may have
    assert motion.linear_path(LineArm(), "left", START, *far) is None
    assert motion.linear_path(object(), "left", START, *goal) is None  # a backend without stepwise IK


def test_the_planner_is_the_fallback_and_keeps_the_note_of_the_straight_try(monkeypatch):
    planned = np.array([[0.1, 0.0, 0.0, 0.0, 0.0, 0.0], [0.25, 0.0, 0.0, 0.0, 0.0, 0.0]])

    class FakeSearch:
        def __init__(self, b, arm, start, p, r):
            record = {"rejection": None, "max_joint_excursion_deg": 14.0, "goal_joint_limit_margin_deg": 40.0,
                      "candidate_cost": 0.3, "route": "pose_plan", "candidate_index": 0}
            self.first, self.candidates, self.attempts = record, [(0.3, planned, record)], [record]

        def expand(self, *args):
            raise AssertionError("the first planner choice was good enough")

        def diagnostics(self, record):
            return dict(record)

    monkeypatch.setattr(motion, "PosePathSearch", FakeSearch)
    b = LineArm(hole=(0.05, 0.07))
    path = motion.plan_path(b, "left", START, np.array([0.10, 0.0, 1.0]), np.eye(3))
    assert np.array_equal(path, planned) and b.path_diagnostics["left"]["route"] == "pose_plan"
    assert isinstance(b._path_searches["left"], FakeSearch)


def test_other_routes_can_still_be_asked_for_after_a_straight_one(monkeypatch):
    built = []

    class FakeSearch:
        def __init__(self, b, arm, start, p, r):
            built.append(arm)
            self.start, self.p, self.r = (np.array(v, float) for v in (start, p, r))
            record = {"candidate_cost": 0.5, "route": "seeded_ik_joint_plan", "candidate_index": 1}
            self.candidates = [(0.5, np.array([[0.2, 0, 0, 0, 0, 0.0]]), record)]

        def expand(self, check_deadline):
            pass

        def diagnostics(self, record):
            return dict(record)

    monkeypatch.setattr(motion, "PosePathSearch", FakeSearch)
    b = LineArm()
    goal = (np.array([0.08, 0.0, 1.0]), np.eye(3))
    motion.plan_path(b, "left", START, *goal)
    assert b.path_diagnostics["left"]["route"] == "linear" and built == []
    options = motion.path_alternatives(b, "left", START, *goal, lambda: None)  # e.g. after an inter-arm clearance refusal
    assert built == ["left"] and options[0][1]["route"] == "seeded_ik_joint_plan"


def test_the_arm_model_uses_static_cad_wrist_bounds_and_actuator_rated_speed_cap():
    from worldrua.base.controller.joint_limits import JointLimits

    limits = JointLimits.from_urdf([f"joint{i}" for i in range(1, 7)])
    assert limits.bounds.tolist() == [[-10.0, 10.0], [-10.0, 10.0], [-10.0, 10.0], [-1.93, 1.73], [-1.52, 1.55], [-3.14, 3.14]]
    reachable = np.array([0.0, 1.6, 0.8, -1.8, 1.5, 0.0])
    assert np.array_equal(limits.validate(reachable), reachable)
    beyond = reachable.copy()
    beyond[3] = -2.10
    with pytest.raises(Replan, match="joint4 target outside configured joint limit"):
        limits.validate(beyond)
    assert motion.ACTUATOR_VELOCITY_LIMIT_RAD_S == 5.0
    assert motion.JOINT_SPEED_RAD_S == 4.0
