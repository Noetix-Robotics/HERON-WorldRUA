# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/controller/backend.py.
# Changes: package paths; timed next_action and hold action;
# calibration fields and each arm's base position in the observation; IK rejections name target and base;
# the finger gap and possession measured from each wrist image (worldrua.base.gripper_gap); the table, the gap
# table and the platform block of the observation come from the robot body (worldrua.base.body); so do the arm model
# (description, joint names, reported link, finger links, grasp offset, fingertip reach) and the arms present: a
# one-arm body has no inter-arm clearance, shows its other arm as absent and refuses targets and gripper commands for
# it, and a binary gripper refuses a commanded width (refuse_unsupported); the scene the planner registered is kept
# (set_scene), and validate_scene refuses a configuration in which a moving arm or the thing it holds comes too
# close to a registered thing.
"""Remote policy backend: standard observations and static robot geometry only."""
from __future__ import annotations
import copy
import math
import threading
from pathlib import Path
from types import SimpleNamespace
from functools import lru_cache
from .collision import RobotGeometry, pair_clearance
from . import scene_model
import numpy as np
from scipy.spatial.transform import Rotation
from ..protocol import ARMS
from .robot_geometry import (grasp_frame, flange_pose, matrix_to_quat_wxyz, jaw_gap_mm, POSE_FINGER_LINKS,
    TABLE_SURFACE_Z, TOOL_TABLE_GUARD_Z, finger_face_offset)
from .executor import Replan, Ended, angle, execution_limits
from .. import gripper_gap
from .. import body as robot_body
from .joint_limits import JointLimits


def array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


class Backend:
    def __init__(self, observation, body=None):
        #: The platform's constants (table, cameras, gripper scale, gap table): worldrua.base.body.
        self.body = body or robot_body.active()
        #: The arms present on this platform (both on RoboDojo and RoboTwin) and the arm model they share.
        self.arms = tuple(getattr(self.body, 'arms', ARMS))
        self.arm_model = self.body.arm
        #: Per-joint playback speed cap (rad/s) from the arm's hardware description (4.0 on ARX X5, 2.0 on Franka).
        self.joint_speed_rad_s = float(getattr(self.arm_model, 'joint_speed_rad_s', 4.0) or 4.0)
        #: How far the platform's joint position control trails a commanded motion (s); 0 on the ARX X5.
        self.tracking_lag_s = float(getattr(self.body, 'tracking_lag_s', 0.0) or 0.0)
        #: How far from its target an arm may end before its group counts as not arrived (5 mm on the ARX X5).
        self.arrival_tolerance_m = float(getattr(self.body, 'arrival_tolerance_m', 0.005) or 0.005)
        #: The gripper's own finger readings of the last few observations, per arm (platforms that send them).
        self.reading_source = getattr(self.body, 'gripper_reading', None)
        self._readings = {a: [] for a in self.arms}
        self._record_readings(observation)
        self.raw = observation
        self.observation_index = 0
        model = self.arm_model
        self.geometry = RobotGeometry(model.urdf, model.collision_spheres, model.joint_names, model.finger_joints)
        self.control_dt = 1./float(observation['additional_info']['frequency'])
        self.steps = 0
        self.actions_sent = 0
        self.step_phase = 'initial'
        self.on_step_acknowledged = lambda: None
        self.cmd_g = self.grippers()
        self.held_width_mm = {a: None for a in self.arms}
        self._gap_cache = None
        self._collision_ranges = None
        #: What the planner registered from its own measurements: obstacles on the table and the things in the hands.
        self.scene = scene_model.validate_scene(None)
        self._scene_start_cache = None
        #: The robot's own fixed parts within reach (none on RoboDojo, RoboTwin's X5 pair and RoboVoLo).
        self.fixed_obstacles = tuple(scene_model.obstacle(o['name'], o['center'], o['size'], o.get('yaw_deg', 0.),
                                                          o.get('shape', 'box'))
                                     for o in (getattr(self.body, 'fixed_obstacles', ()) or ()))
        self._body_start_cache = None
        #: Holonomic mobile base and vertical torso specification (None on fixed-base platforms).
        self.mobile_base = getattr(self.body, 'mobile_base', None)
        self.collision_context = {}
        self.last_collision = None
        names = list(model.joint_names)
        for a, q in self.joints().items():
            if len(q) != len(names):
                raise ValueError(f'{a} arm reports {len(q)} joints; the arm model {model.name} has {len(names)}')
        self.joint_limits = {a:JointLimits.from_urdf(names, urdf=model.urdf) for a in self.arms}
        self.origin_joints = {a: q.copy() for a, q in self.joints().items()}
        self.robots = {}
        self.planners = {}
        self._refresh_robot_origins(validate=True)
        self.origin_poses = {a:self.pose(a) for a in self.arms}
        self.origin_ee_positions = {a:array(self.raw['state'][f'{a}_ee_pose'])[:3].copy() for a in self.arms}
        self.planners = {a:LazyPlanner(self,a) for a in self.arms}
        self.path_diagnostics = {}
        self._condition = threading.Condition()
        self._pending = None
        self._delivered = self._acknowledged = self._cancelled = False
        self._error = None

    def _refresh_robot_origins(self, *, validate=False):
        """Infer each arm's world base transform from permitted joint/EEF observations and static URDF FK."""
        changed = False
        for a, q in self.joints().items():
            if validate:
                self.joint_limits[a].validate_measured(q)
            local = self.geometry.frames(q)[self.arm_model.flange_link]
            measured = array(self.raw['state'][f'{a}_ee_pose'])
            world_r = Rotation.from_quat(measured[3:], scalar_first=True).as_matrix()
            base_r = world_r @ local[:3, :3].T
            base_p = measured[:3] - base_r @ local[:3, 3]
            pose7 = np.r_[base_p, matrix_to_quat_wxyz(base_r)]
            prev = self.robots.get(a)
            if prev is None:
                self.robots[a] = SimpleNamespace(entity_origin_pose=pose7)
                changed = True
            else:
                old = np.asarray(prev.entity_origin_pose, float)
                pos_diff = float(np.linalg.norm(pose7[:3] - old[:3]))
                quat_dot = abs(float(np.dot(pose7[3:], old[3:])))
                if pos_diff > 1e-5 or quat_dot < 1.0 - 1e-8:
                    prev.entity_origin_pose = pose7
                    changed = True
                    planner = self.planners.get(a)
                    if planner is not None and planner.instance is not None and planner.cached_origin_z is not None:
                        if abs(float(pose7[2]) - planner.cached_origin_z) > 0.015:
                            planner.instance = None
        if changed:
            self._robot_geometry.cache_clear()

    def base_pose(self):
        """Live mobile-base SE(2) pose and torso elevation inferred from proprioception, or None on fixed platforms."""
        if self.mobile_base is None or not self.arms:
            return None
        origin = np.asarray(self.robots[self.arms[0]].entity_origin_pose, float).reshape(7)
        base_r = Rotation.from_quat(origin[3:], scalar_first=True).as_matrix()
        yaw_rad = float(math.atan2(base_r[1, 0], base_r[0, 0]))
        torso_m = float(origin[2] - self.mobile_base.arm_mount_base_z_m)
        return {
            'xy': origin[:2].copy(),
            'yaw_rad': yaw_rad,
            'torso_m': torso_m,
            'arm_mount_z_m': float(origin[2]),
            'R': base_r,
        }

    def _record_readings(self, observation):
        if self.reading_source is None:
            return
        for a in self.arms:
            value = (observation.get('state') or {}).get(f'{a}_gripper_reading')
            if value is None:
                continue
            history = self._readings[a]
            history.append(float(array(value).reshape(-1)[0]))
            del history[:-max(1, int(self.reading_source.window))]

    def reading_gap_mm(self, arm):
        """The gap between the pads (mm) from the median of the last finger readings, or None without readings."""
        history = self._readings.get(arm) or []
        if self.reading_source is None or not history:
            return None
        return float(self.reading_source.to_gap_mm(float(np.median(history))))

    def joints(self):
        return {a:array(self.raw['state'][f'{a}_arm_joint_state']).astype(float).copy() for a in self.arms}

    def legal_joints(self, q=None, *, margin=0.0):
        """Measured joints projected inside configured limits when a physical compliant stop flexed slightly."""
        raw = self.joints() if q is None else q
        return {a: self.joint_limits[a].project_measured(raw[a], margin=margin) for a in self.arms}

    def grippers(self):
        """RoboDojo's ee_joint_state is a command echo, never a measured opening (see measured_grippers)."""
        return {a:float(array(self.raw['state'][f'{a}_ee_joint_state']).reshape(-1)[0]) for a in self.arms}

    def gripper_commands(self):
        return dict(self.cmd_g)

    def pose(self, arm):
        return grasp_frame(array(self.raw['state'][f'{arm}_ee_pose']).astype(float))

    def sim_time(self):
        return self.steps*self.control_dt

    def budget_state(self):
        return {'control_steps_used': self.steps,
                'control_steps_sent': self.actions_sent,
                'unacknowledged_actions': self.actions_sent-self.steps,
                'sim_time_s': self.sim_time(), 'control_dt_s': self.control_dt}

    def ended(self):
        return self._cancelled

    def step(self, q, g, *, base_vel_world=None, torso_height_m=None):
        with self._condition:
            if self._cancelled: raise Ended()
            if any(not np.isfinite(g[a]) or not 0 <= g[a] <= 1 for a in self.arms):
                raise ValueError('Invalid normalized gripper command')
            action = {}
            for a in self.arms:
                self.joint_limits[a].validate(q[a])
                action[f'{a}_arm_joint_state'] = np.asarray(q[a],dtype=np.float32).copy()
                action[f'{a}_ee_joint_state'] = np.array([g[a]],dtype=np.float32)
            if base_vel_world is not None:
                v = np.asarray(base_vel_world, dtype=np.float32).reshape(3)
                if not np.isfinite(v).all():
                    raise ValueError('Invalid non-finite base_vel_world')
                action['base_vel_world'] = v.copy()
            if torso_height_m is not None:
                tz = float(torso_height_m)
                if not math.isfinite(tz):
                    raise ValueError('Invalid non-finite torso_height_m')
                action['torso_height_m'] = np.array([tz], dtype=np.float32)
            self.cmd_g = dict(g)
            self._pending, self._delivered, self._acknowledged = action,False,False
            self._condition.notify_all()
            self._condition.wait_for(lambda:self._acknowledged or self._cancelled)
            if self._cancelled: raise Ended()

    def hold_current(self):
        pass  # No hidden action or physics step.

    def refuse_unsupported(self, group):
        """Refuse what this platform's body cannot do (nothing on RoboDojo and RoboTwin): a target or gripper
        command for an absent arm, and a commanded width on a gripper that only opens and closes."""
        for a in ARMS:
            if a in self.arms:
                continue
            command = (group.get('grippers') or {}).get(a) or {}
            if group.get('active_arms') in (a, 'both') or group.get(a) is not None or command.get('command', 'keep') != 'keep':
                present = ' and '.join(self.arms)
                raise Replan(f'this platform has no {a} arm (one arm: {present}): set active_arms to {present} or none, '
                             f'{a} to null and its gripper command to keep')
        if getattr(self.body, 'gripper_binary', False):
            for a in self.arms:
                command = (group.get('grippers') or {}).get(a) or {}
                if command.get('command') == 'width':
                    raise Replan(f'{a} gripper only opens and closes on this platform: use open or close, not width')
        base_cmd, torso_cmd = group.get('base'), group.get('torso')
        if base_cmd is not None or torso_cmd is not None:
            if self.mobile_base is None:
                raise Replan('this platform has a fixed base and no movable torso: omit base and torso')
            if group.get('active_arms') != 'none':
                raise Replan('command mobile base or torso motion with active_arms="none" (retract or hold the arm first, '
                             'move base/torso, then re-observe and plan arm targets from the updated station)')
            if torso_cmd is not None:
                lo, hi = self.mobile_base.torso_range_m
                h = float(torso_cmd['height_m'])
                if not (lo - 1e-6 <= h <= hi + 1e-6):
                    raise Replan(f'torso height_m {h:.3f} m is outside this robot\'s range [{lo:.3f}, {hi:.3f}] m')
            if base_cmd is not None:
                bp = self.base_pose()
                if bp is not None:
                    pts = [bp['xy']]
                    if base_cmd.get('waypoints_xy_m'):
                        pts.extend(np.asarray(w, float) for w in base_cmd['waypoints_xy_m'])
                    if base_cmd.get('target_xy_m') is not None:
                        pts.append(np.asarray(base_cmd['target_xy_m'], float))
                    elif base_cmd.get('forward_m') is not None or base_cmd.get('left_m') is not None:
                        fwd = float(base_cmd.get('forward_m') or 0.0)
                        left = float(base_cmd.get('left_m') or 0.0)
                        pts.append(bp['xy'] + bp['R'][:2, 0] * fwd + bp['R'][:2, 1] * left)
                    travel = sum(float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1))
                    if travel > 8.0:
                        raise Replan(f'requested base travel {travel:.2f} m exceeds room navigation bound (8.0 m); '
                                     'check triangulated target_xy_m coordinates')

    @property
    def table_guard_z(self):
        """The tool's geometric lower bound: the platform's table top, with RoboDojo's guard margin (none)."""
        return float(self.body.table_surface_z) + (TOOL_TABLE_GUARD_Z - TABLE_SURFACE_Z)

    def planner_target_pose(self, a, seed, p, r):
        # Anchor both pose planning and IK to the actual joint seed, not the previous
        # requested target (which might have been rejected or only partially reached).
        reference = matrix_to_quat_wxyz(self.fk(a, seed)[1])
        return flange_pose(p, r, reference_quaternion=reference)

    def ik(self, a, seed, p, r):
        return self.ik_candidates(a, seed, p, r)[0]

    def ik_candidates(self, a, seed, p, r):
        clean_seed = self.joint_limits[a].project_measured(seed, margin=1e-5)
        result = self.planners[a].solve_ik_to_joint(clean_seed, self.planner_target_pose(a, clean_seed, p, r),
                    copy.deepcopy(self.robots[a].entity_origin_pose))
        if result.get('status') != 'Success':
            base = np.asarray(self.robots[a].entity_origin_pose[:3], float)
            raise Replan(f'{a} target {np.round(np.asarray(p, float), 3).tolist()} is not reachable with the requested '
                         f'orientation: no IK solution ({float(np.linalg.norm(np.asarray(p, float) - base)):.2f} m from the '
                         f'{a} arm base at {np.round(base, 3).tolist()}); change the pose, the approach or the arm')
        candidates = []
        for raw in result.get('joint_candidates', [result.get('joint_value')]):
            try:
                q = self.nearest_joint_equivalent(a, raw, seed)
            except Replan:
                continue
            if not any(np.max(abs(q-other)) < 1e-3 for other in candidates):
                candidates.append(q)
        if not candidates:
            raise Replan(f'{a} has no IK candidate within configured joint limits')
        return sorted(candidates, key=lambda q:float(np.linalg.norm(q-seed)))

    def nearest_joint_equivalent(self, arm, q, seed):
        return self.joint_limits[arm].nearest(q, seed)

    def plan_free(self, a, start, p, r):
        from .motion import plan_path
        return plan_path(self, a, start, p, r)

    def alternative_paths(self, a, start, p, r, check_deadline):
        from .motion import path_alternatives
        return path_alternatives(self, a, start, p, r, check_deadline)

    def reference_fk(self, a, q):
        planner = self.planners[a]
        kin = planner.motion_planner.compute_kinematics(planner._build_joint_state(q))
        tool = kin.tool_poses.to_dict()[planner.ee_link]
        p = array(tool.position).reshape(-1)[:3] - np.asarray(planner.frame_bias)
        quat = array(tool.quaternion).reshape(-1)[:4]
        local_r = Rotation.from_quat(quat, scalar_first=True).as_matrix()
        origin = array(self.robots[a].entity_origin_pose).reshape(7)
        base_r = Rotation.from_quat(origin[3:], scalar_first=True).as_matrix()
        world_r = base_r @ local_r
        flange_p = origin[:3] + base_r @ p
        return flange_p + self.arm_model.grasp_offset_m*world_r[:, 0], world_r

    @lru_cache(maxsize=4096)
    def _robot_geometry(self, a, joints, finger):
        origin = array(self.robots[a].entity_origin_pose).reshape(7)
        bias = np.zeros(3)  # bundled X5 configuration has zero frame_bias
        T = self.geometry.frames(joints, finger)[self.arm_model.flange_link]
        base = Rotation.from_quat(origin[3:], scalar_first=True).as_matrix()
        rotation = base @ T[:3,:3]
        position = origin[:3] + base @ (T[:3,3]-bias)
        spheres = self.geometry.world_spheres(joints, origin, finger, bias)
        return (position+self.arm_model.grasp_offset_m*rotation[:,0], rotation), spheres

    def fk(self, a, q):
        return self._robot_geometry(a, tuple(np.asarray(q,dtype=float)), self.arm_model.finger_open_m)[0]

    def gripper_estimates(self, group, when, previous=None):
        widths = dict(self.held_width_mm if previous is None else previous)
        for a in self.arms:
            command = group['grippers'][a]
            if command['when'] == when:
                if command['command'] == 'open':
                    widths[a] = None
                elif command.get('held_width_mm') is not None:
                    widths[a] = float(command['held_width_mm'])
        return widths

    @staticmethod
    def collision_gap_range(command, held_width):
        gap = jaw_gap_mm(command)
        if held_width is None and gap < .8:
            # A close command alone cannot establish the width of a held object.
            return (.8, jaw_gap_mm(1.))
        gap = max(.8, gap, held_width or 0.)
        return (gap, gap)

    def set_collision_grippers(self, before, after, held_before=None, held_after=None):
        held_before = self.held_width_mm if held_before is None else held_before
        held_after = held_before if held_after is None else held_after
        self._collision_ranges = {}
        for a in self.arms:
            lo = self.collision_gap_range(before[a], held_before[a])
            hi = self.collision_gap_range(after[a], held_after[a])
            self._collision_ranges[a] = (min(lo[0], hi[0]), max(lo[1], hi[1]))

    def _pair_distance(self, q, ranges):
        """Clearance between the two arms' collision spheres at joints q, with the given finger gap ranges."""
        spheres = {}
        for a in self.arms:
            gaps = (ranges or {}).get(a, self.collision_gap_range(self.cmd_g[a], self.held_width_mm[a]))
            fingers = [max(0., gap/2000.-finger_face_offset()) for gap in gaps]
            lo = self._robot_geometry(a,tuple(np.asarray(q[a],float)),fingers[0])[1]
            hi = self._robot_geometry(a,tuple(np.asarray(q[a],float)),fingers[1])[1]
            spheres[a] = ((lo[0]+hi[0])/2, np.maximum(lo[1],hi[1])+np.linalg.norm(hi[0]-lo[0],axis=1)/2,lo[2])
        return pair_clearance(spheres['left'],spheres['right'], details=True)

    def _body_start(self, a):
        key = (self.observation_index, tuple(round(float(self.cmd_g[x]), 6) for x in self.arms), id(self.scene))
        if self._body_start_cache is None or self._body_start_cache[0] != key:
            self._body_start_cache = (key, {})
        cache = self._body_start_cache[1]
        if a not in cache:
            bodies = self._scene_bodies(a, self.joints()[a])
            cache[a] = {item['name']: scene_model.nearest(*bodies, item)[0] for item in self.fixed_obstacles}
        return cache[a]

    def validate_body(self, q):
        for a in self.arms:
            if a not in q:
                continue
            centers, radii, names = self._scene_bodies(a, q[a])
            for item in self.fixed_obstacles:
                distance, part, point = scene_model.nearest(centers, radii, names, item)
                required = scene_model.required_clearance(self._body_start(a).get(item['name'], 1.))
                if distance < required:
                    self.last_collision = {'obstacle': item['name'], 'arm': a, 'part': part,
                                           'clearance_mm': distance*1000, 'required_mm': required*1000,
                                           'point_m': np.asarray(point, float).tolist(), **self.collision_context,
                                           'geometry_source': "the robot's own description (a fixed part of this robot)"}
                    error = Replan(f'{a} {part} would come within {distance*1000:.0f} mm of {item["name"]} (a fixed part '
                                   f'of this robot that never moves; required {required*1000:.0f} mm): keep the arm '
                                   'clear of it with another pose or an intermediate pose; see collision feedback')
                    error.collision = copy.deepcopy(self.last_collision)
                    raise error

    def planner_obstacles(self, a):
        origin = np.asarray(self.robots[a].entity_origin_pose, float).reshape(7)
        base = Rotation.from_quat(origin[3:], scalar_first=True).as_matrix()
        out = {}
        for item in self.fixed_obstacles:
            if item['shape'] != 'box':
                raise ValueError(f'fixed part {item["name"]!r}: only boxes go to the motion planner')
            yaw = Rotation.from_euler('z', item['yaw_deg'], degrees=True).as_matrix()
            local = base.T @ (np.asarray(item['center'], float) - origin[:3])
            out['body_' + ''.join(c if c.isalnum() else '_' for c in item['name'])] = {
                'dims': [float(v) for v in item['size']],
                'pose': [*map(float, local), *map(float, matrix_to_quat_wxyz(base.T @ yaw))]}
        return out

    def validate_pair(self, q, *, measured=False):
        for a in self.arms:
            if measured:
                self.joint_limits[a].validate_measured(q[a])
            else:
                self.joint_limits[a].validate(q[a])
            p,r = self.fk(a,q[a])
            if min(p[2],(p+self.arm_model.fingertip_reach_m*r[:,0])[2]) < self.table_guard_z:
                raise Replan(f'{a} tool would penetrate the table')
        if self.fixed_obstacles:
            self.validate_body(q)
        if len(self.arms) < 2:
            return  # one arm: no inter-arm clearance
        distance,links,points = self._pair_distance(q, self._collision_ranges)
        if distance < .002:
            self.last_collision = {'clearance_mm': distance*1000, 'required_mm': 2.,
                'links': list(links), **points, **self.collision_context,
                'gap_ranges_mm': copy.deepcopy(self._collision_ranges),
                'geometry_source': 'command and held-width estimate; not measured opening'}
            error = Replan(f'inter-arm clearance {distance*1000:.1f} mm at {links}; required 2.0 mm; see collision feedback')
            error.collision = copy.deepcopy(self.last_collision)
            raise error

    # -- the scene the planner registered ---------------------------------------------------------------------
    def set_scene(self, scene):
        """Take the obstacles and held things that come with a plan (None: nothing registered)."""
        self.scene = scene_model.validate_scene(scene)
        self._scene_start_cache = None

    def _scene_bodies(self, a, q):
        """What of arm ``a`` at joints ``q`` must keep clear of obstacles: its collision spheres with the fingers
        at their widest for this plan, and points over the thing it holds."""
        gaps = (self._collision_ranges or {}).get(a, self.collision_gap_range(self.cmd_g[a], self.held_width_mm[a]))
        pose, (centers, radii, names) = self._robot_geometry(a, tuple(np.asarray(q, float)), max(0., max(gaps)/2000.-finger_face_offset()))
        centers, radii, names = np.asarray(centers, float), np.asarray(radii, float), list(names)
        item = self.scene['held'].get(a)
        if item is not None:
            points = scene_model.held_points(pose, item)
            centers = np.vstack([centers, points])
            radii = np.r_[radii, np.zeros(len(points))]
            names += [f'held {item["name"] or "thing"}'] * len(points)
        return centers, radii, names

    def _scene_start(self, a):
        """Clearance of arm ``a`` from each obstacle as it stands now, per observation and scene."""
        key = (self.observation_index, id(self.scene),
               tuple(round(float(self.cmd_g[x]), 6) for x in getattr(self, 'arms', ARMS)))
        if self._scene_start_cache is None or self._scene_start_cache[0] != key:
            self._scene_start_cache = (key, {})
        cache = self._scene_start_cache[1]
        if a not in cache:
            bodies = self._scene_bodies(a, self.joints()[a])
            cache[a] = {item['name']: scene_model.nearest(*bodies, item)[0] for item in self.scene['obstacles']}
        return cache[a]

    def validate_scene(self, q, moving, touch=()):
        """Refuse a configuration in which a moving arm, or the thing it holds, comes within the margin of a
        registered obstacle not listed in ``touch``."""
        if not self.scene['obstacles']:
            return
        for a in moving:
            own = (self.scene['held'].get(a) or {}).get('name')
            bodies = None
            for item in self.scene['obstacles']:
                if item['name'] == own or item['name'] in touch:
                    continue
                if bodies is None:
                    bodies = self._scene_bodies(a, q[a])
                centers, radii, names = bodies
                distance, part, point = scene_model.nearest(centers, radii, names, item)
                required = scene_model.required_clearance(self._scene_start(a).get(item['name'], 1.))
                if distance < required:
                    self.last_collision = {'obstacle': item['name'], 'arm': a, 'part': part,
                                           'clearance_mm': distance*1000, 'required_mm': required*1000,
                                           'point_m': np.asarray(point, float).tolist(), **self.collision_context,
                                           'geometry_source': 'the obstacle as registered by the planner'}
                    error = Replan(f'{a} {part} would come within {distance*1000:.0f} mm of {item["name"]!r} (a registered '
                                   f'thing; required {required*1000:.0f} mm): go around or above it with an intermediate '
                                   'pose, name it in touch if this move is meant to touch it, or correct the scene if it '
                                   'is not there; see collision feedback')
                    error.collision = copy.deepcopy(self.last_collision)
                    raise error

    def validate_base_scene(
        self,
        start_xy,
        start_yaw: float,
        waypoints_xy,
        goal_xy,
        goal_yaw: float,
        touch=(),
        *,
        start_torso: float | None = None,
        goal_torso: float | None = None,
        has_base: bool = True,
    ):
        """Refuse a mobile-base / torso path where the wheeled footprint or upper body (arm + held item) hits scene."""
        if self.mobile_base is None or not self.scene['obstacles']:
            return
        mb = self.mobile_base
        xr, yr, h = mb.footprint_x_range_m, mb.footprint_y_range_m, mb.footprint_height_m
        start_xy = np.asarray(start_xy, float)[:2]
        goal_xy = np.asarray(goal_xy, float)[:2]
        wps = [np.asarray(w, float)[:2] for w in (waypoints_xy or ())]
        bp_now = self.base_pose()
        t0 = float(bp_now['torso_m']) if start_torso is None else float(start_torso)
        t1 = t0 if goal_torso is None else float(goal_torso)

        base_items = []
        start_d = {}
        if has_base:
            cand_base = [item for item in self.scene['obstacles'] if item['name'] not in touch]
            start_d = {
                item['name']: scene_model.base_clearance(start_xy, start_yaw, xr, yr, h, item)[0]
                for item in cand_base
            }
            base_items = [item for item in cand_base if math.isfinite(start_d[item['name']])]

        upper_arms = []
        q_hold = self.legal_joints()
        c0, s0 = math.cos(float(start_yaw)), math.sin(float(start_yaw))
        for a in self.arms:
            own = (self.scene['held'].get(a) or {}).get('name')
            u_items = [item for item in self.scene['obstacles'] if item['name'] != own and item['name'] not in touch]
            if not u_items:
                continue
            centers0, radii0, names0 = self._scene_bodies(a, q_hold[a])
            u_start = {item['name']: scene_model.nearest(centers0, radii0, names0, item)[0] for item in u_items}
            rel_x = centers0[:, 0] - float(start_xy[0])
            rel_y = centers0[:, 1] - float(start_xy[1])
            local_x = c0 * rel_x + s0 * rel_y
            local_y = -s0 * rel_x + c0 * rel_y
            local_z = centers0[:, 2].copy()
            upper_arms.append((a, local_x, local_y, local_z, radii0, names0, u_items, u_start))

        if not base_items and not upper_arms:
            return

        def wrap(a: float) -> float:
            return (a + math.pi) % (2.0 * math.pi) - math.pi

        dyaw = wrap(float(goal_yaw) - float(start_yaw))
        knots = [start_xy, *wps, goal_xy]
        seg_lens = [float(np.linalg.norm(knots[i + 1] - knots[i])) for i in range(len(knots) - 1)]
        total_dist = sum(seg_lens)
        samples: list[tuple[np.ndarray, float]] = []

        if not has_base or (total_dist <= 1e-6 and abs(dyaw) <= 1e-4):
            if abs(t1 - t0) > 1e-4:
                nt = max(1, math.ceil(abs(t1 - t0) / 0.03))
                for k in range(1, nt + 1):
                    samples.append((start_xy.copy(), float(start_yaw)))
        elif total_dist <= 0.45:
            if total_dist > 1e-6:
                n = max(1, math.ceil(total_dist / 0.04))
                for k in range(1, n + 1):
                    samples.append((start_xy + (k / n) * (goal_xy - start_xy), float(start_yaw)))
            if abs(dyaw) > 1e-4:
                ny = max(1, math.ceil(abs(dyaw) / math.radians(6.0)))
                for k in range(1, ny + 1):
                    samples.append((goal_xy, float(start_yaw) + (k / ny) * dyaw))
        else:
            traveled = 0.0
            turn_span = max(0.05, total_dist - 0.20 - 0.38)
            yaw_aligned = abs(dyaw) <= 1e-4
            for p0, p1, slen in zip(knots[:-1], knots[1:], seg_lens):
                if slen <= 1e-6:
                    continue
                n = max(1, math.ceil(slen / 0.04))
                for k in range(1, n + 1):
                    u = k / n
                    pt = p0 + u * (p1 - p0)
                    d_now = traveled + u * slen
                    rem = total_dist - d_now
                    if d_now < 0.20:
                        yaw_s = float(start_yaw)
                    elif rem <= 0.38:
                        if not yaw_aligned:
                            cur_y = float(start_yaw) + np.clip((d_now - 0.20) / turn_span, 0.0, 1.0) * dyaw
                            rem_y = wrap(float(goal_yaw) - cur_y)
                            ny = max(1, math.ceil(abs(rem_y) / math.radians(6.0)))
                            for j in range(1, ny + 1):
                                samples.append((pt, cur_y + (j / ny) * rem_y))
                            yaw_aligned = True
                        yaw_s = float(goal_yaw)
                    else:
                        frac = float(np.clip((d_now - 0.20) / turn_span, 0.0, 1.0))
                        yaw_s = float(start_yaw) + frac * dyaw
                        if frac >= 1.0 - 1e-6:
                            yaw_aligned = True
                    samples.append((pt, yaw_s))
                traveled += slen

        for idx, (xy_s, yaw_s) in enumerate(samples, 1):
            frac = idx / max(1, len(samples))
            dz_s = frac * (t1 - t0)
            for item in base_items:
                d, pt = scene_model.base_clearance(xy_s, yaw_s, xr, yr, h, item)
                req = scene_model.base_required_clearance(start_d[item['name']])
                if d < req:
                    self.last_collision = {
                        'obstacle': item['name'],
                        'part': 'mobile_base',
                        'clearance_mm': d * 1000.0,
                        'required_mm': req * 1000.0,
                        'point_m': np.asarray(pt, float).tolist(),
                        'base_xy_m': np.asarray(xy_s, float).tolist(),
                        'base_yaw_deg': float(np.degrees(yaw_s)),
                        'phase': 'base_torso',
                        'path_fraction': frac,
                        'geometry_source': 'floor-level obstacle as registered in scene',
                    }
                    error = Replan(
                        f'mobile base footprint would come within {d*1000:.0f} mm of {item["name"]!r} '
                        f'(a registered floor-level thing in scene; required {req*1000:.0f} mm) near '
                        f'xy={np.round(xy_s, 3).tolist()} yaw={math.degrees(yaw_s):.1f} deg: compute waypoints with '
                        'scene.route_base(...), name it in touch if docking closer on purpose, or correct scene'
                    )
                    error.collision = copy.deepcopy(self.last_collision)
                    raise error
            if upper_arms:
                cs, ss = math.cos(float(yaw_s)), math.sin(float(yaw_s))
                for a, lx, ly, lz, radii0, names0, u_items, u_start in upper_arms:
                    centers_s = np.column_stack([
                        float(xy_s[0]) + cs * lx - ss * ly,
                        float(xy_s[1]) + ss * lx + cs * ly,
                        lz + dz_s,
                    ])
                    for item in u_items:
                        d, part, pt = scene_model.nearest(centers_s, radii0, names0, item)
                        req = scene_model.required_clearance(u_start[item['name']])
                        if d < req:
                            self.last_collision = {
                                'obstacle': item['name'],
                                'arm': a,
                                'part': part,
                                'clearance_mm': d * 1000.0,
                                'required_mm': req * 1000.0,
                                'point_m': np.asarray(pt, float).tolist(),
                                'base_xy_m': np.asarray(xy_s, float).tolist(),
                                'base_yaw_deg': float(np.degrees(yaw_s)),
                                'phase': 'base_torso',
                                'path_fraction': frac,
                                'geometry_source': 'the obstacle as registered by the planner',
                            }
                            error = Replan(
                                f'{a} {part} would come within {d*1000:.0f} mm of {item["name"]!r} '
                                f'(a registered thing in scene; required {req*1000:.0f} mm) during mobile base/torso '
                                f'motion near xy={np.round(xy_s, 3).tolist()} yaw={math.degrees(yaw_s):.1f} deg: '
                                'retract or raise the arm clear of nearby fixtures before moving the base, route '
                                'around it, name it in touch if intended, or correct scene'
                            )
                            error.collision = copy.deepcopy(self.last_collision)
                            raise error

    def measured_grippers(self):
        """Per arm, the finger gap and possession measured from that arm's wrist image in the current frame."""
        key = (self.observation_index, tuple(round(float(self.cmd_g[a]), 6) for a in self.arms))
        if self._gap_cache is not None and self._gap_cache[0] == key:
            return self._gap_cache[1]
        vision = self.raw.get('vision') or {}
        out = {}
        source = getattr(self, 'reading_source', None)
        for a in self.arms:
            if source is not None and getattr(source, 'continuous', False):
                out[a] = gripper_gap.measured_state(self.reading_gap_mm(a), jaw_gap_mm(self.cmd_g[a]),
                                                    empty_mm=source.empty_mm, tolerance_mm=source.holding_mm,
                                                    open_gap_mm=jaw_gap_mm(1.), source=source.source)
                continue
            if source is not None:
                out[a] = gripper_gap.reading_state(self.reading_gap_mm(a), jaw_gap_mm(self.cmd_g[a]),
                                                   empty_mm=source.empty_mm, holding_mm=source.holding_mm,
                                                   source=source.source)
                continue
            if not self.body.measures_gap:
                out[a] = gripper_gap.not_measured(f'the finger gap is not measured on this platform (no finger silhouette '
                                                  f'table for the wrist cameras of {self.body.name}): judge a grasp from '
                                                  'the wrist image')
                continue
            camera = vision.get(f'cam_{a}_wrist') or {}
            image = array(camera['color']) if 'color' in camera else None
            out[a] = gripper_gap.arm_state(image, jaw_gap_mm(self.cmd_g[a]))
        self._gap_cache = (key, out)
        return out

    def observation(self):
        calibration = {name: {'K':cam['intrinsic_matrix'].tolist(),
            'camera_to_world':cam['extrinsic_matrix'].tolist(),
            'convention':'USD/OpenGL: +X right, +Y up, -Z forward'}
            for name,cam in self.raw['vision'].items()}
        states = {}
        measured = self.measured_grippers()
        model = self.arm_model
        tip, pad = np.asarray(model.fingertip_center_local, float), np.asarray(model.distal_pad_center_local, float)
        for a in ARMS:
            if a not in self.arms:
                states[a] = {'absent': True, 'note': f'this platform has no {a} arm: leave it out of every group '
                                                     f'(target null, gripper keep)'}
                continue
            p, r = self.pose(a)
            if self.mobile_base is not None:
                home_p, home_r = self.fk(a, self.origin_joints[a])
                home_flange = home_p - model.grasp_offset_m * home_r[:, 0]
                home_delta = array(self.raw['state'][f'{a}_ee_pose']).reshape(-1)[:3] - home_flange
            else:
                home_p, home_r = self.origin_poses[a]
                home_delta = array(self.raw['state'][f'{a}_ee_pose']).reshape(-1)[:3] - self.origin_ee_positions[a]
            home_angle = float(np.degrees(angle(r, home_r)))
            states[a] = {'grasp_point': p.tolist(), 'tool_axis': r[:, 0].tolist(),
                         'jaw_axis': r[:, 1].tolist(),
                         'gripper_pose_points': [(p-.02*r[:,1]).tolist(), (p+.02*r[:,1]).tolist()],
                         'gripper_pose_finger_links': list(model.finger_links),
                         'commanded_gripper': self.cmd_g[a],
                         'flange_point': (p-model.grasp_offset_m*r[:,0]).tolist(),
                         'fingertip_center': (p+r@tip).tolist(),
                         'distal_pad_bbox_center': (p+r@pad).tolist(),
                         'commanded_gap_mm': jaw_gap_mm(self.cmd_g[a]),
                         'collision_gap_range_mm': list(self.collision_gap_range(self.cmd_g[a], self.held_width_mm[a])),
                         'held_width_estimate_mm': self.held_width_mm[a],
                         **measured[a],
                         'collision_geometry_source': 'command and held-width estimate; not measured opening',
                         'gripper_state_semantics': self._gap_semantics(),
                         'home_position_error_m': float(np.linalg.norm(home_delta)),
                         'home_orientation_error_deg': home_angle,
                         'home_grasp_point': home_p.tolist(),
                         'home_tool_axis': home_r[:, 0].tolist(),
                         'home_jaw_axis': home_r[:, 1].tolist(),
                         'base_position': np.asarray(self.robots[a].entity_origin_pose[:3], float).tolist()}
        if self.mobile_base is not None:
            bp = self.base_pose()
            mb = self.mobile_base
            states['base'] = {
                'position_xy_m': bp['xy'].tolist(),
                'yaw_deg': float(np.degrees(bp['yaw_rad'])),
                'forward_axis': [float(bp['R'][0, 0]), float(bp['R'][1, 0]), 0.0],
                'left_axis': [float(bp['R'][0, 1]), float(bp['R'][1, 1]), 0.0],
                'arm_mount_z_m': bp['arm_mount_z_m'],
                'torso_height_m': bp['torso_m'],
                'torso_range_m': list(mb.torso_range_m),
                'footprint_local_xy_m': {
                    'x_range_m': list(mb.footprint_x_range_m),
                    'y_range_m': list(mb.footprint_y_range_m),
                    'yaw_pivot_x_m': float(mb.yaw_pivot_x_m),
                },
            }
        return {'source_observation_index':self.observation_index, 'instruction': str(self.raw.get('instruction', self.raw.get('instructions', ''))),
                'state': states, 'calibration': calibration,
                'calibration_source': self.raw.get('calibration_source', {}),
                'calibration_check_px': self.raw.get('calibration_check_px', {}),
                **self.budget_state(), 'execution_limits': execution_limits(self.arrival_tolerance_m, self.joint_speed_rad_s),
                'sim_time_source': 'relative time from acknowledged action steps and supplied control frequency',
                **({'platform': copy.deepcopy(self.body.platform)} if self.body.platform else {})}, self.raw['vision']

    def _gap_semantics(self):
        source = getattr(self, 'reading_source', None)
        if source is None:
            return gripper_gap.GAP_SEMANTICS
        if getattr(source, 'continuous', False):
            return gripper_gap.MEASURED_SEMANTICS.format(tolerance=source.holding_mm, empty=source.empty_mm)
        return gripper_gap.READING_SEMANTICS.format(holding=source.holding_mm, empty=source.empty_mm)

    def update(self, observation):
        with self._condition:
            if abs(1./observation['additional_info']['frequency']-self.control_dt)>1e-9:
                raise ValueError('Control frequency changed during episode')
            if self._pending is not None and not self._delivered:
                raise RuntimeError('Observation arrived before pending action delivery')
            self.raw = observation
            self.observation_index += 1
            self._record_readings(observation)
            if self.mobile_base is not None:
                self._refresh_robot_origins(validate=False)
            if self._pending is not None and self._delivered:
                self.steps += 1
                self._pending = None
                self._delivered = False
                self._acknowledged = True
                self.on_step_acknowledged()
            self._condition.notify_all()

    def next_action(self, timeout=None):
        """The pending action, or None when none is ready within ``timeout`` seconds (the caller answers "wait")."""
        with self._condition:
            ready = self._condition.wait_for(lambda:(self._pending is not None and not self._delivered) or self._cancelled
                                             or self._error is not None, timeout=timeout)
            if self._error is not None: raise RuntimeError('Policy worker failed') from self._error
            if self._cancelled: raise RuntimeError('Episode ended; reset before inference')
            if not ready:
                return None
            if self._delivered: raise RuntimeError('A fresh update_obs is required after each action')
            self._delivered = True
            self.actions_sent += 1
            return {k:v.copy() for k,v in self._pending.items()}

    def hold_action(self):
        q, g = self.legal_joints(), self.gripper_commands()
        action = {}
        for a in self.arms:
            action[f'{a}_arm_joint_state'] = np.asarray(q[a], dtype=np.float32).copy()
            action[f'{a}_ee_joint_state'] = np.array([g[a]], dtype=np.float32)
        return action

    def cancel(self):
        with self._condition:
            self._cancelled = True
            self._condition.notify_all()

    def close(self):
        self.cancel()
        self._robot_geometry.cache_clear()
        # Break LazyPlanner -> Backend cycles so GPU planners are released on reset.
        for planner in self.planners.values():
            planner.backend = None
            planner.instance = None
        self.planners.clear()

    def fail(self, error):
        with self._condition:
            self._error = error
            self._condition.notify_all()


class LazyPlanner:
    def __init__(self, backend, arm):
        self.backend, self.arm, self.instance = backend,arm,None
        self.frame_bias = np.zeros(3)
        self.cached_origin_z = None

    def __getattr__(self, name):
        if self.instance is None:
            from .curobo_planner import CuroboPlanner
            b = self.backend
            model = getattr(b, 'arm_model', None)
            origin_z = float(b.robots[self.arm].entity_origin_pose[2])
            self.instance = CuroboPlanner(robot_origin_pose=[0,0,0,1,0,0,0],
                active_joints_name=list(b.joint_limits[self.arm].names),
                all_joints=list(b.joint_limits[self.arm].names), dt=b.control_dt,
                yml_path=str(model.curobo_yml if model is not None else Path(__file__).with_name('calibration')/'curobo.yml'),
                # CuRobo expects the top surface in the arm's base frame.
                table_height=b.body.table_surface_z-origin_z,
                urdf_path=str(model.urdf) if model is not None else None,
                obstacles=b.planner_obstacles(self.arm) if getattr(b, 'fixed_obstacles', ()) else None)
            self.cached_origin_z = origin_z
            q_ref = b.joint_limits[self.arm].project_measured(b.joints()[self.arm])
            p,r = b.fk(self.arm, q_ref)
            reference = b.reference_fk(self.arm, q_ref)
            if np.linalg.norm(p-reference[0])>.0005 or angle(r,reference[1])>.002:
                raise RuntimeError('Bundled URDF/CuRobo FK mismatch')
        return getattr(self.instance,name)
