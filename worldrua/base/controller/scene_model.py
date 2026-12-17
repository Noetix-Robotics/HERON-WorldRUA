"""Obstacles the planner registered from its own measurements, and the robot's clearance from them.

Nothing here comes from the simulator. An obstacle is a box, or an upright cylinder, with a name, a centre, full
extents and a yaw about the vertical, as the planner measured it in the images. A held thing is a box fixed in
the hand's frame (tool axis, jaw axis, their cross product), declared by the planner when it has grasped it.
The motion layer keeps the arm's collision spheres and the held thing away from every obstacle a move does not
name in ``touch``; the planner keeps the list true.
"""
from __future__ import annotations

import math

import numpy as np

ARMS = ('left', 'right')
MAX_OBSTACLES = 80
MAX_NAME = 40
#: The clearance a move keeps from a registered obstacle (m), and how much closer than its start a move may come
#: when the arm already stands inside that margin (it has just released the thing, or holds its neighbour).
SCENE_CLEARANCE_M = .003
SCENE_ESCAPE_SLACK_M = .0005
#: Floor-level clearance (m) kept by a mobile base's footprint from obstacles overlapping its vertical band.
BASE_CLEARANCE_M = .020
BASE_ESCAPE_SLACK_M = .005
SHAPES = ('box', 'cylinder')
_PERIM17 = np.array([
    [-1., -1.], [-0.5, -1.], [0., -1.], [0.5, -1.], [1., -1.],
    [1., -0.5], [1., 0.], [1., 0.5], [1., 1.],
    [0.5, 1.], [0., 1.], [-0.5, 1.], [-1., 1.],
    [-1., 0.5], [-1., 0.], [-1., -0.5], [0., 0.],
], dtype=float)


class SceneError(ValueError):
    pass


def _number(value, low, high, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise SceneError(f'{name}: a finite number in [{low}, {high}] is required')
    return float(value)


def _triple(value, low, high, name):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise SceneError(f'{name}: three numbers are required')
    return [_number(v, low, high, name) for v in value]


def _name(value, where):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= MAX_NAME:
        raise SceneError(f'{where}: a name of 1 to {MAX_NAME} characters is required')
    return value.strip()


def obstacle(name, center, size, yaw_deg=0., shape='box') -> dict:
    """One obstacle, checked: a box (``size`` = full extents along its own x, y and the vertical) or an upright
    cylinder (``size`` = [diameter, diameter, height]); ``center`` is the middle of its volume, world metres."""
    if shape not in SHAPES:
        raise SceneError(f'shape: one of {", ".join(SHAPES)}')
    return {'name': _name(name, 'obstacle'), 'center': _triple(center, -25., 25., 'center'),
            'size': _triple(size, .002, 12.0, 'size'), 'yaw_deg': _number(yaw_deg, -360., 360., 'yaw_deg'),
            'shape': shape}


def held(size, offset=(0., 0., 0.), name=None) -> dict:
    """The thing in a hand: a box in the hand's frame. ``size`` = full extents along (tool axis, jaw axis, their
    cross product), ``offset`` = its centre from the grasp point in the same axes (metres)."""
    return {'name': None if name is None else _name(name, 'held thing'),
            'size': _triple(size, .002, 1., 'held size'), 'offset': _triple(offset, -1., 1., 'held offset')}


def validate_scene(scene) -> dict:
    """``{'obstacles': [...], 'held': {'left': ..., 'right': ...}}``, checked and normalized. None gives the empty scene."""
    if scene is None:
        return {'obstacles': [], 'held': {a: None for a in ARMS}}
    if not isinstance(scene, dict) or set(scene) - {'obstacles', 'held'}:
        raise SceneError('scene: an object with obstacles and held is required')
    items = scene.get('obstacles') or []
    if not isinstance(items, list) or len(items) > MAX_OBSTACLES:
        raise SceneError(f'scene.obstacles: a list of at most {MAX_OBSTACLES} obstacles is required')
    out, seen = [], set()
    for item in items:
        if not isinstance(item, dict) or set(item) - {'name', 'center', 'size', 'yaw_deg', 'shape'}:
            raise SceneError('scene.obstacles: each obstacle has name, center, size and optionally yaw_deg and shape')
        entry = obstacle(item.get('name'), item.get('center'), item.get('size'), item.get('yaw_deg', 0.),
                         item.get('shape', 'box'))
        if entry['name'] in seen:
            raise SceneError(f'scene.obstacles: the name {entry["name"]!r} is used twice')
        seen.add(entry['name'])
        out.append(entry)
    holds = scene.get('held') or {}
    if not isinstance(holds, dict) or set(holds) - set(ARMS):
        raise SceneError('scene.held: an object with left and right is required')
    kept = {}
    for arm in ARMS:
        item = holds.get(arm)
        if item is None:
            kept[arm] = None
            continue
        if not isinstance(item, dict) or set(item) - {'name', 'size', 'offset'}:
            raise SceneError(f'scene.held.{arm}: size, and optionally offset and name')
        kept[arm] = held(item.get('size'), item.get('offset', (0., 0., 0.)), item.get('name'))
    return {'obstacles': out, 'held': kept}


def distances(points, radii, item) -> np.ndarray:
    """Signed distance of each sphere (centre ``points``, ``radii``) from one obstacle: negative inside it."""
    points = np.asarray(points, float).reshape(-1, 3)
    radii = np.broadcast_to(np.asarray(radii, float), (len(points),))
    yaw = math.radians(item['yaw_deg'])
    c, s = math.cos(yaw), math.sin(yaw)
    local = points - np.asarray(item['center'], float)
    local = np.stack([c * local[:, 0] + s * local[:, 1], -s * local[:, 0] + c * local[:, 1], local[:, 2]], axis=1)
    half = np.asarray(item['size'], float) / 2
    if item['shape'] == 'cylinder':
        radial = np.linalg.norm(local[:, :2], axis=1) - half[0]
        axial = abs(local[:, 2]) - half[2]
        outside = np.hypot(np.maximum(radial, 0.), np.maximum(axial, 0.))
        return outside + np.minimum(np.maximum(radial, axial), 0.) - radii
    q = abs(local) - half
    outside = np.linalg.norm(np.maximum(q, 0.), axis=1)
    return outside + np.minimum(q.max(axis=1), 0.) - radii


def held_points(pose, item) -> np.ndarray:
    """Points over a held box in world coordinates (corners, edge and face middles, centre), for the hand pose
    ``pose`` = (grasp point, rotation whose columns are tool axis, jaw axis and their cross product)."""
    p, r = pose
    half = np.asarray(item['size'], float) / 2
    grid = np.array([[i, j, k] for i in (-1., 0., 1.) for j in (-1., 0., 1.) for k in (-1., 0., 1.)])
    local = np.asarray(item['offset'], float) + grid * half
    return np.asarray(p, float) + local @ np.asarray(r, float).T


def required_clearance(start: float) -> float:
    """What a move must keep from an obstacle, given the clearance it starts with: the full margin, or, when it
    starts inside the margin (the hand has just let the thing go), no closer than it started."""
    start = float(start)
    return SCENE_CLEARANCE_M if start >= SCENE_CLEARANCE_M else start - SCENE_ESCAPE_SLACK_M


def nearest(points, radii, names, item):
    """The closest sphere to one obstacle: (distance, the sphere's name, its centre)."""
    d = distances(points, radii, item)
    i = int(np.argmin(d))
    return float(d[i]), names[i], np.asarray(points, float).reshape(-1, 3)[i]


def _box2d_sdf(points_xy: np.ndarray, center_xy: np.ndarray, half_xy: np.ndarray, rot_xy: np.ndarray) -> np.ndarray:
    local = (points_xy - center_xy) @ rot_xy
    q = np.abs(local) - half_xy
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    return outside + np.minimum(np.max(q, axis=1), 0.0)


def base_required_clearance(start: float) -> float:
    start = float(start)
    return BASE_CLEARANCE_M if start >= BASE_CLEARANCE_M else start - BASE_ESCAPE_SLACK_M


def base_clearance(xy, yaw_rad: float, x_range_m, y_range_m, height_m: float, item: dict) -> tuple[float, np.ndarray]:
    """3D height-stratified signed XY clearance (m) between an oriented mobile-base box and one ``scene`` obstacle.

    Obstacles whose vertical range ``[cz - sz/2, cz + sz/2]`` does not overlap ``[0.02, height_m]`` (such as upper
    wall cabinets or objects resting atop elevated counters) return ``+inf`` so the base may park underneath them.
    """
    cz, sz = float(item['center'][2]), float(item['size'][2])
    z_bot, z_top = cz - 0.5 * sz, cz + 0.5 * sz
    h_top = float(height_m)
    if z_bot >= h_top or z_top <= 0.02:
        pxy = np.asarray(xy, float).reshape(-1)[:2]
        return float('inf'), np.array([float(pxy[0]), float(pxy[1]), 0.5 * h_top])

    fx0, fx1 = float(x_range_m[0]), float(x_range_m[1])
    fy0, fy1 = float(y_range_m[0]), float(y_range_m[1])
    ca, sa = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
    r_a = np.array([[ca, -sa], [sa, ca]], dtype=float)
    ha = np.array([0.5 * (fx1 - fx0), 0.5 * (fy1 - fy0)], dtype=float)
    center_a = np.asarray(xy, float).reshape(-1)[:2] + r_a @ np.array([0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)])
    z_contact = 0.5 * (max(0.02, z_bot) + min(h_top, z_top))

    cb = np.asarray(item['center'], float)[:2]
    if item['shape'] == 'cylinder':
        rb = 0.5 * float(item['size'][0])
        d = float(_box2d_sdf(cb.reshape(1, 2), center_a, ha, r_a)[0] - rb)
        local_c = np.clip((cb - center_a) @ r_a, -ha, ha)
        pt2 = center_a + r_a @ local_c
        return d, np.array([float(pt2[0]), float(pt2[1]), z_contact])

    hb = 0.5 * np.asarray(item['size'], float)[:2]
    yb = math.radians(float(item['yaw_deg']))
    cb_cos, cb_sin = math.cos(yb), math.sin(yb)
    r_b = np.array([[cb_cos, -cb_sin], [cb_sin, cb_cos]], dtype=float)

    pts_a = center_a + (_PERIM17 * ha) @ r_a.T
    pts_b = cb + (_PERIM17 * hb) @ r_b.T
    da = _box2d_sdf(pts_a, cb, hb, r_b)
    db = _box2d_sdf(pts_b, center_a, ha, r_a)
    ia, ib = int(np.argmin(da)), int(np.argmin(db))
    if float(da[ia]) <= float(db[ib]):
        return float(da[ia]), np.array([float(pts_a[ia, 0]), float(pts_a[ia, 1]), z_contact])
    return float(db[ib]), np.array([float(pts_b[ib, 0]), float(pts_b[ib, 1]), z_contact])
