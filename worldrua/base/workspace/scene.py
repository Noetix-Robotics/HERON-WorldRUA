"""The scene as you have measured it: the things a move must not bump, and the things in the hands.

The motion layer knows the robot and the table. It knows of the things on the table only what is registered
here, from your own measurements in the images::

    scene.add(name, center, size, yaw_deg=0, shape='box')
        Register a thing, or replace the one of that name. ``center`` is the middle of its volume in world metres.
        ``size`` is its full extent along its own x, its own y and the vertical; ``yaw_deg`` turns its x from the
        world x about the vertical. ``shape='cylinder'`` takes size [diameter, diameter, height].
    scene.remove(name)        the thing is gone from the table (taken away, or it was a mistake)
    scene.things()            {name: {...}} of what is registered
    scene.hold(arm, size, offset=(0, 0, 0), name=None)
        The thing now in that hand, as a box in the hand's frame: ``size`` is its full extent along (tool axis,
        jaw axis, their cross product), ``offset`` its centre from the grasp point in the same axes. With ``name``
        of a registered thing, that thing leaves the table list: it now moves with the hand.
    scene.release(arm, name=None)
        The hand has let go. Its thing is registered again where the hand is now, as the upright box that encloses
        it, under ``name`` (default: the name it was held under).
    scene.drop(arm)           forget the thing in that hand without registering it anywhere
    scene.held()              {'left': {...} or None, 'right': {...} or None}

Every action group is then checked against the list: a moving arm and the thing it holds must keep a few
millimetres from every registered thing that the group does not name in its ``touch`` list. A refused group names
the thing, the part of the arm and the point. Registered sizes are your estimates: give a thing its true outline,
a little generous, and move it in the list when it moves on the table.
"""
import heapq
import json
import math
import os
from pathlib import Path

import numpy as np

import observation_io as _obs

_FILE = Path.cwd() / "scene" / "scene.json"
_ARMS = ("left", "right")


def _load():
    try:
        data = json.loads(_FILE.read_text())
    except (OSError, ValueError):
        data = {}
    return {"obstacles": list(data.get("obstacles") or []),
            "held": {arm: (data.get("held") or {}).get(arm) for arm in _ARMS}}


def _save(data):
    _FILE.parent.mkdir(exist_ok=True)
    scratch = _FILE.with_suffix(".tmp")
    scratch.write_text(json.dumps(data))
    os.replace(scratch, _FILE)
    return data


def _triple(value, what):
    out = [float(v) for v in np.asarray(value, float).reshape(-1)]
    if len(out) != 3 or not all(np.isfinite(out)):
        raise ValueError(f"{what}: three finite numbers are required")
    return out


def _arm(arm):
    if arm not in _ARMS:
        raise ValueError("arm is 'left' or 'right'")
    return arm


def add(name, center, size, yaw_deg=0.0, shape="box"):
    """Register a thing on the table, or replace the one of that name. Returns its entry."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name: a short name is required")
    if shape not in ("box", "cylinder"):
        raise ValueError("shape is 'box' or 'cylinder'")
    size = _triple(size, "size")
    if min(size) <= 0:
        raise ValueError("size: full extents in metres, all positive")
    entry = {"name": name.strip(), "center": _triple(center, "center"), "size": size, "yaw_deg": float(yaw_deg),
             "shape": shape}
    data = _load()
    data["obstacles"] = [item for item in data["obstacles"] if item.get("name") != entry["name"]] + [entry]
    _save(data)
    return entry


def remove(name):
    """Take a thing off the list. Returns whether it was there."""
    data = _load()
    kept = [item for item in data["obstacles"] if item.get("name") != name]
    found = len(kept) != len(data["obstacles"])
    data["obstacles"] = kept
    _save(data)
    return found


def clear():
    """Forget every registered thing and both held things."""
    _save({"obstacles": [], "held": {arm: None for arm in _ARMS}})


def things():
    return {item["name"]: item for item in _load()["obstacles"]}


def held():
    return _load()["held"]


def hold(arm, size, offset=(0.0, 0.0, 0.0), name=None):
    """Declare the thing now in a hand (a box in the hand's frame). Returns its entry."""
    size = _triple(size, "size")
    if min(size) <= 0:
        raise ValueError("size: full extents in metres, all positive")
    data = _load()
    entry = {"name": None if name is None else str(name).strip(), "size": size, "offset": _triple(offset, "offset")}
    data["held"][_arm(arm)] = entry
    if entry["name"]:
        data["obstacles"] = [item for item in data["obstacles"] if item.get("name") != entry["name"]]
    _save(data)
    return entry


def drop(arm):
    """Forget the thing in a hand without registering it anywhere."""
    data = _load()
    data["held"][_arm(arm)] = None
    _save(data)


def release(arm, name=None):
    """The hand has let go: register its thing where the hand is now, as the upright box that encloses it."""
    data = _load()
    item = data["held"].get(_arm(arm))
    if item is None:
        return None
    state = _obs.state()["state"][arm]
    tool, jaw = np.asarray(state["tool_axis"], float), np.asarray(state["jaw_axis"], float)
    rotation = np.stack([tool, jaw, np.cross(tool, jaw)], axis=1)
    half = np.asarray(item["size"], float) / 2
    corners = np.array([[i, j, k] for i in (-1.0, 1.0) for j in (-1.0, 1.0) for k in (-1.0, 1.0)]) * half
    world = np.asarray(state["grasp_point"], float) + (np.asarray(item["offset"], float) + corners) @ rotation.T
    low, high = world.min(axis=0), world.max(axis=0)
    data["held"][arm] = None
    label = (name or item.get("name") or f"released by {arm}").strip()
    entry = {"name": label, "center": ((low + high) / 2).tolist(), "size": np.maximum(high - low, 0.004).tolist(),
             "yaw_deg": 0.0, "shape": "box"}
    data["obstacles"] = [other for other in data["obstacles"] if other.get("name") != label] + [entry]
    _save(data)
    return entry


_PERIM17 = np.array([
    [-1.0, -1.0], [-0.5, -1.0], [0.0, -1.0], [0.5, -1.0], [1.0, -1.0],
    [1.0, -0.5], [1.0, 0.0], [1.0, 0.5], [1.0, 1.0],
    [0.5, 1.0], [0.0, 1.0], [-0.5, 1.0], [-1.0, 1.0],
    [-1.0, 0.5], [-1.0, 0.0], [-1.0, -0.5], [0.0, 0.0],
], dtype=float)


def _box2d_sdf(points_xy: np.ndarray, center_xy: np.ndarray, half_xy: np.ndarray, rot_xy: np.ndarray) -> np.ndarray:
    local = (points_xy - center_xy) @ rot_xy
    q = np.abs(local) - half_xy
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    return outside + np.minimum(np.max(q, axis=1), 0.0)


def _item_sdf_points(points_xy: np.ndarray, item: dict) -> np.ndarray:
    cb = np.asarray(item["center"], float)[:2]
    if item.get("shape", "box") == "cylinder":
        return np.linalg.norm(points_xy - cb, axis=1) - 0.5 * float(item["size"][0])
    hb = 0.5 * np.asarray(item["size"], float)[:2]
    yb = math.radians(float(item.get("yaw_deg", 0.0)))
    r_b = np.array([[math.cos(yb), -math.sin(yb)], [math.sin(yb), math.cos(yb)]], dtype=float)
    return _box2d_sdf(points_xy, cb, hb, r_b)


def _base_item_clearance(xy: np.ndarray, yaw_rad: float, xr, yr, item: dict) -> float:
    fx0, fx1 = float(xr[0]), float(xr[1])
    fy0, fy1 = float(yr[0]), float(yr[1])
    ca, sa = math.cos(yaw_rad), math.sin(yaw_rad)
    r_a = np.array([[ca, -sa], [sa, ca]], dtype=float)
    ha = np.array([0.5 * (fx1 - fx0), 0.5 * (fy1 - fy0)], dtype=float)
    center_a = xy + r_a @ np.array([0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)])
    cb = np.asarray(item["center"], float)[:2]
    if item.get("shape", "box") == "cylinder":
        return float(_box2d_sdf(cb.reshape(1, 2), center_a, ha, r_a)[0] - 0.5 * float(item["size"][0]))
    hb = 0.5 * np.asarray(item["size"], float)[:2]
    yb = math.radians(float(item.get("yaw_deg", 0.0)))
    r_b = np.array([[math.cos(yb), -math.sin(yb)], [math.sin(yb), math.cos(yb)]], dtype=float)
    pts_a = center_a + (_PERIM17 * ha) @ r_a.T
    pts_b = cb + (_PERIM17 * hb) @ r_b.T
    return float(min(np.min(_box2d_sdf(pts_a, cb, hb, r_b)), np.min(_box2d_sdf(pts_b, center_a, ha, r_a))))


def _path_ok(start_xy: np.ndarray, start_yaw: float, waypoints: list[np.ndarray], goal_xy: np.ndarray,
             goal_yaw: float, xr, yr, items: list[dict], start_clearances: dict[str, float], margin_m: float) -> bool:
    if not items:
        return True
    wrap = lambda a: (a + math.pi) % (2.0 * math.pi) - math.pi
    dyaw = wrap(goal_yaw - start_yaw)
    knots = [start_xy, *waypoints, goal_xy]
    seg_lens = [float(np.linalg.norm(knots[i + 1] - knots[i])) for i in range(len(knots) - 1)]
    total_dist = sum(seg_lens)
    samples = []
    if total_dist <= 0.45:
        if total_dist > 1e-6:
            n = max(1, math.ceil(total_dist / 0.04))
            for k in range(1, n + 1):
                samples.append((start_xy + (k / n) * (goal_xy - start_xy), start_yaw))
        if abs(dyaw) > 1e-4:
            ny = max(1, math.ceil(abs(dyaw) / math.radians(6.0)))
            for k in range(1, ny + 1):
                samples.append((goal_xy, start_yaw + (k / ny) * dyaw))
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
                    yaw_s = start_yaw
                elif rem <= 0.38:
                    if not yaw_aligned:
                        cur_y = start_yaw + float(np.clip((d_now - 0.20) / turn_span, 0.0, 1.0)) * dyaw
                        rem_y = wrap(goal_yaw - cur_y)
                        ny = max(1, math.ceil(abs(rem_y) / math.radians(6.0)))
                        for j in range(1, ny + 1):
                            samples.append((pt, cur_y + (j / ny) * rem_y))
                        yaw_aligned = True
                    yaw_s = goal_yaw
                else:
                    frac = float(np.clip((d_now - 0.20) / turn_span, 0.0, 1.0))
                    yaw_s = start_yaw + frac * dyaw
                    if frac >= 1.0 - 1e-6:
                        yaw_aligned = True
                samples.append((pt, yaw_s))
            traveled += slen

    for xy_s, yaw_s in samples:
        for item in items:
            sd = start_clearances[item["name"]]
            req = margin_m if sd >= margin_m else min(0.02, sd - 0.004)
            if _base_item_clearance(xy_s, yaw_s, xr, yr, item) < req:
                return False
    return True


def route_base(target, target_yaw_deg=None, *, clearance_m=0.04, ignore=()):
    """Plan a collision-free mobile-base command ``{'target_xy_m', 'target_yaw_deg'[, 'waypoints_xy_m']}`` around ``scene``.

    Uses only floor-overlapping 3D primitives registered in ``scene`` (``bottom_z < 0.38 m``; elevated shelves or
    wall cabinets are automatically ignored so the base may dock beneath them). ``target`` may be a dict from
    ``geom.dock_pose(...)`` or ``[x, y]``.
    """
    state_all = _obs.state().get("state") or {}
    base_state = state_all.get("base")
    if not isinstance(base_state, dict):
        raise RuntimeError("this platform has no mobile base in obs.state()['state']['base']")

    if isinstance(target, dict) and "target_xy_m" in target:
        goal_xy = np.asarray(target["target_xy_m"], float).reshape(-1)[:2].copy()
        if target_yaw_deg is None:
            target_yaw_deg = target.get("target_yaw_deg", base_state["yaw_deg"])
    else:
        arr = np.asarray(target, float).reshape(-1)
        if arr.size not in (2, 3) or not np.isfinite(arr[:2]).all():
            raise ValueError("target must be [x, y], [x, y, z], or a geom.dock_pose dict")
        goal_xy = arr[:2].copy()
        if target_yaw_deg is None:
            target_yaw_deg = base_state["yaw_deg"]

    goal_yaw_deg = float(target_yaw_deg)
    if not math.isfinite(goal_yaw_deg):
        raise ValueError("target_yaw_deg must be finite")
    margin = float(clearance_m)
    if not 0.01 <= margin <= 0.50:
        raise ValueError("clearance_m must lie in [0.01, 0.50] m")

    start_xy = np.asarray(base_state["position_xy_m"], float)[:2].copy()
    start_yaw = math.radians(float(base_state["yaw_deg"]))
    goal_yaw = math.radians(goal_yaw_deg)
    fp = base_state.get("footprint_local_xy_m") or {}
    xr = fp.get("x_range_m") or [-0.55, 0.15]
    yr = fp.get("y_range_m") or [-0.25, 0.25]
    h_base = 0.38
    skip = set(ignore or ())

    floor_items = []
    for item in _load()["obstacles"]:
        if item["name"] in skip:
            continue
        cz, sz = float(item["center"][2]), float(item["size"][2])
        if (cz - 0.5 * sz) < h_base and (cz + 0.5 * sz) > 0.02:
            floor_items.append(item)

    out_direct = {"target_xy_m": [float(goal_xy[0]), float(goal_xy[1])], "target_yaw_deg": goal_yaw_deg}
    if not floor_items:
        return out_direct

    start_clear = {it["name"]: _base_item_clearance(start_xy, start_yaw, xr, yr, it) for it in floor_items}
    for it in floor_items:
        d_goal = _base_item_clearance(goal_xy, goal_yaw, xr, yr, it)
        if d_goal < 0.02:
            raise ValueError(
                f"target pose xy={np.round(goal_xy, 3).tolist()} yaw={goal_yaw_deg:.1f} deg overlaps floor obstacle "
                f"{it['name']!r} (clearance {d_goal*1000:.0f} mm < 20 mm): increase standoff_m or pass ignore=({it['name']!r},)"
            )

    if _path_ok(start_xy, start_yaw, [], goal_xy, goal_yaw, xr, yr, floor_items, start_clear, margin):
        return out_direct

    # Stage departure & pre-dock anchors outside counter swing radius, then run 8-connected A* over free floor.
    r_max = math.hypot(max(abs(float(xr[0])), abs(float(xr[1]))), max(abs(float(yr[0])), abs(float(yr[1]))))
    r_min = min(max(abs(float(xr[0])), abs(float(xr[1]))), max(abs(float(yr[0])), abs(float(yr[1])))) + 0.06
    fwd_start = np.array([math.cos(start_yaw), math.sin(start_yaw)])
    fwd_goal = np.array([math.cos(goal_yaw), math.sin(goal_yaw)])

    p_dep = start_xy.copy()
    for step_back in (0.42, 0.30, 0.20):
        cand = start_xy - step_back * fwd_start
        if all(_base_item_clearance(cand, start_yaw, xr, yr, it) >= min(margin, start_clear[it["name"]]) for it in floor_items):
            p_dep = cand
            break

    p_pre = goal_xy.copy()
    for step_out in (0.42, 0.30, 0.20):
        cand = goal_xy - step_out * fwd_goal
        if all(_base_item_clearance(cand, goal_yaw, xr, yr, it) >= margin for it in floor_items):
            p_pre = cand
            break

    coords = [start_xy, goal_xy, p_dep, p_pre]
    for it in floor_items:
        c = np.asarray(it["center"], float)[:2]
        s = np.asarray(it["size"], float)[:2]
        pad = float(np.linalg.norm(s)) * 0.5 + r_max + 0.8
        coords.extend([c - pad, c + pad])
    all_xy = np.vstack(coords)
    lo = np.min(all_xy, axis=0) - 1.2
    hi = np.max(all_xy, axis=0) + 1.2
    res = 0.06
    nx = max(8, int(math.ceil((hi[0] - lo[0]) / res)))
    ny = max(8, int(math.ceil((hi[1] - lo[1]) / res)))
    xs = lo[0] + np.arange(nx) * res
    ys = lo[1] + np.arange(ny) * res
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    grid_pts = np.column_stack([gx.ravel(), gy.ravel()])
    min_sdf = np.full(len(grid_pts), np.inf, dtype=float)
    for it in floor_items:
        min_sdf = np.minimum(min_sdf, _item_sdf_points(grid_pts, it))
    sdf_grid = min_sdf.reshape(nx, ny)

    def to_idx(pt):
        return (
            int(np.clip(round((pt[0] - lo[0]) / res), 0, nx - 1)),
            int(np.clip(round((pt[1] - lo[1]) / res), 0, ny - 1)),
        )

    def astar(radius: float):
        free = sdf_grid >= radius
        s_idx, g_idx = to_idx(p_dep), to_idx(p_pre)
        free[s_idx] = True
        free[g_idx] = True
        neighbors = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                     (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]
        g_cost = {s_idx: 0.0}
        parent: dict[tuple[int, int], tuple[int, int]] = {}
        pq = [(math.hypot(g_idx[0] - s_idx[0], g_idx[1] - s_idx[1]), 0.0, s_idx)]
        while pq:
            _, cost_u, u = heapq.heappop(pq)
            if u == g_idx:
                chain = [u]
                while chain[-1] in parent:
                    chain.append(parent[chain[-1]])
                chain.reverse()
                return [np.array([xs[i], ys[j]], dtype=float) for i, j in chain]
            if cost_u > g_cost.get(u, np.inf) + 1e-9:
                continue
            ux, uy = u
            for dx, dy, w_step in neighbors:
                vx, vy = ux + dx, uy + dy
                if not (0 <= vx < nx and 0 <= vy < ny) or not free[vx, vy]:
                    continue
                # Slight penalty near walls encourages centered corridor paths.
                wall_pen = 0.15 * max(0.0, (radius + 0.30) - float(sdf_grid[vx, vy]))
                nc = cost_u + w_step + wall_pen
                v = (vx, vy)
                if nc + 1e-9 < g_cost.get(v, np.inf):
                    g_cost[v] = nc
                    parent[v] = u
                    h_est = math.hypot(g_idx[0] - vx, g_idx[1] - vy)
                    heapq.heappush(pq, (nc + h_est, nc, v))
        return None

    raw_mid = None
    for rad in (r_max + margin, r_max + 0.02, 0.42 + margin, r_min + margin):
        raw_mid = astar(rad)
        if raw_mid is not None:
            break
    if raw_mid is None:
        raise ValueError("no collision-free floor corridor found around registered scene obstacles")

    raw_knots = [start_xy]
    for pt in [p_dep, *raw_mid, p_pre, goal_xy]:
        if float(np.linalg.norm(pt - raw_knots[-1])) > 0.03:
            raw_knots.append(pt)

    # String-pull intermediate knots while preserving exact oriented base clearance along the full path.
    simplified = [raw_knots[0]]
    idx = 0
    while idx < len(raw_knots) - 1:
        chosen = idx + 1
        for cand in range(len(raw_knots) - 1, idx + 1, -1):
            trial_wps = [*simplified[1:], *([raw_knots[cand]] if cand < len(raw_knots) - 1 else [])]
            rem_wps = raw_knots[cand + 1:-1]
            if _path_ok(start_xy, start_yaw, trial_wps + rem_wps, goal_xy, goal_yaw,
                        xr, yr, floor_items, start_clear, 0.02):
                chosen = cand
                break
        simplified.append(raw_knots[chosen])
        idx = chosen

    interior = simplified[1:-1]
    if len(interior) > 6:
        pick = np.linspace(0, len(interior) - 1, 6).round().astype(int)
        interior = [interior[i] for i in pick]
    if not interior:
        return out_direct
    return {
        "target_xy_m": [float(goal_xy[0]), float(goal_xy[1])],
        "target_yaw_deg": goal_yaw_deg,
        "waypoints_xy_m": [[round(float(w[0]), 4), round(float(w[1]), 4)] for w in interior],
    }
