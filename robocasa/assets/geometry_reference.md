# Geometry quick reference (this platform: mobile Franka Panda with wheeled base, vertical torso and PandaGripper)

Use this file for units, common calculations and fixed robot dimensions.
Full helper contracts are in `geometry_interfaces.md`; reference measurements are
in `geometry_evidence.md`. Read only the file needed for the current decision.

The helpers use supplied observations and caller-selected pixels or points. They do
not locate targets or check completion. Robot pose accuracy does not establish target
pose or contact-point accuracy.

### Inputs, outputs and units

`np`, `Image`, `plt`, `obs`, `geom`, `look`, `scene` and `robot` are preloaded. Use `print()` to return values.
World positions/displacements are finite numeric three-vectors in metres; lists and
NumPy arrays are accepted. Pixel coordinates are `(u,v)=(x,y)` in the image, with
origin at the upper left (`512x512`). NumPy indexing is `[y,x]`. Rotation vectors use radians.
Camera names: `cam_head` (left over-shoulder), `cam_front` (right over-shoulder),
`cam_right_wrist` (wrist camera).

### Common calculations (3D arm targets & mobile-base docking)

Use `obs.state()` for full-precision robot state (`state.right` and `state.base`) and calibration.
Build an arm target with `geom.target_from_state(obs.state()['state']['right'])` or `geom.pose_target(...)`,
then use `geom.translate_points`, `geom.rotate_points`, or `geom.revolve_targets(arm_or_target, axis_point, axis_direction, angle_deg, steps=3)`
(which generates `SE(3)` circular-arc waypoint targets around a measured 3D revolute axis line so radial chord sagitta stays small); preserve the physical finger order.
Use `geom.grasp_reference_for` to place the intended finger region at a working point.

Because `cam_head` and `cam_front` form a `0.70` m baseline calibrated stereo pair that rides
with the mobile base and vertical torso, any feature visible in both views can be triangulated
immediately via `geom.locate`:
```python
# Register visible floor counters / islands in the unified 3D scene map (room coordinates up to +-25 m):
# scene.add('peninsula', [1.5, -4.4, 0.46], [2.0, 0.80, 0.92])
p_left = geom.locate(['cam_head', [180, 310]], ['cam_front', [120, 308]])
p_right = geom.locate(['cam_head', [340, 312]], ['cam_front', [285, 310]])
dock = geom.dock_pose(p_left, p_right, standoff_m=0.24)
nav = scene.route_base(dock)  # adds collision-free waypoints_xy_m around floor-level scene boxes when needed
keep = {'command': 'keep', 'width_mm': None, 'when': 'before'}
res = robot.execute({'active_arms': 'none', 'left': None, 'right': None,
                     'grippers': {'left': keep, 'right': keep}, 'duration_s': 0.0,
                     'base': nav, 'torso': {'height_m': 0.12}})
```
After `robot.execute(...)`, `obs` and `geom` automatically point to the new post-move observation;
re-triangulate manipulation targets at close range from the docked station before moving the arm.

## Fixed geometry and its source

The arm is a 7-DoF Franka Emika Panda with Franka's parallel-jaw `PandaGripper` mounted on a
vertical torso elevator (`0.00..0.34` m) atop an omnidirectional wheeled base (`state.base` and
`state.right.base_position` report the live world pose).

### Reference frames and dimensions

The reported hand frame (`panda_hand_link`) has axes `(+X tool, +Y jaw, +Z camera-side)`;
`p0` (`leftfinger`) sits on its `-Y` side and `p1` (`rightfinger`) on its `+Y` side.
The grasp reference (`grip_site`) is hand-local `[0.0970, 0, 0]` m.

| Finger-region midpoint | Offset from grasp reference in metres |
| --- | --- |
| Front tip | `[0.0093, 0, 0]` |
| Grasp reference (`grip_site`) | `[0, 0, 0]` |
| Distal pad centre | `[-0.0036, 0, 0]` |

| Robot / base dimension | Value |
| --- | --- |
| Pad length along tool axis / width across it | 16 / 16 mm |
| Pad inner faces apart, open | 79.0 mm (`0.040` m slide per finger) |
| Fingertips' advance along tool axis when closing | 0.0 mm (linear rail) |
| Palm housing behind fingers: tool span / jaw width / thickness | 92 / 208 / 63 mm |
| Arm mount world height `arm_mount_z_m` | `0.700 + torso_height_m` (`0.700..1.040` m) |
| Vertical torso elevation range `torso_range_m` | `[0.00, 0.34]` m |
| Mobile base footprint in base frame (`+X` fwd, `+Y` left) | `x in [-0.55, +0.15]` m, `y in [-0.25, +0.25]` m, height `0.38` m |
| Front / rear corner swing radius around arm mount | `0.29` m (front) / `0.60` m (rear — back out `>= 0.28` m for `90°`, `>= 0.42` m for `180°` turns) |
| Shoulder stereo pair (`cam_head`, `cam_front`) | `0.70` m lateral baseline, `1.05` m above base (`1.05..1.39` m world z with torso) |

### Opening, possession and kitchen surfaces

The gripper only opens (`79.0` mm) or closes until it clamps (`width` commands are refused).
Measured gap and possession come from the finger slide position sensor:
`holding` at `>= 9.0` mm gap when closed, `empty` at `<= 6.0` mm gap (`~1.7` mm steady-state empty stop).

`geom.TABLE_Z` is `0.00` m (floor safety bound); measure actual counter, sink, appliance
and shelf heights in 3D via `geom.locate` and register relevant surfaces in `scene`.
