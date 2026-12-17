# Geometry quick reference (this platform: one Franka Panda arm with a PandaGripper)

Use this file for units, common calculations and fixed robot dimensions.
Full helper contracts are in `geometry_interfaces.md`; reference measurements are
in `geometry_evidence.md`. Read only the file needed for the current decision.

The helpers use supplied observations and caller-selected pixels or points. They do
not locate targets or check completion. Robot pose accuracy does not establish target
pose or contact-point accuracy.

### Inputs, outputs and units

`np`, `Image`, `plt`, `obs` and `geom` are preloaded. Use `print()` to return values.
World positions/displacements are finite numeric three-vectors in metres; lists and
NumPy arrays are accepted. Pixel coordinates are `(u,v)=(x,y)` in the image, with
origin at the upper left (`256x256`). NumPy indexing is `[y,x]`. Rotation vectors use radians.
Camera names: `cam_head`, `cam_right_wrist`.

### Common calculations

Use `obs.state()` for full-precision robot state and calibration. Build a pose target
with `geom.target_from_state(obs.state()['state']['right'])`, then use
`geom.translate_points` or `geom.rotate_points`; preserve the physical finger order.
Use `geom.grasp_reference_for` to place the intended finger region at a working point.

For image geometry, use `geom.camera_ray`, `geom.project_camera` and `geom.locate`.
Because workspace tabletop heights vary across domains (`~0.00` m, `~0.43` m or `~0.90` m),
triangulate features across `cam_head` and `cam_right_wrist` (or across two wrist views)
and verify reprojection in both images before passing a plane `z` to `geom.plane_pixel_scale`.

## Fixed geometry and its source

The robot is a 7-DoF Franka Emika Panda arm with Franka's parallel-jaw `PandaGripper`.
All dimensions below were measured from the robot's own kinematic and collision model.

### Reference frames and dimensions

The reported hand frame (`panda_hand_link`) has axes `(+X tool, +Y jaw, +Z camera-side)`;
`p0` (`leftfinger`) sits on its `-Y` side and `p1` (`rightfinger`) on its `+Y` side.
The grasp reference (`grip_site`) is hand-local `[0.0970, 0, 0]` m.

| Finger-region midpoint | Offset from grasp reference in metres |
| --- | --- |
| Front tip | `[0.0093, 0, 0]` |
| Grasp reference (`grip_site`) | `[0, 0, 0]` |
| Distal pad centre | `[-0.0036, 0, 0]` |

| Additional dimension | Value |
| --- | --- |
| Pad length along tool axis / width across it | 16 / 16 mm |
| Pad inner faces apart, open | 79.0 mm (`0.040` m slide per finger) |
| Fingertips' advance along tool axis when closing | 0.0 mm (linear rail) |
| Finger outer thickness, jaw direction | ~22 mm |
| Palm housing behind fingers: tool span / jaw width / thickness | 92 / 208 / 63 mm |
| Clearance from grasp reference back to palm housing face | ~31 mm |

### Opening, possession and workspace planes

The gripper only opens (`79.0` mm) or closes until it clamps (`width` commands are refused).
Measured gap and possession come directly from the finger slide position sensor:
a closed hand reads `holding` at `>= 9.0` mm gap and `empty` at `<= 6.0` mm gap
(an empty close settles near `1.7` mm steady-state, or `~4.8` mm over the final 3 closing steps).

`geom.TABLE_Z` is `-0.02` m (floor safety bound); measure the scene's actual tabletop
or fixture plane in 3D before low vertical approaches.
