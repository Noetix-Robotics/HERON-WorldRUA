# Geometry quick reference (this platform: one Franka arm with a Robotiq 2F-85 gripper)

Use this file for units, common calculations and fixed robot dimensions.
Full helper contracts are in `geometry_interfaces.md`; reference measurements are
in `geometry_evidence.md`. Read only the file needed for the current decision.

The helpers use supplied observations and caller-selected pixels or points. They do
not locate objects or check task success. Current gripper state is command feedback,
not measured opening or contact. Robot pose accuracy does not establish object pose
or contact-point accuracy.

### Inputs, outputs and units

`np`, `Image`, `plt`, `obs` and `geom` are preloaded. Use `print()` to return values.
World positions/displacements are finite numeric three-vectors in metres; lists and
NumPy arrays are accepted. Pixel coordinates are `(u,v)=(x,y)` in the original image,
with origin at the upper left. NumPy indexing is `[y,x]`. Rotation vectors use radians.
Camera names: `cam_head`, `cam_front`, `cam_right_wrist` (images 640x360, `cam_front` 648x360).

### Common calculations

Use `obs.state()` for full-precision robot state and calibration. Build a pose target
with `geom.target_from_state(obs.state()['state']['right'])`, then use
`geom.translate_points` or `geom.rotate_points`; preserve the physical finger order.
Use `geom.grasp_reference_for` to place the intended finger region at a working point.

For image geometry, use `geom.camera_ray` and `geom.project_camera` with a camera name.
Use `geom.plane_pixel_scale` for a known surface; `geom.pixel_scale` depends on depth.
For two-view triangulation, match the same feature and verify its reprojection in
both images. A small ray residual alone does not validate the match.
For a historical image, pass the same `observation_id` to the camera helper.

## Fixed geometry and its source

The robot is RoboLab's DROID setup: a Franka arm (seven joints) with a Robotiq 2F-85
gripper on an 18 mm adapter. The dimensions below were measured from the robot's own
model; they are not per-scene object measurements.

### Reference frames and dimensions

The reported hand frame (the Robotiq base) has axes `(+X tool, +Y jaw, +Z tool cross jaw)`;
`p0` is the finger on its -Y side and `p1` the finger on its +Y side.
The grasp reference is hand-local `[0.1311,0,0]` m: the centre of the two pads.

| Finger-region midpoint | Offset in metres (open gripper) |
| --- | --- |
| Front tip | `[0.0192,0,0]` |
| Pad centre | `[0,0,0]` |

| Additional dimension | Approximate value |
| --- | --- |
| Pad length along the tool axis / width across it | 38 / 22 mm |
| Pad inner faces apart, open | 85.0 mm |
| Fingertips' advance when closing fully | 13.6 mm along the tool axis |
| Finger (inner finger and pad) thickness, jaw direction | 31 mm |
| Gripper body behind the fingers: length / jaw / across | 93 / 85 / 75 mm |
| Linkages' outer extent from the tool axis, open | 76 mm |

### Opening and table baseline

The gripper only opens (85 mm) or closes until it meets something; there are no
intermediate widths. The nominal gap in the state is the command (85 or 0 mm), not a
measured opening.

The table's top plane is `z=0.003` m (the same table at the same height in every scene).
This is the support surface, not the unknown top of an object resting on it.
