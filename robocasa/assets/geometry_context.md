## Fixed robot geometry (this platform: one mobile Franka Panda arm with wheeled base, vertical torso and PandaGripper)

This platform has ONE arm, named `right`, mounted on a holonomic wheeled mobile base (`SE(2)`) with a vertical torso
elevator (`0.00..0.34` m); there is no left arm. Every group has `active_arms` `right` or `none`, `left` null and the
left gripper command `keep`; the state shows the left arm as absent. Remarks elsewhere in these instructions about two
arms, handovers or a free other arm do not apply here.

Offsets from the grasp reference (`grip_site`), in local `(tool, jaw, tool cross jaw)` axes and metres:
- front-tip midpoint: `[0.0093, 0, 0]`;
- pad centre: `[-0.0036, 0, 0]`;
- grasp reference: `[0, 0, 0]` (`0.0970` m along the tool axis from the palm mount).
Use `geom.grasp_reference_for` with `region='front_tip'` or `region='distal_pad_bbox_center'` for the intended working
region; on this platform it uses these offsets.
Each rubber pad is 16 mm long along the tool axis and 16 mm wide; the inner pad faces are 79 mm apart when open. The
gripper only opens (`79` mm) or closes until it clamps (`width` commands are refused). Linear rail closing produces
zero forward advance along the tool axis. The palm housing behind the fingers is about 208 mm across in the jaw
direction and 63 mm thick, starting 31 mm behind the grasp reference, so align the jaw axis cleanly when reaching
into cabinets, drawers, microwaves or sink basins.

### Mobile base (`SE(2)`) and vertical torso (`0.00..0.34` m)

The live mobile-base pose and vertical torso elevation are reported in `obs.state()['state']['base']` (`position_xy_m`,
`yaw_deg`, `forward_axis`, `left_axis`, `arm_mount_z_m = 0.70 + torso_height_m`, `torso_height_m`, `torso_range_m`, and
`footprint_local_xy_m`: `x in [-0.55, +0.15]` m, `y in [-0.25, +0.25]` m around the arm mount). Both over-shoulder
cameras (`cam_head` left shoulder, `cam_front` right shoulder, `0.70` m stereo baseline, `512x512`) move and elevate
rigidly with the mobile base and vertical torso; `obs` and `geom` calibration update automatically after every move.

Command base or torso motion in a group with `active_arms: 'none'`, `left: null`, `right: null`, `duration_s: 0.0` (keep
grippers `'keep'` to hold any grasped item while driving; simultaneous arm + base/torso groups are refused):
- **Active 360-degree visual search**: when a named counter, appliance, sink, stove, refrigerator or object is outside
  the current `60`-degree forward view, first back away from any nearby counter so the base footprint clears counter
  toe-kicks (`base: {'forward_m': -0.28, 'turn_deg': 90}` for a `90`-degree scan; `forward_m: -0.42` before a `180`-degree
  turn because the rear bumper extends `0.55` m behind the arm mount), then inspect `cam_head` + `cam_front`.
- **Stereo docking (`geom.dock_pose`) & Room-Scale `scene` Navigation (`scene.route_base`)**:
  `scene` is the unified 3D world map (`center in [-25, 25]` m, `size up to 12` m) for BOTH arm collision avoidance AND
  mobile-base navigation! Register floor-level counters, islands, peninsulas or appliances you observe (e.g.
  `scene.add('island', center, size, yaw_deg=...)` with `bottom_z < 0.38` m; upper wall cabinets with `bottom_z >= 0.38` m
  guard the elevated arm while letting the wheeled base dock underneath them). If the base ever touches a blind-spot
  obstacle (`mobile base stalled at xy=...`), register that contact block in `scene` so you never hit it twice.
  Once the target station is visible in `cam_head` and `cam_front`, triangulate two points along its front face via
  `geom.locate`, compute `dock = geom.dock_pose(p_a, p_b, standoff_m=0.24)` (`standoff_m ~ 0.22..0.25` m; optional
  `robot_left_offset_m`), and run `base_cmd = scene.route_base(dock)` to automatically check floor clearance and compute
  collision-free `waypoints_xy_m` around any registered islands or L-counters! Retract the arm to its body-relative
  carry pose (`state.right.home_grasp_point`, `home_tool_axis`, `home_jaw_axis`) before room-scale driving, and
  **always re-observe and re-triangulate at close range after docking** before executing precision arm motion.
- **Vertical torso (`torso: {'height_m': h}`, `0.00 <= h <= 0.34`)**: raise the torso (`0.22..0.34` m) for wall
  cabinets, upper shelves, tall refrigerator compartments or high microwaves; use `0.08..0.18` m for counter-top or deep
  sink/pot views; lower to `0.00` m for lower drawers, oven doors or low racks.

Kitchen counters typically sit near `z ~ 0.92` m, sink basins lower (`~0.75` m), lower racks/drawers lower still, and
upper shelves higher (`~1.3..1.6` m); `geom.TABLE_Z` (`0.00` m) is only a floor safety bound. Always triangulate 3D
coordinates from `cam_head` + `cam_front` (and `cam_right_wrist` for close-range alignment) and register nearby counter
planes or open doors in `scene`. Detailed dimensions are in `geometry_reference.md`; checks are in `geometry_evidence.md`.
