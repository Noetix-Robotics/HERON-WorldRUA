## Fixed robot geometry (this platform: one Franka Panda arm with a parallel-jaw PandaGripper)

This platform has ONE arm, named `right`; there is no left arm. Every group has `active_arms` `right` or `none`,
`left` null and the left gripper command `keep`; the state shows the left arm as absent. Remarks elsewhere in these
instructions about two arms, handovers or a free other arm do not apply here.

Offsets from the grasp reference (`grip_site`), in local `(tool, jaw, tool cross jaw)` axes and metres:
- front-tip midpoint: `[0.0093, 0, 0]`;
- pad centre: `[-0.0036, 0, 0]`;
- grasp reference: `[0, 0, 0]` (`0.0970` m along the tool axis from the palm mount).
Use `geom.grasp_reference_for` with `region='front_tip'` or `region='distal_pad_bbox_center'` for the intended working
region; on this platform it uses these offsets.
Each rubber pad is 16 mm long along the tool axis and 16 mm wide; the inner pad faces are 79 mm apart when open. The
gripper only opens or closes: `open` (79 mm) and `close` (the fingers slide linearly inward until they clamp on
something); `width` commands are refused. Unlike a linkage gripper, linear rail closing does NOT advance the fingertips
along the tool axis. The palm housing behind the fingers is about 208 mm across in the jaw direction and 63 mm thick
front-to-back, starting 31 mm behind the grasp reference, so orient the jaw axis cleanly around nearby vertical walls
or cabinet frames.

Support surface heights vary across scenes on this platform (`z ~ 0.00` m, `0.43` m or `0.90` m, typically 1 to 2 cm
below `obs.state()['state']['right']['base_position'][2]`), whereas `geom.TABLE_Z` (`-0.02` m) is only a low floor
safety bound. Always measure the active tabletop or fixture height in 3D by multi-view triangulation (`geom.locate`
across `cam_head` and `cam_right_wrist`, or motion stereo after a small wrist move) rather than assuming a fixed `z`.

Cameras: `cam_head` (256x256 exterior view facing the workspace) and `cam_right_wrist` (256x256 wrist camera mounted
50 mm forward of the palm axis, looking along the fingers). There is no `cam_left_wrist`. Both cameras carry exact
per-observation intrinsics and extrinsics. Detailed dimensions are in `geometry_reference.md`; reference checks are in
`geometry_evidence.md`.
