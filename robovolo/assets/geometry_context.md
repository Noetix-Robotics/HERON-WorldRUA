## Fixed robot geometry (this platform: one Franka arm with a Robotiq 2F-85 gripper)

This platform has ONE arm, named `right`; there is no left arm. Every group has `active_arms` `right` or `none`,
`left` null and the left gripper command `keep`; the state shows the left arm as absent. Remarks elsewhere in these
instructions about two arms, handovers or a free other arm do not apply here.

Offsets from the grasp reference, in local `(tool, jaw, tool cross jaw)` axes and metres:
- front-tip midpoint: `[0.0192, 0, 0]` with the gripper open;
- pad centre: `[0, 0, 0]` (the grasp reference is the centre of the two finger pads).
Use `geom.grasp_reference_for` with `region='front_tip'` or `region='distal_pad_bbox_center'` (the pad centre) for
the intended working region; on this platform it uses these offsets.
Each pad is 38 mm long along the tool axis and 22 mm wide; the inner pad faces are 85 mm apart when open. The
gripper only opens or closes: `open` (85 mm) and `close` (the fingers close until they meet something, with a strong
grip); `width` commands are refused. Closing moves the fingertips up to 14 mm further along the tool axis (the
fingers swing inward on a linkage), so a low top-down close needs that much room below the tips. The gripper body
behind the fingers is about 85 mm across (jaw direction) and 75 mm deep; the finger linkages stick out to about
76 mm from the tool axis on either side when open.

The fixed table plane is world `z=0.003` m. An object's upper surface is above it by the object's thickness. Pixel
scale depends on depth; use calibrated projection or plane-scale helpers for the actual working point. For
triangulation, match the same identifiable feature and check reprojection; a small ray residual alone does not
establish a correct match.

Cameras: `cam_head` (fixed, over the robot's left shoulder, looking across the table), `cam_front` (fixed, in front
of the robot facing it) and `cam_right_wrist` (on the gripper, looking along the fingers). There is no
`cam_left_wrist`. All three are calibrated in every observation; the two fixed cameras see the whole table, so a
point seen in both can be triangulated without moving the arm.

The arm's base is at the world origin; the arm reaches the table in front of it (positive x). Detailed dimensions
are in `geometry_reference.md`; reference measurements are in `geometry_evidence.md`. Robot pose accuracy does not
establish object pose or contact-point accuracy.
