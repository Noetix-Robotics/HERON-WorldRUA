# Geometry reference measurements (this platform)

Fixed robot dimensions and current units are in `geometry_reference.md`.

The records below are robot-only checks made when this platform was calibrated (2026-12-11).
They are evidence, not universal accuracy bounds.

- The controller's forward kinematics of `panda_hand_link` and `grip_site` agree with the
  simulated Franka Panda arm within `0.001` mm in position and `0.001` deg in orientation
  across arbitrary mobile-base `(x, y, yaw)` poses and vertical torso elevations (`0.00..0.34` m),
  with the live world base pose inferred automatically on every step from `right_arm_joint_state`
  and `right_ee_pose`.
- Closed-loop linearized `SE(2)` mobile-base and vertical-torso control converges within
  `5..15` mm XY, `0.3..1.5` deg yaw, and `1..5` mm torso height on open floor across `0..360` deg
  headings.
- Camera projection (`geom.project_camera`) on upright OpenGL-calibrated RGB frames (`512x512`)
  agrees with rendered geometry centroids within `0.5` pixels across `cam_head`, `cam_front`
  and `cam_right_wrist` before and after mobile-base translation, yaw rotation and torso elevation.
- An empty close under the 20 N finger actuator limit stops with the rubber pads compressed at
  about `1.7` mm steady-state measured gap (`<= 6.0` mm over the 3-step window); grasped handles
  or items thicker than `9` mm register `possession == 'holding'`.
