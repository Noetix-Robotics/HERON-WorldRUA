# Geometry reference measurements (this platform)

Fixed robot dimensions and current units are in `geometry_reference.md`.

The records below are robot-only checks made when this platform was calibrated (2026-12-10).
They are evidence, not universal accuracy bounds.

- The controller's forward kinematics of `panda_hand_link` and `grip_site` agree with the
  simulated Franka Panda within `0.001` mm in position and `0.001` deg in orientation.
- Camera projection (`geom.project_camera`) on upright OpenGL-calibrated RGB frames (`256x256`)
  agrees with rendered geometry centroids within `0.3` pixels on both `cam_head` and `cam_right_wrist`.
- An empty close under the 20 N finger actuator limit stops with the rubber pads compressed at
  about `1.7` mm steady-state measured gap (`<= 6.0` mm over the 3-step window); objects thicker
  than `9` mm register `possession == 'holding'`.
- `cam_right_wrist` is mounted at `[0, 0, 0.050]` m in `panda_hand_link` (`50` mm on the `+Z` side
  of the tool axis), looking along `+X` toward the fingertips (`fovy = 75` deg).
