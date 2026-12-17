# Geometry reference measurements (this platform)

Fixed robot dimensions and current units are in `geometry_reference.md`.

The records below are robot-only checks made when this platform was set up (2026-11-13). They are evidence, not
universal accuracy bounds.

- The controller's forward kinematics of the arm agree with the simulated arm within 0.005 mm at nine joint
  configurations near the home pose; the reported hand frame is the Robotiq base.
- An empty close drives the gripper to its stop with the pads about 2 mm apart; an empty close and a close on a very
  thin object cannot be told apart from the commanded state. Judge a grasp from the wrist image (and, for a thin
  object, from a small lift).
- The wrist camera sits 31 mm to the side of the tool axis and 74 mm behind the gripper base, tilted toward the
  fingers; the fingers appear at the bottom of its image.
