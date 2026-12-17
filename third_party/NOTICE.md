# Third-Party Notices

WorldRUA is licensed under the Apache License, Version 2.0 (`LICENSE`).
Parts of the episode loop, controller plumbing, policy shell templates and calibration assets derive from or
follow open-source components under compatible licenses:

- **Q0-Preview** (Qoo Tech, Apache-2.0, `LICENSE.Q0-Preview.Apache-2.0`): episode/conversation skeleton,
  three-point pose action schema, cuRobo controller wrapper and base prompt structure. Derived files carry
  explicit Apache-2.0 modification headers.
- **RoboDojo** (MIT, `LICENSE.RoboDojo.MIT`): cuRobo planner adapter (`curobo_planner.py`) and benchmark
  aggregation formulas (`worldrua/lab/cells.py`, `worldrua/lab/report.py`).
- **cuRobo & Robot Descriptions** (NVIDIA, Apache-2.0, `LICENSE.cuRobo.Apache-2.0`, `LICENSE.cuRobo.assets`):
  ARX-X5 (`worldrua/base/controller/calibration/`) and Franka Panda (`robovolo/robot/`) kinematics and spheres.
- **PyRUA-Lean** (Apache-2.0): non-stepping `wait` poll loop in `robodojo/policy/deploy.py`.
- **XPolicyLab** (Apache-2.0) & **RPent** (Apache-2.0): websocket policy server shell conventions and Codex MCP
  client plumbing (`worldrua/planner/codex.py`).
