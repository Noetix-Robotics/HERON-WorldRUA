<p align="center">
  <img src="docs/assets/scalabot-logo.svg" alt="SCALABOT Logo" width="76">
</p>

<h1 align="center">WorldRUA: Pure-RGB Whole-Body Code-as-World for Zero-Shot Robotic Manipulation</h1>

<p align="center">
  <b>Official Leaderboard Policy Name: <code>HERON-WorldRUA</code> · Contributed by SCALABOT</b>
</p>

<p align="center">
  <a href="#citation"><img src="https://img.shields.io/badge/arXiv-Coming%20Soon%20(TBD)-b31b1b.svg" alt="arXiv (TBD)"></a>
  <a href="https://robodojo-benchmark.com"><img src="https://img.shields.io/badge/RoboDojo--Agent-%231%20Unstarred%20(85.87%20%7C%2082.81%25)-0B5756.svg" alt="RoboDojo-Agent #1"></a>
  <a href="#cross-benchmark-zero-shot-evaluation"><img src="https://img.shields.io/badge/Evaluation-5%20Worlds%20%C2%B7%202%2C503%2B%20Episodes-1f6feb.svg" alt="5 Worlds 2503+ Episodes"></a>
  <img src="https://img.shields.io/badge/Input-Pure%20Calibrated%20RGB%20%2B%20Proprio-2ea043.svg" alt="Pure Calibrated RGB + Proprioception">
  <img src="https://img.shields.io/badge/Priors-Zero%20Demos%20%7C%20Zero%20Depth%20%7C%20Zero%20Task%20Scripts-d97706.svg" alt="Zero Demos, Zero Depth, Zero Task Scripts">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
</p>

<p align="center">
  <a href="#news">News</a> ·
  <a href="#why-worldrua">Overview</a> ·
  <a href="#method-whole-body-code-as-world">Method</a> ·
  <a href="#cross-benchmark-zero-shot-evaluation">Benchmarks</a> ·
  <a href="#architecture--onboarding-a-new-robot">Architecture</a> ·
  <a href="#installation--quickstart">Quickstart</a> ·
  <a href="#reproducing-benchmark-evaluations">Reproduction</a> ·
  <a href="#scope--limitations">Limitations</a> ·
  <a href="#citation">Citation</a>
</p>

---

> **Paper**: *[arXiv Preprint — Coming Soon]*  
> **Official Leaderboard**: [RoboDojo Benchmark (`HERON-WorldRUA`, Agent Track #1)](https://robodojo-benchmark.com)  
> **Repository**: [https://github.com/Akina2001/WorldRUA](https://github.com/Akina2001/WorldRUA)

**WorldRUA** (**World**-Grounded **R**obot **U**se **A**gent) is a zero-shot, cross-embodiment robotic manipulation system built on **Pure-RGB Whole-Body Code-as-World**. Operating without teleoperated demonstrations, depth cameras, point clouds, auxiliary VLA/segmentation networks, task-specific scripts, or cross-episode memory, **a single frozen planning and physical verification core** (`gpt-6.2-astra`) transfers directly across bimanual precision assembly, single-arm tabletop reasoning, and room-scale mobile household manipulation—changing **only** the robot's static hardware description $B$.

<p align="center">
  <img src="docs/assets/five_benchmarks_comparison.png" alt="Zero-Shot Quantitative Comparison Across Five Benchmarks" width="100%">
</p>

---

## News

- **`[2026-12]`** **`HERON-WorldRUA`** ranks **#1 on the official unstarred [RoboDojo-Agent Leaderboard](https://robodojo-benchmark.com)** with an overall score of **`85.87`** and **`82.81%`** average success rate across 46 blind-evaluated sub-tasks (**`+11.09` pts / `+13.29%`** ahead of Agent Track #2 `SOLVE-Base`, and **`+37.03%`** ahead of Sim VLA #1 `PhysBrain-1.5-VLA`).
- **`[2026-12]`** Full cross-embodiment code release covering **5 robot manipulation benchmarks (`2,503+` zero-shot episodes)**: **RoboDojo** (`82.81%`), **RoboTwin 2.0** (`90.90%`, Hard `91.00%`), **RoboVoLo** (`96.42%`), **LIBERO-Pro** (`96.25%`), and **RoboCasa 365** (`82.00%` macro / `84.41%` episode SR), protected by `415` automated unit and zero-prior compliance tests.

---

## Why WorldRUA?

Existing generalist manipulation paradigms face a sharp trade-off between **cross-embodiment generality** and **millimeter-level physical precision**:

1. **Demonstration-trained VLA / World-Action Models** achieve fluent in-domain motions on a fixed robot setup, yet require tens of thousands of trajectories per embodiment and degrade substantially under out-of-distribution geometry shifts—for example, losing `6%–16%` success rate when tabletops drop by up to `3 cm` under `RoboTwin 2.0 Hard`, or failing to transfer across single-arm, bimanual, and wheeled mobile morphologies without retraining.
2. **Conventional Open-Loop VLM Code Agents** generalize semantically across tasks, yet typically emit blind open-loop action sequences directly from 2D images (`look once → execute N steps → hope nothing collides`). On sub-centimeter insertion tasks (plugging a charger, slotting thin test tubes, depositing coins, pressing toaster levers), bare VLM policies drop to **`4.00%`** precision success on RoboDojo.

**WorldRUA** resolves this bottleneck with one structural shift: **before moving any actuator, the agent writes and maintains an explicit, shared 3D metric world state $S = (B, G, H)$ in code, closing a zero-step counterfactual verification and real-sensor correction loop inside a single planning round.**

---

## Method: Whole-Body Code-as-World

<p align="center">
  <img src="docs/assets/worldrua_architecture.png" alt="WorldRUA Whole-Body Code-as-World Architecture" width="100%">
</p>

### 1. Shared Metric World State $S = (B, G, H)$

Every episode starts from an empty state (`S_0 = (B, ∅, ∅)`) with zero cross-episode memory. Both the persistent Python reasoning sandbox and the low-level motion controller read and update the same 3D representation:

| Component | Definition | Cross-Task / Cross-Robot Role |
| :--- | :--- | :--- |
| **$B$ — Whole-Body Embodiment** | Static URDF kinematics, 72+ link collision spheres, CAD joint limits, optional $SE(2)$ wheeled base + vertical torso lift, jaw geometry, and camera calibration. | **Swapping $B$ is the *only* change across all 5 robot worlds.** |
| **$G$ — Pure-RGB Scene Geometry** | Online 3D oriented boxes, cylinders, support planes, and room fixtures reconstructed live from calibrated multi-view RGB images. | Rebuilt online every episode; enables 3 mm tabletop SDF checks and room-scale base routing (`scene.route_base`). |
| **$H$ — Swept In-Hand Payload** | 27-point 3D bounding volume rigidly attached to the gripper frame upon confirmed grasp (`scene.hold`) and returned on release (`scene.release`). | Sweeps with the whole body during collision dry-runs; aligns plug tips, toast slices, and hinged handles rather than empty wrists. |

### 2. Three-Stage In-Code Physical Inner Loop (`Write → Validate → Correct`)

| Stage | Workspace Primitives | Physical Guarantee |
| :--- | :--- | :--- |
| **1. Write**<br>*(Pure-RGB 3D Measurement)* | `look.segment`, `geom.locate`, `geom.hull_3d`, `geom.at_xy`, `geom.draw`, `scene.add`, `scene.hold` | Multi-view & motion-stereo ray triangulation (~`1.0 mm` ray intersection residual) and texture-invariant 3D visual hull carving without depth sensors. |
| **2. Validate**<br>*(0-Step Whole-Body Dry-Run)* | `robot.check(group, touch=[...])`, `scene.route_base` | Costs **0 simulator steps**. Verifies whole-body IK, CAD joint limits, `2 mm` inter-arm clearance, and `3 mm` swept `base + torso + arm + held_item` clearance against all non-`touch` obstacles before actuation. |
| **3. Correct**<br>*(Measured Gap & Live Servo)* | `robot.execute(...)`, `geom.visual_correction`, `geom.move_feature`, `geom.revolve_targets`, `checkpoint` | Measures true millimeter jaw opening (rejecting "closed-on-nothing" false grasps), escapes compliant reaction-force joint-limit offsets (`0.06 rad` safe retreat), applies 3D image-Jacobian slot alignment, and gates multi-step groups with a fail-closed visual reviewer. |

---

## Cross-Benchmark Zero-Shot Evaluation

All five benchmarks are evaluated **zero-shot** with the **same frozen `worldrua` core** (`gpt-6.2-astra`, pure calibrated RGB + proprioception, zero demonstrations, zero depth, zero per-task rules):

| Benchmark | Robot Morphology | Scale | WorldRUA (Zero-Shot, Pure RGB) | Strongest Prior Baselines | Margin |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **RoboDojo** | Dual 6-DoF ARX-X5 | `46` Official Blind Sub-Tasks | **`82.81%`**<br>*(Score **`85.87`**, **Agent #1**)* | `SOLVE-Base` (`69.52%` / `74.78`, **Agent #2**)<br>`PhysBrain-1.5-VLA` (`45.78%` / `50.47`, **Sim VLA #1**) | **`+13.29%`**<br>*(+11.09 pts)* |
| **RoboTwin 2.0** | Dual 6-DoF Aloha-AgileX | `1,000` eps<br>*(`50 × 2 × 10`)* | **`90.90%`**<br>*(Clean `90.8%` / **Hard `91.0%`**)* | `Noe-0-Preview` (`90.87%` / Hard `87.44%`)<br>`HumanWAM-Goal*` (`89.58%` / Hard `86.50%`) | **`+3.56%` on Hard**<br>*(+0.20% OOD shift)* |
| **RoboVoLo** | Single 7-DoF Franka + 2F-85 | `363` eps<br>*(`122` tasks)* | **`96.42%`**<br>*(`350 / 363`)* | `VoLo` (`41.80%`, Agentic)<br>`GPT-5.5` (`35.52%`) / $\pi_{0.5}$ (`12.57%`) | **`+54.62%`** |
| **LIBERO-Pro** | Single 7-DoF Franka + PandaGripper | `800` eps<br>*(`8` OOD suites)* | **`96.25%`**<br>*(`770 / 800`)* | `AMP1` (`95.20%`, Trained RGB-D)<br>`RPent` (`92.63%`, $\pi_{0.5}$ + SAM3 + Depth + Mem) | **`+1.05%` vs RGB-D**<br>*(`+3.62%` vs Agent)* |
| **RoboCasa 365** | Wheeled Base + Lift Torso + 7-DoF Arm | `340` eps<br>*(`50` kitchen tasks)* | **`82.00%`** macro<br>*(`84.41%` ep / **Unseen `81.25%`**)* | `RPent` (`59.20%` / Unseen `42.50%`, VLA+Depth+Mem)<br>`Xiaomi-Robotics-1` (`57.40%` / Unseen `32.10%`) | **`+22.80%`**<br>*(Unseen **`+38.75%`**)* |

---

### Detailed Per-Benchmark Breakdowns

#### 1. RoboDojo Official Unstarred Blind Evaluation (`HERON-WorldRUA`, Agent Track #1)

Under RoboDojo's strict unstarred Agent Track protocol (fresh session per episode, zero cross-episode memory, public task description and calibrated RGB cameras only), `HERON-WorldRUA` achieves **#1 overall** and transforms sub-centimeter bimanual precision from `4.00%` (bare `GPT-6 Astra`) to **`79.25%`**—including **`100%`** on bimanual charger plug-in, **`98%`** on thin test-tube rack insertion, **`96%`** on narrow piggy-bank coin slotting, and **`82%`** on screw fastening:

| Method | Track & Paradigm | Modality & Priors | Overall Score / SR | Memory | Long-Horizon | Precision | Generalization |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`HERON-WorldRUA` (Ours)** | **Agent Track #1** · Code-as-World | **Zero-Shot, Pure RGB** | **`85.87` / `82.81%`** | **`98.00%`** *(98.0)* | **`80.50%`** *(87.2)* | **`79.25%`** *(81.2)* | **`73.50%`** *(77.1)* |
| `SOLVE-Base` (NVIDIA) | **Agent Track #2** · Zero-Shot Agent | Zero-Shot | `74.78` / `69.52%` | — | — | — | — |
| `PhysBrain-1.5-VLA` (DeepCybo) | **Sim VLA #1** · 3B Trained VLA | Demo-Trained VLA | `50.47` / `45.78%` | — | — | — | — |
| `GPT-6 Astra` (Official Baseline) | Bare VLM Baseline | Zero-Shot VLM | `27.62` / `20.36%` | `70.00%` | `20.50%` | `4.00%` | `17.50%` |
| $\pi_{0.5}$ (Official Baseline) | SFT VLA Baseline | Finetuned VLA | `11.44` / `6.93%` | — | — | — | — |

> **Zero Standard-to-Random Degradation**: Across RoboDojo's 12 paired Standard vs. `_random` generalization tasks, `HERON-WorldRUA` moves from **`73.00%` (Standard) $\rightarrow$ `74.00%` (Randomized)**. On the 5th open-ended `Open` suite evaluated locally under the official 420-episode protocol, WorldRUA achieves **`78.12` score / `72.50%` SR** (e.g., `100%` on visual equation solving).

<details>
<summary><b>2. RoboTwin 2.0 — 1,000 Episodes across Clean &amp; Domain-Randomized Hard (Click to Expand)</b></summary>

<br>

`RoboTwin 2.0 Hard` (`demo_randomized`) introduces heavy tabletop clutter, unseen textures/lighting, diversified instructions, and **unannounced tabletop height drops of up to `3 cm`**. Because WorldRUA measures support planes and 3D object geometry live from RGB every episode rather than memorizing fixed heights, it exhibits **zero out-of-distribution degradation (`90.80% → 91.00%`)**:

| Method | Team / Paradigm | Easy (`demo_clean`) | Hard (`demo_randomized`) | Clean $\rightarrow$ Hard Shift | Overall Avg |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **WorldRUA (Ours)** | **SCALABOT · Zero-Shot Pure RGB** | `90.80%` | **`91.00%`** | **`+0.20%`** | **`90.90%`** |
| `Noe-0-Preview` | Noematrix · Co-trained | `94.30%` | `87.44%` | `-6.86%` | `90.87%` |
| `HumanWAM-Goal*` | DAGroup · Co-trained WAM | `92.66%` | `86.50%` | `-6.16%` | `89.58%` |
| `CloudRobo-WM` | CloudRobo Team · World Model | **`95.28%`** | `82.68%` | `-12.60%` | `88.98%` |
| `Motubrain2.0` | Motubrain · Co-trained | `91.42%` | `83.16%` | `-8.26%` | `87.29%` |
| `Awomo-0.6` | Awomo · Co-trained | `88.16%` | `84.78%` | `-3.38%` | `86.47%` |
| `GO-3 Nano Preview` | AGIBOT · Co-trained WAM + Agent | `88.54%` | `81.48%` | `-7.06%` | `85.01%` |
| `PrismWAM*` | Co-trained WAM + Depth | `91.84%` | `75.50%` | `-16.34%` | `83.67%` |

</details>

<details>
<summary><b>3. RoboCasa 365 · Target50 — 340 Mobile Kitchen Manipulation Episodes (Click to Expand)</b></summary>

<br>

Equipping `PandaOmron` (`SE(2)` wheeled chassis + `0–0.34 m` vertical torso + 7-DoF Franka arm) via `MobileBaseModel` enables unified room-scale visibility-graph base navigation, counter docking, and articulated appliance/cabinet manipulation in household kitchens:

| Method | Access & Priors | Overall (50-Task Macro) | Episode SR (`340` eps) | Atomic (`18`) | Composite-Seen (`16`) | Composite-Unseen (`16`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **WorldRUA (Ours, Full Whole-Body)** | **Zero-Shot Pure RGB + Proprio** | **`82.00%`** | **`84.41%`** (`287/340`) | **`91.11%`** | **`72.50%`** | **`81.25%`** |
| WorldRUA *(w/o Whole-Body Base Check & Stop Escape)* | Zero-Shot Pure RGB + Proprio | `74.60%` | — | `88.33%` | `63.75%` | `70.00%` |
| `RPent` (GPT-6 Astra) | RLDX-1 VLA + RGB-D Maps + Memory | `59.20%` | — | `87.78%` | `43.75%` | `42.50%` |
| `Xiaomi-Robotics-1` | Large Pretrained VLA | `57.40%` | — | `80.20%` | `57.10%` | `32.10%` |
| `WorldDreamer` | World-Model VLA | `35.30%` | — | `66.30%` | `26.70%` | `9.00%` |
| `RLDX-1` / $\pi_{0.5}$ | Finetuned VLA | `30.0%` / `16.9%` | — | `60.0%` / `39.6%` | `21.3%` / `7.1%` | `5.0%` / `1.2%` |

> **Physical Ablation Insight**: Heavy cabinet doors and drawers exert reaction forces that push arm joints slightly past soft limits (`4,541` protective lockups in the ablated baseline). Coupling whole-body `base + arm + held_item` pre-navigation checks (`121` pre-motion collisions intercepted) with compliant joint-limit retreat reduces lockups to **`0` across all 340 episodes**, boosting cabinet opening from `40% → 90%` and multi-step `MakeIcedLemonade` from `20% → 80%`.

</details>

<details>
<summary><b>4. LIBERO-Pro (800 OOD Episodes) &amp; RoboVoLo (363 Reasoning Episodes) (Click to Expand)</b></summary>

<br>

#### LIBERO-Pro (`8` Perturbation Suites × `100` Episodes = `800` Episodes)

| Method | Modality & Priors | Overall | Spatial (Task / Swap) | Object (Task / Swap) | Goal (Task / Swap) | Long-10 (Task / Swap) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **WorldRUA (Ours)** | **Zero-Shot Pure RGB** | **`96.25%`** | **`100.0% / 99.0%`** | **`99.0% / 100.0%`** | **`98.0% / 93.0%`** | **`88.0% / 93.0%`** |
| `AMP1` | Trained Policy + RGB-D | `95.20%` | — | — | — | — |
| `RPent` (GPT-6 Astra) | $\pi_{0.5}$ + SAM3 + Depth + Memory | `92.63%` | `100.0% / 98.0%` | `100.0% / 99.0%` | `88.0% / 99.0%` | `85.0% / 72.0%` |
| `ASPIRE` | Skill Library Transfer | `61.36%` | `60.0% / 51.0%` | `95.0% / 98.0%` | `45.0% / 81.0%` | `38.3% / 22.6%` |
| $\pi_{\text{RLinf}}$ / $\pi_{0.5}$ | RL / SFT VLA | `50.0%` / `11.0%` | `42% / 59%` · `1% / 20%` | `71% / 78%` · `1% / 17%` | `45% / 42%` · `2% / 38%` | `49% / 14%` · `1% / 8%` |

#### RoboVoLo (`363` Evaluated Episodes across 15 Cognitive & Physical Sub-Suites)
- **Overall**: **`96.42%`** (`350 / 363`), achieving **`100.0%`** on **10 / 15** sub-suites (`Memory·Recall`, `Commonsense·Kit/Recover/Infer`, `World Knowledge·Math/Art/Chemistry`, `Complex Referring·Spatial/Size/Negation`), outperforming `VoLo` (`41.80%`), `GPT-5.5` (`35.52%`), and $\pi_{0.5}$ (`12.57%`).

</details>

---

## Architecture & Onboarding a New Robot

```text
WorldRUA/
├── worldrua/
│   ├── base/               # Frozen physical inner loop & shared 3D metric world state S = (B, G, H)
│   │   ├── assets/         # Task-agnostic planning instructions, in-code motion contract & checkpoint prompt
│   │   ├── body.py         # Embodiment specification B (ArmModel, MobileBaseModel, GripperReading, CameraModel)
│   │   ├── controller/     # Kinematics, cuRobo motion planning, swept 3D whole-body SDF & compliant stop escape
│   │   └── workspace/      # Sandbox REPL libraries: geom.py (3D rays/hulls/SE3), look.py, scene.py, robot.py
│   ├── planner/            # Multi-round MCP planner client (`gpt-6.2-astra`), checkpoint gate & isolated sandbox
│   └── lab/                # Sequestered cell scheduler, multi-GPU batch runner, integrity checks & video export
├── robodojo/               # World 1: Dual 6-DoF ARX-X5 tabletop bimanual manipulation
├── robotwin/               # World 2: Dual 6-DoF Aloha-AgileX / ARX-X5 domain-randomized bimanual manipulation
├── robovolo/               # World 3: Single 7-DoF Franka + Robotiq 2F-85 cognitive & commonsense manipulation
├── libero_pro/             # World 4: Single 7-DoF Franka + PandaGripper OOD perturbation suites
├── robocasa/               # World 5: Wheeled SE(2) Base + Lift Torso + 7-DoF Arm household kitchen manipulation
├── docs/assets/            # Architecture & cross-benchmark evaluation figures
├── third_party/            # Open-source license texts and attribution notice (NOTICE.md)
└── tests/                  # 415 unit, kinematics, multi-world isolation & zero-privileged-source compliance tests
```

### Adapting WorldRUA to Any New Robot ($B$)

Transferring the frozen `worldrua` core to a new physical or simulated robot requires **zero changes to `worldrua/base` or `worldrua/planner`**—only a declarative `Body` specification in `<your_platform>/body.py`:

```python
from worldrua.base.body import ArmModel, Body, GripperReading, MobileBaseModel
from worldrua.base.calibration import CameraModel

MY_ROBOT_BODY = Body(
    name="my_robot",
    table_surface_z=0.75,
    arm=ArmModel(
        name="my_7dof_arm",
        urdf=ROBOT_DIR / "arm.urdf",
        collision_spheres=ROBOT_DIR / "spheres.json",
        curobo_yml=ROBOT_DIR / "curobo.yml",
        joint_names=("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"),
        flange_link="flange_link",
        finger_links=("left_finger", "right_finger"),
        finger_joints=("finger_joint1", "finger_joint2"),
        grasp_offset_m=0.145,
        fingertip_reach_m=0.020,
        finger_open_m=0.040,
        fingertip_center_local=(0.015, 0.0, 0.0),
        distal_pad_center_local=(0.005, 0.0, 0.0),
    ),
    arms=("right",),                      # ("right",) single-arm or ("left", "right") bimanual
    cameras=CameraModel(...),             # calibrated head / wrist RGB extrinsics & intrinsics
    gripper_reading=GripperReading(...),  # finger encoder or wrist-camera silhouette gap table
    mobile_base=MobileBaseModel(...),     # optional SE(2) wheeled base + vertical torso lift
)
```

### Active Branches

- **`main`**: Primary frozen release corresponding to all five cross-benchmark evaluations (`415` unit & zero-prior compliance tests).
- **`feat/differential-world`**: Exploratory continuum & deformable perception branch extending `worldrua/base/workspace/look.py` with non-convex boundary polygons (`polygon_uv`, `interior_uv`, `solidity`) and aperture-free forward-backward Pyramidal Lucas-Kanade optical-flow deformation & fold-crease tracking (`look.deform`).

---

## Installation & Quickstart

### 1. Install Planner Runtime & Run the 415-Test Compliance Suite

```bash
git clone https://github.com/Akina2001/WorldRUA.git
cd WorldRUA

# Install planner Python environment and pinned Codex CLI 0.170.0 runtime
bash robodojo/policy/install.sh

# Run all 415 unit, kinematics, whole-body collision, and zero-prior compliance tests
pytest -q
```

Two automated audit suites enforce **strict zero-prior and zero-privilege guarantees** on every commit:
- [`tests/test_task_text.py`](tests/test_task_text.py): Guarantees zero task identifiers, task-conditioned branches, or single-task object nouns exist anywhere in runtime code, prompts, or workspace references.
- [`tests/test_no_privileged_sources.py`](tests/test_no_privileged_sources.py): Guarantees allowlisted RGB + proprioception inputs only—blocking simulator ground truth, depth buffers, object meshes, scene layout files, step-limit side channels, and running-episode task/seed metadata.

### 2. Configure API Model Access

WorldRUA works with any OpenAI-Responses-compatible endpoint (`gpt-6.2-astra` with `high` reasoning effort for planning rounds and `low` effort for `checkpoint` reviews, restricted to the 4 MCP tools `run_python`, `view_image`, `submit_trajectory`, `end_attempt`). API keys are read from an external file or environment variable and are never persisted to logs or episode artifacts:

```bash
chmod 600 /path/to/api_key.txt
WORLDRUA_MODEL_ACCESS=api \
WORLDRUA_API_BASE_URL=https://api.openai.com/v1 \
WORLDRUA_API_KEY_FILE=/path/to/api_key.txt \
  robodojo/policy/runtime/planner-env/bin/python robodojo/policy/check_api.py
```

### 3. Zero-Token Scripted Smoke Checks

Validate simulator bindings, camera calibration, and whole-body trajectory execution end-to-end without making LLM API calls:

```bash
# Single-arm tabletop smoke check (LIBERO-Pro)
python -m libero_pro.lab --root ./runs/smoke_libero --label smoke \
  --suite libero_spatial_task --task-id 0 --seed 0 --gpu 0 \
  --codex-script libero_pro/smoke/scripted_smoke.json --force

# Whole-body mobile kitchen smoke check (RoboCasa 365)
python -m robocasa.lab --root ./runs/smoke_robocasa --label smoke \
  --task OpenDrawer --split target --seed 1 --gpu 0 \
  --codex-script robocasa/smoke/scripted_smoke.json --force
```

---

## Reproducing Benchmark Evaluations

```bash
KEY=/path/to/api_key.txt

# 1. RoboDojo (Official XPolicyLab Policy Shell)
# Stage robodojo/policy/ + worldrua/ + third_party/ under XPolicyLab/policy/WorldRUA, then run:
bash robodojo/policy/eval.sh RoboDojo <task_name> null arx_x5 joint <seed>

# 2. RoboTwin 2.0 (50 tasks x 2 splits [demo_clean, demo_randomized] x 10 trials = 1,000 episodes)
python -m robotwin.batch --root ./eval/robotwin --label v1 \
  --cells-file robotwin/cells/leaderboard_1000.txt --gpus 0,1,2,3,4,5,6,7 --per-gpu 2 \
  --allow-judge-gpu --mode evaluation --role evaluation --api-key-file "$KEY" --video

# 3. RoboVoLo (378 scheduled cells -> 363 valid tasks x 3 trials)
python -m robovolo.batch --root ./eval/robovolo --label v1 \
  --cells-file robovolo/cells/robovolo_378.txt --gpus 0,1,2,3,4,5,6,7 --per-gpu 2 \
  --mode evaluation --role evaluation --api-key-file "$KEY" --video

# 4. LIBERO-Pro Core-800 (8 OOD perturbation suites x 10 tasks x 10 seeds = 800 episodes)
python -m libero_pro.batch --root ./eval/libero_pro --label v1 \
  --cells-file libero_pro/cells/core_800.txt --gpus 0,1,2,3,4,5,6,7 --per-gpu 3 \
  --mode evaluation --role evaluation --api-key-file "$KEY" --video

# 5. RoboCasa 365 · Target50 (50 household kitchen tasks on split=target, 340 episodes)
python -m robocasa.batch --root ./eval/robocasa --label v2 \
  --tasks TARGET50 --split target --gpus 0,1,2,3,4,5,6,7 --per-gpu 3 \
  --mode evaluation --role evaluation --api-key-file "$KEY" --video
```

---

## Scope & Limitations

Examining per-task failure modes across all `2,503+` episodes highlights three clear boundaries of pure-RGB rigid geometric world modeling:

1. **Deformable Continuum & Fluid Physics**: Oriented rigid bounding volumes in $G$ and $H$ do not capture continuous cloth folding mechanics or free-surface liquid trajectories—reflected in RoboDojo's lowest-scoring tasks (`store_laptop_and_headphones` into a tight soft bag at `4%`, `pour_liquid_into_cup` at `20%` Std / `60%` Rand, and `fold_clothes` at `24%` Std / `40%` Rand). Non-convex optical-flow deformation tracking is being explored on [`feat/differential-world`](https://github.com/Akina2001/WorldRUA/tree/feat/differential-world).
2. **High-Frequency Tactile / Force Compliance**: Visually occluded sub-millimeter chamfer alignment (e.g., `insert_key` at `56%`) and continuous contact-rich in-hand dexterous manipulation require pairing the ~`1 Hz` code-level geometric world loop with a `50–100 Hz` force/impedance or tactile reflex controller.
3. **Deliberative Cloud Inference Latency**: Online multi-round Python synthesis, 3D reconstruction, and counterfactual dry-runs average `6.4–16.0` wall-clock minutes per episode across benchmarks, prioritizing zero-shot cross-embodiment reliability over real-time cycle speed.

---

## License & Acknowledgments

WorldRUA is released under the [Apache License 2.0](LICENSE). See [`third_party/NOTICE.md`](third_party/NOTICE.md) for complete open-source attributions (including Q0-Preview, RoboDojo, NVIDIA cuRobo, PyRUA-Lean, and XPolicyLab).

---

## Citation

> *arXiv preprint link will be added upon public release.*

```bibtex
@article{worldrua2026,
  title   = {WorldRUA: Pure-RGB Whole-Body Code-as-World for Zero-Shot Robotic Manipulation},
  author  = {SCALABOT Team},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026},
  note    = {arXiv link coming soon}
}
```
