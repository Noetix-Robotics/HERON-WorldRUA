"""Build the Aloha-AgileX front arm's description for WorldRUA's controller from RoboTwin's robot description.

    python -m robotwin.robot.make_aloha_arm [--urdf R/assets/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf]

Writes, next to this file: ``aloha_arm.urdf`` (one front arm as the controller computes with it),
``aloha_collision_spheres.json`` (spheres fitted to the simulator's own collision hulls, ``aloha_hulls.json``) and
``aloha_curobo.yml`` (the motion planner's configuration). Needs only NumPy, SciPy and PyYAML.

The Aloha-AgileX robot of RoboTwin 2.0 carries four ARX5 arms: two front arms (``fl_``, ``fr_``) that the policy
drives, and two rear arms (``lr_``, ``rr_``) that stay at rest. The front arms are not RoboDojo's X5A: their link
offsets differ by 1-5 mm, joint3 and joint5 carry a 0.0159 rad yaw, the finger slides travel 0..47.65 mm (X5A 44 mm)
and sit 2 mm nearer the flange, the wrist camera is another mount, and several link meshes differ. The two front
chains are identical from their base links on (checked here), so one description serves both arms; the controller
infers each base (with its yaw: 0.02 rad left, 0.01 rad right) from the observed joints and link6 pose.

Extraction: the ``fl_`` chain from ``fl_base_link`` (renamed ``base_link``) through ``fl_link1..8`` (``link1..8``) and
the wrist camera link ``left_camera`` (``camera``); joints ``fl_joint1..8`` -> ``joint1..8``, ``left_camera_joint``
-> ``camera_joint``. Origins, axes and the finger limits are copied unchanged; the arm joints' limits are set to
:data:`ARM_LIMITS` (RoboTwin's file declares -10..10 rad placeholders; see docs/robotwin.md); mesh file names keep
only their base name (the controller never loads meshes).

Collision spheres: per link, a deterministic covering of the link's convex hull as the simulator cooked it (PhysX
convex mesh; a box for the wrist camera): surface samples every 2 mm, spheres centred on an interior grid (4 mm) and
chosen by greedy set cover so that none reaches more than a few millimetres beyond the hull (:func:`fit_spheres`),
radii enlarged by 1 mm. Every sampled surface point lies inside a sphere (tests/test_robotwin_aloha.py checks the hull
vertices).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import ConvexHull, cKDTree
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
SOURCE_URDF = Path("/mnt/sqh/workspace/RPent/data/RoboTwin2/assets/embodiments/aloha-agilex/urdf/"
                   "arx5_description_isaac.urdf")
HULLS = HERE / "aloha_hulls.json"
URDF_OUT, SPHERES_OUT, CUROBO_OUT = HERE / "aloha_arm.urdf", HERE / "aloha_collision_spheres.json", HERE / "aloha_curobo.yml"

#: Source link -> link of the extracted arm, and source joint -> joint.
LINKS = {"fl_base_link": "base_link", **{f"fl_link{i}": f"link{i}" for i in range(1, 9)}, "left_camera": "camera"}
JOINTS = {**{f"fl_joint{i}": f"joint{i}" for i in range(1, 9)}, "left_camera_joint": "camera_joint"}
#: Arm joint limits (rad). RoboTwin's description declares -10..10 for every arm joint (placeholders: the simulated
#: arm has no stops; its own links stop it, see the self-collision pairs below). Joints 1-5 keep that range: within
#: it the controller's legal-equivalent rule picks the turn nearest the current joints, and cuRobo's self-collision
#: model keeps the links apart. The wrist roll (joint6) is limited to half a turn either way, as on WorldRUA's X5A,
#: so that a target never winds the wrist (and the wrist camera's cable side) beyond a full turn.
ARM_LIMITS = {"joint1": (-10.0, 10.0), "joint2": (-10.0, 10.0), "joint3": (-10.0, 10.0), "joint4": (-10.0, 10.0),
              "joint5": (-10.0, 10.0), "joint6": (-3.14, 3.14)}
#: The most spheres per link (more for the long links).
SPHERE_COUNT = {"base_link": 8, "link1": 8, "link2": 24, "link3": 24, "link4": 12, "link5": 10, "link6": 20,
                "link7": 14, "link8": 14, "camera": 8}
SURFACE_SPACING_M = 0.002
COVER_SPACING_M = 0.003
COVER_GRID_M = 0.004
SPHERE_MARGIN_M = 0.001
#: Pairs the motion planner does not check against each other: neighbours along the chain, and the hand's own parts
#: (RoboTwin's curobo_left.yml for this robot, link names mapped). Everything else is checked, so the upper arm
#: cannot fold into the base (joint2 below about -0.3 rad touches it in the simulator) and the hand cannot fold into
#: the forearm.
SELF_COLLISION_IGNORE = {"base_link": ["link1"], "link1": ["link2"], "link2": ["link3"], "link3": ["link4"],
                         "link4": ["link5", "link7", "camera", "link8"], "link5": ["link6", "link7", "camera", "link8"],
                         "link6": ["link7", "camera", "link8"], "link7": ["link8", "camera"]}
#: The fingers are locked fully open in the planner (the widest hand: conservative against the table and the scene).
FINGER_LOCK_M = 0.045
#: Self-collision checks shrink every sphere by 1 cm, as WorldRUA's X5A configuration does: the covering spheres reach
#: up to 1-2 cm beyond the hulls at edges and corners, and the folded rest pose (where the simulator reports no contact
#: between the arm's own links) would otherwise read as five overlapping link pairs (base-link2 by 17.8 mm). The world
#: (table, the robot's rear arms) is checked with the spheres as they are.
SELF_COLLISION_BUFFER_M = -0.01


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _origin(element) -> np.ndarray:
    origin = element.find("origin")
    t = np.eye(4)
    if origin is not None:
        t[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        t[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")).as_matrix()
    return t


def check_chains_match(root) -> None:
    """The fl_ and fr_ chains have the same joint origins, axes, types and limits from their base links on."""
    joints = {j.get("name"): j for j in root.findall("joint")}
    names = [f"joint{i}" for i in range(1, 9)]
    for name in names + ["camera_joint"]:
        left = joints["left_camera_joint" if name == "camera_joint" else f"fl_{name}"]
        right = joints["right_camera_joint" if name == "camera_joint" else f"fr_{name}"]
        assert left.get("type") == right.get("type"), name
        assert np.allclose(_origin(left), _origin(right), atol=1e-9), name
        for tag in ("axis", "limit"):
            a, b = left.find(tag), right.find(tag)
            assert (a is None) == (b is None), (name, tag)
            if a is not None:
                assert a.attrib == b.attrib, (name, tag)


def extract_arm(source: Path) -> ET.ElementTree:
    root = ET.parse(source).getroot()
    check_chains_match(root)
    arm = ET.Element("robot", {"name": "aloha_agilex_front_arm"})
    for link in root.findall("link"):
        if link.get("name") not in LINKS:
            continue
        copy = ET.fromstring(ET.tostring(link))
        copy.set("name", LINKS[link.get("name")])
        for mesh in copy.iter("mesh"):
            mesh.set("filename", "meshes/" + Path(mesh.get("filename")).name)
        arm.append(copy)
    for joint in root.findall("joint"):
        if joint.get("name") not in JOINTS:
            continue
        copy = ET.fromstring(ET.tostring(joint))
        copy.set("name", JOINTS[joint.get("name")])
        copy.find("parent").set("link", LINKS[copy.find("parent").get("link")])
        copy.find("child").set("link", LINKS[copy.find("child").get("link")])
        limits = ARM_LIMITS.get(copy.get("name"))
        if limits is not None:
            copy.find("limit").set("lower", f"{limits[0]:g}")
            copy.find("limit").set("upper", f"{limits[1]:g}")
        arm.append(copy)
    ET.indent(arm, space="  ")
    return ET.ElementTree(arm)


def hull_vertices(entry: dict) -> np.ndarray:
    """The link's collision geometry as points in the link frame: hull vertices, or a box's corners and faces."""
    points = []
    for shape in entry["shapes"]:
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(shape["local_pose"][3:], scalar_first=True).as_matrix()
        pose[:3, 3] = shape["local_pose"][:3]
        if "vertices" in shape:
            local = np.asarray(shape["vertices"], float)
        else:
            half = np.asarray(shape["half_size"], float)
            axes = [np.linspace(-h, h, max(2, int(math.ceil(2 * h / SURFACE_SPACING_M)) + 1)) for h in half]
            grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
            local = grid[np.any(np.isclose(np.abs(grid), half), axis=1)]
        points.append(local @ pose[:3, :3].T + pose[:3, 3])
    return np.vstack(points)


def _barycentric(n: int) -> np.ndarray:
    i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    keep = (i + j) <= n
    return np.stack([i[keep], j[keep]], axis=1) / n


def surface_samples(vertices: np.ndarray, spacing: float = SURFACE_SPACING_M) -> tuple[np.ndarray, ConvexHull]:
    hull = ConvexHull(vertices)
    samples = [vertices[hull.vertices]]
    for simplex in hull.simplices:
        a, b, c = vertices[simplex]
        n = max(1, int(math.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / spacing)))
        w = _barycentric(n)
        samples.append(a + np.outer(w[:, 0], b - a) + np.outer(w[:, 1], c - a))
    return np.unique(np.round(np.vstack(samples), 7), axis=0), hull


def fit_spheres(vertices: np.ndarray, limit: int) -> list[dict]:
    """At most ``limit`` spheres covering the convex hull of ``vertices``: every surface sample lies inside one.

    Greedy set cover: a candidate sphere sits at an interior grid point c (COVER_GRID_M) with radius d(c) + slack,
    d(c) the distance from c to the nearest hull face, so that it reaches at most ``slack`` beyond any face; the
    candidate covering the most uncovered samples (every COVER_SPACING_M) is taken until all are covered. The slack
    starts at 3 mm and grows by 1 mm until ``limit`` spheres suffice. Each sample of the dense surface (every
    SURFACE_SPACING_M) then goes to the chosen sphere that holds it with the most room (or, outside them all, to the
    nearest), and each sphere's radius is the farthest of its samples plus SPHERE_MARGIN_M.
    """
    hull = ConvexHull(vertices)
    coarse, _ = surface_samples(vertices, COVER_SPACING_M)
    lo, hi = vertices.min(0), vertices.max(0)
    axes = [np.arange(l, h + COVER_GRID_M / 2, COVER_GRID_M) for l, h in zip(lo, hi)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    depth = -np.max(grid @ hull.equations[:, :3].T + hull.equations[:, 3], axis=1)
    candidates, depth = grid[depth > 0], depth[depth > 0]
    if not len(candidates):  # thinner than the grid: centres on the surface
        candidates, depth = coarse, np.zeros(len(coarse))
    tree = cKDTree(coarse)
    slack = 0.003
    while True:
        rows = tree.query_ball_point(candidates, depth + slack)
        lengths = np.fromiter((len(r) for r in rows), int, len(rows))
        cover = csr_matrix((np.ones(int(lengths.sum()), np.float32),
                            np.concatenate([np.asarray(r, int) for r in rows if len(r)] or [np.zeros(0, int)]),
                            np.r_[0, np.cumsum(lengths)]), shape=(len(candidates), len(coarse)))
        uncovered = np.ones(len(coarse), np.float32)
        chosen = []
        while uncovered.any() and len(chosen) < limit:
            gains = cover @ uncovered
            best = int(np.argmax(gains))
            if gains[best] <= 0:
                break
            chosen.append(best)
            uncovered[cover[best].indices] = 0.0
        if not uncovered.any():
            break
        slack += 0.001
    centres = candidates[chosen]
    surface, _ = surface_samples(vertices)
    d = cdist(surface, centres)
    radius = (depth[chosen] + slack)[None]
    room = np.where(d <= radius, d - radius, np.inf)
    labels = np.where(np.isfinite(room).any(axis=1), np.argmin(room, axis=1), np.argmin(d - radius, axis=1))
    out = []
    for k in range(len(chosen)):
        members = d[labels == k, k]
        if len(members):
            out.append({"center": [round(float(x), 6) for x in centres[k]],
                        "radius": round(float(members.max() + SPHERE_MARGIN_M), 6)})
    return out


def coverage(vertices: np.ndarray, spheres: list[dict]) -> float:
    """Largest distance (m) by which a surface sample lies outside every sphere (<= 0: covered)."""
    surface, _ = surface_samples(vertices)
    centres = np.asarray([s["center"] for s in spheres])
    radii = np.asarray([s["radius"] for s in spheres])
    return float(np.max(np.min(cdist(surface, centres) - radii[None], axis=1)))


def overshoot(vertices: np.ndarray, spheres: list[dict]) -> float:
    """Largest distance (m) a sphere reaches beyond the hull (the cover's looseness)."""
    hull = ConvexHull(vertices)
    worst = 0.0
    directions = Rotation.random(200, random_state=0).apply([1.0, 0.0, 0.0])
    for s in spheres:
        points = np.asarray(s["center"]) + s["radius"] * directions
        worst = max(worst, float(np.max(points @ hull.equations[:, :3].T + hull.equations[:, 3])))
    return worst


def curobo_config(spheres: dict) -> dict:
    names = list(LINKS.values())
    return {"robot_cfg": {"kinematics": {
        "format_version": 2.0, "urdf_path": URDF_OUT.name, "asset_root_path": ".", "base_link": "base_link",
        "tool_frames": ["link6"], "collision_link_names": names, "collision_spheres": spheres,
        "collision_sphere_buffer": 0.0, "self_collision_ignore": SELF_COLLISION_IGNORE,
        "self_collision_buffer": {name: SELF_COLLISION_BUFFER_M for name in names},
        "lock_joints": {"joint7": FINGER_LOCK_M, "joint8": FINGER_LOCK_M}, "mesh_link_names": [],
        "use_global_cumul": True,
        "cspace": {"joint_names": [f"joint{i}" for i in range(1, 7)], "default_joint_position": [0.0] * 6,
                   "cspace_distance_weight": [1.0] * 6, "null_space_weight": [1.0] * 6,
                   "max_acceleration": 10.0, "max_jerk": 500.0}}},
        "planner": {"frame_bias": [0.0, 0.0, 0.0]}}


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--urdf", default=str(SOURCE_URDF))
    parser.add_argument("--keep-spheres", action="store_true", help="Reuse aloha_collision_spheres.json (it is "
                        "deterministic; the fit takes a few minutes).")
    args = parser.parse_args(argv)
    source = Path(args.urdf)
    extract_arm(source).write(URDF_OUT, encoding="utf-8", xml_declaration=True)
    hulls = json.loads(HULLS.read_text())["links"]
    spheres, report = {}, {}
    kept = json.loads(SPHERES_OUT.read_text()) if args.keep_spheres else {}
    for src, name in LINKS.items():
        vertices = hull_vertices(hulls[src])
        spheres[name] = kept.get(name) or fit_spheres(vertices, SPHERE_COUNT[name])
        report[name] = {"spheres": len(spheres[name]), "uncovered_mm": round(1000 * coverage(vertices, spheres[name]), 3),
                        "overshoot_mm": round(1000 * overshoot(vertices, spheres[name]), 1)}
    SPHERES_OUT.write_text(json.dumps(spheres, indent=1) + "\n")
    with open(CUROBO_OUT, "w") as handle:
        handle.write("# Generated by robotwin/robot/make_aloha_arm.py from RoboTwin 2.0's aloha-agilex description "
                     "(see provenance.json).\n")
        yaml.safe_dump(curobo_config(spheres), handle, sort_keys=False)
    provenance = {
        "aloha_arm.urdf": {"source": str(source), "source_sha256": sha256(source),
                           "change": "the fl_ chain (identical to fr_ from the base link on) extracted as one arm: "
                                     "fl_base_link -> base_link, fl_link1..8 -> link1..8, left_camera -> camera; joint "
                                     "names fl_joint1..8 -> joint1..8, left_camera_joint -> camera_joint; origins, axes "
                                     "and finger limits unchanged; arm joint limits " + json.dumps(ARM_LIMITS) +
                                     " (source: -10..10 for joints 1-6); mesh file names reduced to their base names "
                                     "(never loaded)"},
        "aloha_collision_spheres.json": {"source": "aloha_hulls.json (the simulator's cooked collision hulls, probe "
                                                   "2026-11-14)", "source_sha256": sha256(HULLS),
                                         "method": "per link: surface samples every 2 mm of the convex hull; greedy set "
                                                   "cover with spheres centred on a 4 mm interior grid, each reaching "
                                                   "at most a few mm beyond the hull; radius + 1 mm",
                                         "per_link": report},
        "aloha_curobo.yml": {"from": "aloha_arm.urdf and aloha_collision_spheres.json; self-collision pairs as RoboTwin's "
                                     "own curobo_left.yml for this robot, self-collision buffer -1 cm (as WorldRUA's "
                                     "X5A configuration); fingers locked at 45 mm; frame_bias 0"},
    }
    (HERE / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")
    return report


if __name__ == "__main__":
    for link, entry in main().items():
        print(link, entry)
