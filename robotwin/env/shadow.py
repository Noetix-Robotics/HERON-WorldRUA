"""RoboTwin's root as WorldRUA runs it: a shadow root of links into the checkout, with the robots' motion planner
files regenerated.

    python -m robotwin.env.shadow --root /mnt/sqh/rsi/robotwin/RoboTwin2 --checkout /mnt/sqh/workspace/RPent/data/RoboTwin2 \
        --embodiment aloha-agilex

RoboTwin's expert (the seed check of its evaluation) plans with cuRobo from ``assets/embodiments/<robot>/curobo*.yml``.
Those files hold absolute paths (``urdf_path``, ``collision_spheres``): the checkout's were written on another machine
and point nowhere. RoboTwin generates them from the ``*_tmp.yml`` templates (``scripts/update_embodiment_config_path.py``
replaces ``${ASSETS_PATH}``); the checkout is never modified, so the shadow root holds its own copies: the robot's
folder becomes a real folder of links into the checkout's, and each ``*_tmp.yml`` template gives its yml with the
checkout's path. :func:`check_planner_files` is what the driver runs before it builds a scene.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml


class PlannerFilesMissing(RuntimeError):
    """A robot's motion planner configuration names a file that does not exist."""


def planner_ymls(task_args: dict) -> list[Path]:
    """The cuRobo configuration files RoboTwin's ``Robot.set_planner`` reads for this run (relative to the root)."""
    out = []
    for side in ("left", "right"):
        path = Path(task_args[f"{side}_robot_file"]) / "curobo.yml"
        if task_args.get("dual_arm_embodied"):
            path = path.with_name(f"curobo_{side}.yml")
        out.append(path)
    return list(dict.fromkeys(out))


def check_planner_files(task_args: dict, root: Path | None = None) -> None:
    """Raise PlannerFilesMissing unless every planner configuration of the run exists and names existing files."""
    root = Path(root or os.getcwd())
    for relative in planner_ymls(task_args):
        path = root / relative
        if not path.is_file():
            raise PlannerFilesMissing(f"{path} is missing: python -m robotwin.env.shadow regenerates it")
        kinematics = (yaml.safe_load(path.read_text()) or {}).get("robot_cfg", {}).get("kinematics", {})
        for key in ("urdf_path", "collision_spheres"):
            value = kinematics.get(key)
            if isinstance(value, str) and not Path(value).is_file():
                raise PlannerFilesMissing(f"{path}: {key} {value} does not exist (stale absolute path): "
                                          "python -m robotwin.env.shadow regenerates the file")


def regenerate(root: Path, checkout: Path, embodiment: str) -> list[Path]:
    """Make ``root/assets/embodiments/<embodiment>`` a folder of links into the checkout's, with each template
    ``*_tmp.yml`` written out as its yml for the checkout's path; returns the files written."""
    source = Path(checkout) / "assets" / "embodiments" / embodiment
    target = Path(root) / "assets" / "embodiments" / embodiment
    if not source.is_dir():
        raise ValueError(f"no robot {embodiment!r} in {checkout}")
    templates = sorted(source.glob("*_tmp.yml"))
    generated = {t.name.replace("_tmp.yml", ".yml") for t in templates}
    staging = target.with_name(f".{embodiment}.new")
    staging.mkdir(parents=True, exist_ok=False)
    for entry in sorted(source.iterdir()):
        if entry.name not in generated:
            os.symlink(entry, staging / entry.name)
    written = []
    for template in templates:
        text = template.read_text().replace("${ASSETS_PATH}", str(checkout)).replace("$ASSETS_PATH", str(checkout))
        out = staging / template.name.replace("_tmp.yml", ".yml")
        out.write_text(text)
        written.append(target / out.name)
    if target.is_symlink():
        target.unlink()
    elif target.exists():
        target.rename(target.with_name(f".{embodiment}.old"))
    staging.rename(target)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True)
    parser.add_argument("--checkout", required=True)
    parser.add_argument("--embodiment", required=True)
    args = parser.parse_args(argv)
    for path in regenerate(Path(args.root), Path(args.checkout), args.embodiment):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
