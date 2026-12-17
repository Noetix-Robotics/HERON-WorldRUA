"""Freeze a WorldRUA commit and build a RoboDojo evaluation root that runs it.

    python -m worldrua.lab.install freeze --commit C [--name N]
    python -m worldrua.lab.install root --frozen N [--name R] [--policy-dir robodojo/policy] [--policy-name WorldRUA]
    python -m worldrua.lab.install all --commit C [--name N] [--policy-dir ...] [--policy-name ...]
    python -m worldrua.lab.install check --root R

``freeze``: ``git -C /mnt/sqh/workspace/RPent-RSI/WorldRUA worktree add --detach
/root/ext/worldrua_runs/frozen/<N> <C>``, checked clean at ``C``, then made read-only (write bits off; root
ignores them, so every run checks the tree is still clean at its commit). Recorded in ``frozen/<N>.json``.

``root``: an evaluation root ``/root/ext/worldrua_runs/roots/<R>``, as /mnt/sqh/rsi/exp/it5-xpl/make_eval_root.sh
builds one for RPent's adapter: a clone of the RoboDojo checkout at c3af1ac (the official main of 2026-11-20, which
sends the official task description with every observation; read only, never a worktree of it), the XPolicyLab of
/mnt/sqh/rsi/robodojo_xpl_30a057ce (the official main of 2026-11-21, without other policies), links to RoboDojo's Assets,
.venv and third_party/{IsaacLab,curobo}, and the policy shell of the frozen tree (``robodojo/policy``) linked
as ``XPolicyLab/policy/WorldRUA``. ``scripts/eval_policy.sh`` gets the development hosts' opt-in line for extra
Kit settings (none unless ROBODOJO_KIT_EXTRA_ARGS is set); the change stays uncommitted in the root's clone
and is recorded in ``roots/<R>.json``.

``check``: the root's links, its frozen tree (clean at its commit) and its manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from worldrua.lab import book

REPO = Path("/mnt/sqh/workspace/RPent-RSI/WorldRUA")
RUNS = Path("/root/ext/worldrua_runs")
ROBODOJO = Path("/mnt/sqh/workspace/RoboDojo")
#: The official RoboDojo main of 2026-11-20: detailed instructions in the observation, the instruction and checker
#: fixes of 11-15 to 11-20.
ROBODOJO_COMMIT = "c3af1ac"
#: An export of the official XPolicyLab main of 2026-11-21 (30a057ce) with the reference policy only.
XPL_BASE = Path("/mnt/sqh/rsi/robodojo_xpl_30a057ce")
#: What of the XPolicyLab base is not copied (the base holds the reference policy only).
XPL_EXCLUDE = ("__pycache__",)
POLICY_DIR = "robodojo/policy"
POLICY_NAME = "WorldRUA"
SHELL_FILES = ("setup_eval_policy_server.sh", "setup_eval_env_client.sh", "deploy.yml", "deploy.py", "model.py")
KIT_OLD = 'for ext in "${KIT_ENABLE_EXTS[@]}"; do\n  KIT_ARGS+=" --enable ${ext}"\ndone\n'
KIT_NEW = KIT_OLD + (
    "# WorldRUA development hosts only (not upstream): extra Kit settings, none unless set, e.g.\n"
    "# ROBODOJO_KIT_EXTRA_ARGS=--/rtx/verifyDriverVersion/enabled=false on a driver Kit does not certify.\n"
    'KIT_ARGS+="${ROBODOJO_KIT_EXTRA_ARGS:+ ${ROBODOJO_KIT_EXTRA_ARGS}}"\n'
)


class InstallError(RuntimeError):
    pass


def link_runtime(tree: Path, runs: Path = RUNS, policy_dir: str = POLICY_DIR) -> str | None:
    """Link this machine's planner environment and codex program into a tree's policy shell as ``runtime``.

    The shell's deploy.yml names both by a path under its own ``runtime/`` folder, which ``install.sh`` fills on a
    machine that has nothing yet. The development hosts keep one copy for every tree in ``<runs>/runtime``
    (``planner-env`` and ``codex-0.170.0``). Nothing is linked when the machine has no such folder, when the shell
    already has one, or when the shell does not ignore ``runtime`` (an older commit that names absolute paths)."""
    runtime, shell = Path(runs) / "runtime", Path(tree) / policy_dir
    ignore = shell / ".gitignore"
    if not runtime.is_dir() or not shell.is_dir() or (shell / "runtime").exists() or (shell / "runtime").is_symlink():
        return None
    if not ignore.is_file() or "/runtime" not in ignore.read_text().split():
        return None
    (shell / "runtime").symlink_to(runtime)
    return str(runtime)


def run(command: list[str], **kwargs: Any) -> str:
    result = subprocess.run(command, capture_output=True, text=True, **kwargs)  # noqa: S603
    if result.returncode != 0:
        raise InstallError(f"{' '.join(command)}: exit {result.returncode}: {result.stderr.strip()[-600:]}")
    return result.stdout


def git(repo: Path, *args: str) -> str:
    return run(["git", "-C", str(repo), "-c", "gc.auto=0", *args]).strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_read_only(path: Path) -> None:
    """Write bits off every file and directory under ``path`` (symlinks untouched)."""
    for folder, dirs, files in os.walk(path, topdown=False):
        for name in files:
            target = Path(folder) / name
            if not target.is_symlink():
                mode = target.lstat().st_mode
                target.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        for name in dirs:
            target = Path(folder) / name
            if not target.is_symlink():
                target.chmod(target.lstat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    path.chmod(path.lstat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def frozen_problems(tree: Path) -> list[str]:
    """What is wrong with a frozen tree: not at its recorded commit, or not clean."""
    tree = Path(tree)
    record = book.read_json(tree.parent / f"{tree.name}.json")
    if not isinstance(record, dict) or not record.get("commit"):
        return [f"{tree}: no frozen record {tree.parent / (tree.name + '.json')}"]
    problems = []
    try:
        head = git(tree, "rev-parse", "HEAD")
        dirty = git(tree, "status", "--porcelain", "--untracked-files=all")
    except InstallError as error:
        return [f"{tree}: {error}"]
    if head != record["commit"]:
        problems.append(f"{tree}: HEAD {head[:12]} is not the frozen commit {record['commit'][:12]}")
    if dirty:
        problems.append(f"{tree}: changed since it was frozen: {dirty.splitlines()[:5]}")
    return problems


def freeze(commit: str, name: str | None = None, repo: Path = REPO, runs: Path = RUNS) -> Path:
    full = git(repo, "rev-parse", "--verify", f"{commit}^{{commit}}")
    name = name or f"worldrua-{full[:7]}"
    if not name.replace("-", "").replace("_", "").replace(".", "").isalnum():
        raise InstallError(f"bad name {name!r}")
    dest = runs / "frozen" / name
    record_path = runs / "frozen" / f"{name}.json"
    if dest.exists():
        record = book.read_json(record_path) or {}
        if record.get("commit") != full:
            raise InstallError(f"{dest} exists and is not a frozen tree of {full[:12]}")
        problems = frozen_problems(dest)
        if problems:
            raise InstallError("; ".join(problems))
        print(f"frozen tree {dest} at {full[:12]} (there already)")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    git(repo, "worktree", "add", "--detach", str(dest), full)
    head = git(dest, "rev-parse", "HEAD")
    dirty = git(dest, "status", "--porcelain", "--untracked-files=all")
    if head != full or dirty:
        raise InstallError(f"{dest}: not a clean checkout of {full[:12]} (HEAD {head[:12]}, changes {dirty[:200]})")
    subject = git(repo, "log", "-1", "--format=%s", full)
    runtime = link_runtime(dest, runs)
    book.write_json(record_path, {"name": name, "commit": full, "subject": subject, "repo": str(repo),
                                  "path": str(dest), "made": time.strftime("%Y-%m-%dT%H:%M:%S"), "runtime": runtime})
    make_read_only(dest)
    print(f"frozen tree {dest} at {full[:12]} ({subject})")
    return dest


def patch_eval_policy(text: str) -> str:
    """eval_policy.sh with the opt-in line for extra Kit settings (exactly one insertion point)."""
    if KIT_NEW in text:
        return text
    if text.count(KIT_OLD) != 1:
        raise InstallError("scripts/eval_policy.sh: the Kit extension loop is not where make_eval_root.sh expects it")
    return text.replace(KIT_OLD, KIT_NEW)


def make_root(frozen: Path, name: str | None = None, policy_dir: str = POLICY_DIR, policy_name: str = POLICY_NAME,
              runs: Path = RUNS, robodojo: Path = ROBODOJO, xpl_base: Path = XPL_BASE) -> Path:
    frozen = Path(frozen)
    if not frozen.is_absolute():
        frozen = runs / "frozen" / frozen
    problems = frozen_problems(frozen)
    if problems:
        raise InstallError("; ".join(problems))
    record = book.read_json(frozen.parent / f"{frozen.name}.json")
    shell = frozen / policy_dir
    missing = [f for f in SHELL_FILES if not (shell / f).is_file()]
    if missing:
        raise InstallError(f"{shell}: not a policy shell (missing {', '.join(missing)})")
    name = name or frozen.name
    dest = runs / "roots" / name
    if dest.exists():
        raise InstallError(f"{dest} exists")
    dest.parent.mkdir(parents=True, exist_ok=True)
    run(["git", "-c", "gc.auto=0", "clone", "-q", "--no-hardlinks", "--no-checkout", str(robodojo), str(dest)])
    git(dest, "checkout", "-q", "--detach", ROBODOJO_COMMIT)
    for empty in ("XPolicyLab", "third_party/IsaacLab", "third_party/curobo"):
        (dest / empty).rmdir()
    (dest / "XPolicyLab").mkdir()
    excludes = [f"--exclude={item}" for item in XPL_EXCLUDE]
    packer = subprocess.Popen(["tar", *excludes, "-cf", "-", "."], cwd=str(xpl_base / "XPolicyLab"),  # noqa: S603,S607
                              stdout=subprocess.PIPE)
    unpacked = subprocess.run(["tar", "-xf", "-"], cwd=str(dest / "XPolicyLab"), stdin=packer.stdout,  # noqa: S603,S607
                              capture_output=True)
    packer.stdout.close()
    if packer.wait() != 0 or unpacked.returncode != 0:
        raise InstallError(f"copying {xpl_base / 'XPolicyLab'} failed: {unpacked.stderr.decode()[-400:]}")
    for link, target in (("Assets", robodojo / "Assets"), (".venv", robodojo / ".venv"),
                         ("third_party/IsaacLab", robodojo / "third_party" / "IsaacLab"),
                         ("third_party/curobo", robodojo / "third_party" / "curobo")):
        (dest / link).symlink_to(target)
    policy_link = dest / "XPolicyLab" / "policy" / policy_name
    if policy_link.exists() or policy_link.is_symlink():
        raise InstallError(f"{policy_link} exists in the XPolicyLab base")
    policy_link.symlink_to(shell)
    script = dest / "scripts" / "eval_policy.sh"
    script.write_text(patch_eval_policy(script.read_text()))
    xpl_commit = (dest / "XPolicyLab" / ".xpolicylab_commit").read_text().strip() \
        if (dest / "XPolicyLab" / ".xpolicylab_commit").is_file() else None
    manifest = {
        "name": name, "path": str(dest), "frozen": str(frozen), "commit": record["commit"],
        "robodojo": str(robodojo), "robodojo_commit": git(dest, "rev-parse", "HEAD"),
        "xpolicylab": str(xpl_base / "XPolicyLab"), "xpolicylab_commit": xpl_commit,
        "policy_name": policy_name, "policy_dir": policy_dir, "policy_link": str(shell),
        "patched": {"scripts/eval_policy.sh": sha256(script)}, "made": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    book.write_json(runs / "roots" / f"{name}.json", manifest)
    entries = sum(1 for _ in dest.rglob("*"))
    print(f"evaluation root {dest}: {policy_name} -> {shell} (commit {record['commit'][:12]}, {entries} entries)")
    return dest


def root_problems(root: Path) -> list[str]:
    root = Path(root)
    manifest = book.read_json(root.parent / f"{root.name}.json")
    if not isinstance(manifest, dict):
        return [f"{root}: no manifest {root.parent / (root.name + '.json')}"]
    problems = []
    for link in ("Assets", ".venv", "third_party/IsaacLab", "third_party/curobo"):
        if not (root / link).exists():
            problems.append(f"{root / link} does not resolve")
    policy = root / "XPolicyLab" / "policy" / manifest["policy_name"]
    frozen = Path(manifest["frozen"]).resolve()
    if not policy.resolve().is_relative_to(frozen):
        problems.append(f"{policy} links to {policy.resolve()}, not into {frozen}")
    missing = [f for f in SHELL_FILES if not (policy / f).is_file()]
    if missing:
        problems.append(f"{policy}: missing {', '.join(missing)}")
    script = root / "scripts" / "eval_policy.sh"
    if not script.is_file() or sha256(script) != manifest.get("patched", {}).get("scripts/eval_policy.sh"):
        problems.append(f"{script} differs from the installed one")
    problems += frozen_problems(frozen)
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--commit", required=True)
    f.add_argument("--name")
    r = sub.add_parser("root")
    r.add_argument("--frozen", required=True, help="A frozen tree (its name under frozen/ or a path).")
    a = sub.add_parser("all")
    a.add_argument("--commit", required=True)
    for p in (r, a):
        p.add_argument("--name")
        p.add_argument("--policy-dir", default=POLICY_DIR, help="The policy shell, relative to the frozen tree.")
        p.add_argument("--policy-name", default=POLICY_NAME, help="Its name under XPolicyLab/policy/.")
    c = sub.add_parser("check")
    c.add_argument("--root", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "freeze":
            freeze(args.commit, args.name)
        elif args.command == "root":
            make_root(Path(args.frozen), args.name, args.policy_dir, args.policy_name)
        elif args.command == "all":
            make_root(freeze(args.commit, args.name), args.name, args.policy_dir, args.policy_name)
        else:
            problems = root_problems(Path(args.root))
            for problem in problems:
                print(problem)
            print("ok" if not problems else f"{len(problems)} problem(s)")
            return 0 if not problems else 1
    except InstallError as error:
        print(f"install: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
