"""The installer: freezing a commit read-only, the frozen-tree check, the eval_policy.sh patch."""

import os
import stat
import subprocess

import pytest

from worldrua.lab import install


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture()
def repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / "robodojo" / "policy").mkdir(parents=True)
    for name in install.SHELL_FILES:
        (repo / "robodojo" / "policy" / name).write_text("# shell\n")
    (repo / "README.md").write_text("x\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "first")
    return repo


def test_freeze_is_read_only_and_checked(tmp_path, repo):
    runs = tmp_path / "runs"
    commit = git(repo, "rev-parse", "HEAD")
    tree = install.freeze(commit[:7], "t1", repo=repo, runs=runs)
    assert tree == runs / "frozen" / "t1"
    record = install.book.read_json(runs / "frozen" / "t1.json")
    assert record["commit"] == commit and record["subject"] == "first"
    mode = (tree / "README.md").stat().st_mode
    assert not mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
    assert not tree.stat().st_mode & stat.S_IWUSR
    assert install.frozen_problems(tree) == []
    assert install.freeze(commit, "t1", repo=repo, runs=runs) == tree  # there already: the same tree
    (tree / "README.md").chmod(0o644)
    (tree / "README.md").write_text("changed\n")
    assert any("changed since it was frozen" in p for p in install.frozen_problems(tree))
    with pytest.raises(install.InstallError):
        install.freeze(commit, "t1", repo=repo, runs=runs)
    git(repo, "commit", "-q", "--allow-empty", "-m", "second")
    with pytest.raises(install.InstallError, match="not a frozen tree"):
        install.freeze("HEAD", "t1", repo=repo, runs=runs)
    for path, dirs, files in os.walk(tree):  # let the temporary folder go
        os.chmod(path, 0o755)


def test_a_frozen_tree_gets_the_machines_runtime_when_its_shell_ignores_one(tmp_path, repo):
    """The shell's deploy.yml names the planner environment and the codex program under its own runtime/ folder."""
    runs = tmp_path / "runs"
    (runs / "runtime" / "codex-0.170.0" / "bin").mkdir(parents=True)
    old = install.freeze(git(repo, "rev-parse", "HEAD"), "old", repo=repo, runs=runs)
    assert not (old / "robodojo" / "policy" / "runtime").exists()  # a commit that does not ignore runtime: untouched
    (repo / "robodojo" / "policy" / ".gitignore").write_text("/runtime\n/runs\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "the shell ignores runtime")
    new = install.freeze(git(repo, "rev-parse", "HEAD"), "new", repo=repo, runs=runs)
    link = new / "robodojo" / "policy" / "runtime"
    assert link.is_symlink() and link.resolve() == (runs / "runtime").resolve()
    assert install.frozen_problems(new) == []  # the link is ignored: the tree is still clean at its commit
    assert install.book.read_json(runs / "frozen" / "new.json")["runtime"] == str(runs / "runtime")
    for tree in (old, new):
        for path, dirs, files in os.walk(tree):
            os.chmod(path, 0o755)


def test_eval_policy_patch():
    text = "x\n" + install.KIT_OLD + "y\n"
    patched = install.patch_eval_policy(text)
    assert install.KIT_NEW in patched and patched.count("ROBODOJO_KIT_EXTRA_ARGS") == 3
    assert install.patch_eval_policy(patched) == patched
    with pytest.raises(install.InstallError):
        install.patch_eval_policy("no loop here\n")


@pytest.mark.skipif(not (install.ROBODOJO / "scripts" / "eval_policy.sh").is_file(), reason="RoboDojo not here")
def test_patch_applies_to_the_pinned_robodojo():
    text = subprocess.run(["git", "-C", str(install.ROBODOJO), "show", f"{install.ROBODOJO_COMMIT}:scripts/eval_policy.sh"],
                          check=True, capture_output=True, text=True).stdout
    assert install.KIT_NEW in install.patch_eval_policy(text)
