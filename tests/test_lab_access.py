"""Unit tests for API / account / scripted model-access CLI flags across WorldRUA lab & batch runners."""
from __future__ import annotations

from pathlib import Path

from libero_pro import batch as lp_batch
from libero_pro import lab as lp_lab
from robocasa import batch as rc_batch
from robocasa import lab as rc_lab
from robotwin import batch as tw_batch
from robotwin import lab as tw_lab
from robovolo import batch as rv_batch
from robovolo import lab as rv_lab
from worldrua.lab import access

SECRET = "sk-unit-test-secret-never-logged"


def test_access_validation_and_secret_safe_forwarding(tmp_path: Path):
    key_file = tmp_path / "api_key.txt"
    key_file.write_text(SECRET + "\n")

    parser = lp_batch.build_parser()
    # Ambiguous (both account and API) -> refused
    both = parser.parse_args(
        ["--root", "/r", "--label", "v1", "--gpus", "0", "--codex-home", "/h/a", "--api-key-file", str(key_file)]
    )
    ok, _ = access.validate_access(both, {})
    assert not ok

    # Missing key -> refused
    no_key = parser.parse_args(["--root", "/r", "--label", "v1", "--gpus", "0", "--api"])
    ok, reason = access.validate_access(no_key, {})
    assert not ok and "WORLDRUA_API_KEY" in reason

    # Valid --api-key-file -> passes key file path (never the raw secret!)
    valid = parser.parse_args(
        [
            "--root",
            "/r",
            "--label",
            "v1",
            "--gpus",
            "0",
            "--api-key-file",
            str(key_file),
            "--api-base-url",
            "https://www.astorieai.com/v1",
            "--api-model",
            "gpt-6.2-astra",
        ]
    )
    ok, _ = access.validate_access(valid, {})
    assert ok and access.uses_api(valid) and access.access_tag(valid) == "api"
    sv = access.server_access_variables(valid, {})
    assert sv["WORLDRUA_MODEL_ACCESS"] == "api"
    assert sv["WORLDRUA_API_KEY_FILE"] == str(key_file.resolve())
    assert SECRET not in str(sv)
    fwd = access.forward_access_cli(valid)
    assert "--api" in fwd and str(key_file.resolve()) in fwd and SECRET not in " ".join(fwd)


def test_all_four_batch_and_lab_parsers_accept_api_key_file(tmp_path: Path):
    key_file = tmp_path / "api_key.txt"
    key_file.write_text(SECRET + "\n")

    lp_args = lp_batch.build_parser().parse_args(
        ["--root", "/r", "--label", "v1", "--gpus", "0", "--api-key-file", str(key_file)]
    )
    assert "--api-key-file" in lp_batch.lab_command(lp_args, "libero_spatial_task", 0, 0, "0", 3)

    rc_args = rc_batch.build_parser().parse_args(
        ["--root", "/r", "--label", "v1", "--gpus", "0", "--api-key-file", str(key_file)]
    )
    assert "--api-key-file" in rc_batch.lab_command(rc_args, "OpenDrawer", "target", 1, "0", 2)

    rv_args = rv_batch.build_parser().parse_args(
        ["--root", "/r", "--label", "v1", "--gpus", "0", "--api-key-file", str(key_file)]
    )
    assert "--api-key-file" in rv_batch.lab_command(rv_args, "BananaInBowlTask", 0, "0", 2)

    tw_args = tw_batch.build_parser().parse_args(
        ["--root", "/r", "--label", "v1", "--gpus", "0", "--api-key-file", str(key_file)]
    )
    assert "--api-key-file" in tw_batch.lab_command(tw_args, "place_fan", "demo_clean", 0, 0, "0", 2)

    for mod, base_argv in (
        (lp_lab, ["--root", "/r", "--label", "v1", "--suite", "libero_spatial_task", "--task-id", "0", "--gpu", "0"]),
        (rc_lab, ["--root", "/r", "--label", "v1", "--task", "OpenDrawer", "--gpu", "0"]),
        (rv_lab, ["--root", "/r", "--label", "v1", "--task", "BananaInBowlTask", "--gpu", "0"]),
        (tw_lab, ["--root", "/r", "--label", "v1", "--task", "place_fan", "--seed", "0", "--gpu", "0"]),
    ):
        parsed = mod.build_parser().parse_args([*base_argv, "--api-key-file", str(key_file)])
        assert access.validate_access(parsed, {})[0]
