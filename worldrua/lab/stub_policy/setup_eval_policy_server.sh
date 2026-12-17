#!/bin/bash
# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/setup_eval_policy_server.sh.
# Changes: the debug branch only (XPolicyLab's setup_policy_server.py with the same overrides); the policy
# environment is a virtualenv directory or a Python binary; no supervisor.
# The stub's policy server: the standard XPolicyLab server arguments, no conda needed.
#   bench task ckpt env_cfg action seed gpu policy_env port [host]
set -euo pipefail
[[ $# -ge 9 ]] || { echo "usage: $0 bench task ckpt env_cfg action seed gpu policy_env port [host]" >&2; exit 2; }
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
policy_name="$(basename "${SCRIPT_DIR}")"
[[ "$1" == RoboDojo && "$4" == arx_x5 && "$5" == joint ]] || { echo "supported: RoboDojo / arx_x5 / joint" >&2; exit 2; }
# <policy_env>: a virtualenv directory or a Python binary.
if [[ -x "$8/bin/python" ]]; then PYTHON="$8/bin/python"; elif [[ -x "$8" && -f "$8" ]]; then PYTHON="$8"; else
    echo "[SERVER] policy env not found: $8" >&2; exit 2; fi
echo "[SERVER] policy=${policy_name} task=$2 port=$9 python=${PYTHON}"
exec env PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore::UserWarning \
    PYTHONPATH="${BENCH_ROOT}:${XPL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" CUDA_VISIBLE_DEVICES="$7" \
    "${PYTHON}" "${XPL_ROOT}/setup_policy_server.py" --config_path "${SCRIPT_DIR}/deploy.yml" --overrides \
        port="$9" host="${10:-localhost}" bench_name="$1" task_name="$2" ckpt_name="$3" env_cfg_type="$4" \
        seed="$6" policy_name="${policy_name}" action_type="$5" gpu_id="$7"
