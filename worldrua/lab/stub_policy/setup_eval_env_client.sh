#!/bin/bash
# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/setup_eval_env_client.sh.
# Changes: RoboDojo's scripts/eval_policy.sh is called directly with the standard client arguments; the evaluation
# environment is a virtualenv directory or a Python binary.
# The stub's client: RoboDojo's own scripts/eval_policy.sh with the standard XPolicyLab client arguments.
#   bench task ckpt env_cfg action seed gpu eval_env additional_info port [host]
set -euo pipefail
[[ $# -ge 10 ]] || { echo "usage: $0 bench task ckpt env_cfg action seed gpu eval_env info port [host]" >&2; exit 2; }
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
policy_name="$(basename "${SCRIPT_DIR}")"
if [[ -x "$8/bin/python" ]]; then PYTHON="$8/bin/python"; elif [[ -x "$8" && -f "$8" ]]; then PYTHON="$8"; else
    echo "[CLIENT] eval env not found: $8" >&2; exit 2; fi
export PATH="$(dirname "${PYTHON}"):${PATH}"
echo "[CLIENT] policy=${policy_name} task=$2 server=${11:-localhost}:${10} python=${PYTHON}"
exec bash "${BENCH_ROOT}/scripts/eval_policy.sh" --task_name "$2" --env_cfg_type "$4" --policy_name "${policy_name}" \
    --host "${11:-localhost}" --port "${10}" --protocol ws --eval_batch false --root_dir "${BENCH_ROOT}" \
    --device_id "$7" --additional_info "$9" --seed "$6"
