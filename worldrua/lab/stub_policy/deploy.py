# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/deploy.py.
# Changes: the same loop for a policy without a planner; the payload-free trial_end is sent from a finally block.
"""The stub's evaluation loop, the standard XPolicyLab one: observation in, a chunk of actions out.

The episode ends only where RoboDojo ends it (its task check or its step limit). The closing ``trial_end``
carries no verdict: the policy never learns whether the episode succeeded.
"""


def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    try:
        while not TASK_ENV.is_episode_end():
            model_client.call(func_name="update_obs", obs=TASK_ENV.get_obs())
            for action in model_client.call(func_name="get_action"):
                TASK_ENV.take_action(action)
                if TASK_ENV.is_episode_end():
                    break
    finally:
        try:
            model_client.call(func_name="trial_end", obs={})
        except Exception:  # noqa: BLE001 - the episode stands whether or not the notice arrived
            pass


def eval_one_episode_batch(TASK_ENV, model_client):
    if int(getattr(TASK_ENV, "num_envs", 1) or 1) != 1:
        raise ValueError("WorldRUA_stub drives one environment per policy server (eval_batch: false)")
    eval_one_episode(TASK_ENV, model_client)
