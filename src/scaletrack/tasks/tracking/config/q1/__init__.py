"""Gymnasium registration for the Q1 ScaleBFM task."""

import gymnasium as gym


gym.register(
    id="Q1-BFM-Transformer-Tracking-SuperMimic",
    entry_point="scaletrack.tasks.tracking.supermimic.env:SuperMimicTrackingEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:Q1BFMTrackingSuperMimicEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agent_cfg:Q1BFMTransformerSuperMimicRunnerCfg",
    },
)
