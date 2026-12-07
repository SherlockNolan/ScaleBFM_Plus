"""Keep the masked BFM transformer and SuperMimic optimization recipe on Q1."""

from isaaclab.utils import configclass

from scaletrack.tasks.tracking.config.g1_29dof.agents.rsl_rl_supermimic_cfg import (
    G1BFMTransformerSuperMimicRunnerCfg,
)


@configclass
class Q1BFMTransformerSuperMimicRunnerCfg(G1BFMTransformerSuperMimicRunnerCfg):
    experiment_name = "q1_bfm_supermimic"

    def __post_init__(self):
        super().__post_init__()
        self.supermimic["ppo_critic_obs_shapes"]["critic"] = [3, 252]
