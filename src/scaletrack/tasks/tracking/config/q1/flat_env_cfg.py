"""Q1 adapts the G1 masked-control task to 22 joints and rigid hand tracking frames."""

from isaaclab.utils import configclass

from scale_bfm_plus.q1_spec import Q1_TRACKED_BODY_NAMES
from scaletrack.robots.q1 import (
    Q1_ACTION_SCALE,
    Q1_HAND_BODIES,
    Q1_KINEMATICS_XML,
    hand_tracking_frames,
    q1_articulation_cfg,
)
from scaletrack.tasks.tracking.supermimic.env_cfg import G1BFMTrackingSuperMimicEnvCfg


@configclass
class Q1BFMTrackingSuperMimicEnvCfg(G1BFMTrackingSuperMimicEnvCfg):
    kinematics_xml_path: str = str(Q1_KINEMATICS_XML)

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = q1_articulation_cfg()
        self.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/.*"
        self.actions.joint_pos.scale = Q1_ACTION_SCALE
        self.commands.motion.body_names = list(Q1_TRACKED_BODY_NAMES)
        replacements = {"left_wrist_yaw_link": "left_hand_mocap", "right_wrist_yaw_link": "right_hand_mocap"}
        self.commands.motion.mode_candidates = {
            mode: [replacements.get(link, link) for link in links]
            for mode, links in self.commands.motion.mode_candidates.items()
        }
        self.commands.motion.virtual_tracking_frames = hand_tracking_frames()
        self.events.hand_mass.params["asset_cfg"].body_names = list(Q1_HAND_BODIES)
