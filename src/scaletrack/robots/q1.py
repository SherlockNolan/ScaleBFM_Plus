"""Q1 articulation and tracking frames shared by the BFM task and its world model."""

from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from scaletrack.assets import ASSET_DIR

Q1_ASSET_DIR = Path(ASSET_DIR) / "robots" / "q1"
Q1_KINEMATICS_XML = Q1_ASSET_DIR / "q1_contact_v2.xml"
Q1_ACTION_SCALE = 0.25

Q1_HAND_BODIES = ("left_elbow_link", "right_elbow_link")


def hand_tracking_frames() -> dict[str, tuple[str, tuple[float, float, float]]]:
    """Read the massless end-effector markers used by the source motion dataset."""
    root = ET.parse(Q1_KINEMATICS_XML)
    frames = {}
    for side, parent in zip(("left", "right"), Q1_HAND_BODIES):
        name = f"{side}_hand_mocap"
        marker = root.find(f".//body[@name='{parent}']/body[@name='{name}']")
        if marker is None or "quat" in marker.attrib or marker.find("joint") is not None:
            raise ValueError(f"Expected a fixed, translation-only Q1 marker {name}")
        frames[name] = (parent, tuple(float(value) for value in marker.attrib["pos"].split()))
    return frames


def _prepare_urdf(import_dir: Path) -> str:
    """Remove zero-volume collision placeholders before handing the URDF to Isaac."""
    root = ET.parse(Q1_ASSET_DIR / "q1_22dof_box.urdf").getroot()
    for link in root.findall("link"):
        for collision in link.findall("collision"):
            box = collision.find("geometry/box")
            if box is not None and min(map(float, box.attrib["size"].split())) <= 0.0:
                link.remove(collision)
    for mesh in root.iter("mesh"):
        mesh.set("filename", str((Q1_ASSET_DIR / mesh.attrib["filename"]).resolve()))
    path = import_dir / "q1.urdf"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return str(path)


def q1_articulation_cfg() -> ArticulationCfg:
    """Match the Q1 setup validated by the existing IsaacLab soccer task."""
    import_dir = Path(tempfile.mkdtemp(prefix="scalebfm-q1-"))
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UrdfFileCfg(
            asset_path=_prepare_urdf(import_dir),
            usd_dir=str(import_dir / "usd"),
            usd_file_name="q1.usd",
            fix_base=False,
            merge_fixed_joints=True,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.42),
            joint_pos={
                ".*_hip_pitch_joint": -0.2,
                ".*_knee_joint": 0.5,
                ".*_ankle_pitch_joint": -0.2,
                ".*_elbow_joint": 0.3,
            },
            joint_vel={".*": 0.0},
        ),
        soft_joint_pos_limit_factor=0.9,
        actuators={
            "legs_waist": ImplicitActuatorCfg(
                joint_names_expr=[".*_hip_.*_joint", ".*_knee_joint", "waist_.*_joint"],
                effort_limit_sim=36.0,
                velocity_limit_sim=36.0,
                stiffness=30.0,
                damping=1.5,
                armature=0.01,
            ),
            "ankles": ImplicitActuatorCfg(
                joint_names_expr=[".*_ankle_.*_joint"],
                effort_limit_sim=22.0,
                velocity_limit_sim=18.0,
                stiffness=20.0,
                damping=1.0,
                armature=0.01,
            ),
            "arms": ImplicitActuatorCfg(
                joint_names_expr=[".*_shoulder_.*_joint", ".*_elbow_joint"],
                effort_limit_sim=22.0,
                velocity_limit_sim=18.0,
                stiffness=30.0,
                damping=1.5,
                armature=0.01,
            ),
        },
    )
