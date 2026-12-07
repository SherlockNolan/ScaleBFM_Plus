"""Q1 tracking body order shared by the motion packer and tracker task."""

Q1_TRACKED_BODY_NAMES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_hand_mocap",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_hand_mocap",
)

# These fixed markers have no physical inertial frame in the tracker.
Q1_VIRTUAL_BODY_NAMES = ("left_hand_mocap", "right_hand_mocap")
