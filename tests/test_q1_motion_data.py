"""Physical links use COM velocity and fixed hand markers use link-origin velocity."""

import mujoco
import numpy as np

from scale_bfm_plus.motion_data import _Q1Kinematics


def test_virtual_hand_does_not_apply_inertial_offset():
    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <body name="pelvis">
          <freejoint/>
          <inertial pos="0.1 0 0" mass="1" diaginertia="1 1 1"/>
          <body name="left_hand_mocap" pos="0.3 0 0"/>
        </body>
      </worldbody>
    </mujoco>
    """)
    kinematics = _Q1Kinematics(model, [], ("pelvis", "left_hand_mocap"))
    state = {
        "root_pos_w": np.array([[0, 0, 0]], dtype=np.float32),
        "root_quat_w": np.array([[1, 0, 0, 0]], dtype=np.float32),
        "root_lin_vel_w": np.array([[1, 0, 0]], dtype=np.float32),
        "root_ang_vel_w": np.array([[0, 0, 2]], dtype=np.float32),
        "joint_pos": np.empty((1, 0), dtype=np.float32),
        "joint_vel": np.empty((1, 0), dtype=np.float32),
    }
    output = kinematics.forward(state)
    np.testing.assert_allclose(output["body_lin_vel_w"], [[[1, 0.2, 0], [1, 0.6, 0]]])
    kinematics.check_native(model, state, output)
