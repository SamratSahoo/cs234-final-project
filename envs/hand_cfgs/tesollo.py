import os
from os.path import join
from envs.utils.asset_utils import get_urdf_path
from envs.constants import EnvConstants

tesollo_hand_asset_dir = "tesollo_hand/"
left_rel_urdf = join(tesollo_hand_asset_dir, "dg5f_left_6dof.urdf")
right_rel_urdf = join(tesollo_hand_asset_dir, "dg5f_right_6dof.urdf")
left_rel_urdf_with_arm = join(tesollo_hand_asset_dir, "dg5f_left_panda_simplified_new.urdf")
right_rel_urdf_with_arm = join(tesollo_hand_asset_dir, "dg5f_right_panda_simplified.urdf")

TESOLLO_HAND_LEFT_CFG = {
    "urdf_path": get_urdf_path(left_rel_urdf),
    "wrist_link_name": "ll_dg_palm",
    "kpt_link_names": ['ll_dg_1_tip', 'll_dg_2_tip', 'll_dg_3_tip', 'll_dg_4_tip', 'll_dg_5_tip'],
    "actuators": {
        "hand": dict(
            joint_exprs=[r"^lj_dg_[1-5]_[1-4]$"],
            kp=350.0, kv=9.0, force_range=100.0,
        ),
        "wrist_rot": dict(
            joint_exprs=[r"[LR]_forearm_(roll|pitch|yaw)_link_joint"],
            kp=60.0, kv=3.0, force_range=100,
        ),
        "wrist_trans": dict(
            joint_exprs=[r"[LR]_forearm_t[xyz]_link_joint"],
            kp=350.0, kv=15.0, force_range=100,
        ),
    },
    "collision_groups": {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0, 9: 0, 10: 0, 11: 0, 17: 1, 18: 2, 19: 3, 20: 4, 21: 5, 22: 1, 23: 2, 24: 3, 25: 4, 26: 5, 27: 1, 28: 2, 29: 3, 30: 4, 31: 5, 32: 1, 33: 2, 34: 3, 35: 4, 36: 5},
    "collision_palm_name": "ll_dg_palm",
}

TESOLLO_HAND_RIGHT_CFG = {
    "urdf_path": get_urdf_path(right_rel_urdf),
    "wrist_link_name": "rl_dg_palm",
    "kpt_link_names": ['rl_dg_1_tip', 'rl_dg_2_tip', 'rl_dg_3_tip', 'rl_dg_4_tip', 'rl_dg_5_tip'],
    "actuators": {
        "hand": dict(
            joint_exprs=[r"^rj_dg_[1-5]_[1-4]$"],
            kp=350.0, kv=9.0, force_range=100.0,
        ),
        "wrist_rot": dict(
            joint_exprs=[r"[LR]_forearm_(roll|pitch|yaw)_link_joint"],
            kp=60.0, kv=3.0, force_range=100,
        ),
        "wrist_trans": dict(
            joint_exprs=[r"[LR]_forearm_t[xyz]_link_joint"],
            kp=350.0, kv=15.0, force_range=100,
        ),
    },
    "collision_groups": {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0, 9: 0, 10: 0, 11: 0, 17: 1, 18: 2, 19: 3, 20: 4, 21: 5, 22: 1, 23: 2, 24: 3, 25: 4, 26: 5, 27: 1, 28: 2, 29: 3, 30: 4, 31: 5, 32: 1, 33: 2, 34: 3, 35: 4, 36: 5},
    "collision_palm_name": "rl_dg_palm",
}

TESOLLO_LEFT_CFG_WITH_ARM = {
    "urdf_path": get_urdf_path(left_rel_urdf_with_arm),
    "wrist_link_name": "ll_dg_palm",
    "kpt_link_names": ['ll_dg_1_tip', 'll_dg_2_tip', 'll_dg_3_tip', 'll_dg_4_tip', 'll_dg_5_tip'],
    "actuators": {
        "arm_shoulder": dict(
            joint_exprs=[r"^panda_left_joint[12]$"],
            kp=4500.0, kv=70.0, force_range=200.0,
        ),
        "arm_elbow": dict(
            joint_exprs=[r"^panda_left_joint[34]$"],
            kp=3500.0, kv=40.0, force_range=200.0,
        ),
        "arm_wrist": dict(
            joint_exprs=[r"^panda_left_joint[56]$", r"^panda_(?:left_)?joint7$"],
            kp=1500.0, kv=25.0, force_range=100.0,
        ),
        "hand": dict(
            joint_exprs=[r"^lj_dg_[1-5]_[1-4]$"],
            kp=350.0, kv=9.0, force_range=100.0,
        ),
    },
    # "collision_groups": {7: 0, 9: 0, 10: 0, 11: 0, 12: 0, 13: 2, 14: 3, 15: 4, 16: 1, 17: 0, 18: 2, 19: 3, 20: 4, 21: 1, 22: 1, 23: 2, 24: 3, 25: 4, 26: 1, 27: 1, 28: 2, 29: 3, 30: 4, 31: 1, 32: 1, 33: 2, 34: 3, 35: 4, 36: 1}, # the thumb has two joints with the base, palm, the index and pinky are a group, middle is a group, ring is a group
    "collision_palm_name": "ll_dg_palm",
    "base_init_pos": EnvConstants.ROBOT_DEFAULT_LEFT_POS,
    "base_init_quat": EnvConstants.ROBOT_DEFAULT_LEFT_QUAT,
}

TESOLLO_RIGHT_CFG_WITH_ARM = {
    "urdf_path": get_urdf_path(right_rel_urdf_with_arm),
    "wrist_link_name": "rl_dg_palm",
    "kpt_link_names": ['rl_dg_1_tip', 'rl_dg_2_tip', 'rl_dg_3_tip', 'rl_dg_4_tip', 'rl_dg_5_tip'],
    "actuators": {
        "arm_shoulder": dict(
            joint_exprs=[r"^panda_joint[12]$"],
            kp=4000.0, kv=70.0, force_range=200.0,
        ),
        "arm_elbow": dict(
            joint_exprs=[r"^panda_joint[34]$"],
            kp=3500.0, kv=40.0, force_range=200.0,
        ),
        "arm_wrist": dict(
            joint_exprs=[r"^panda_joint[5-7]$"],
            kp=1500.0, kv=25.0, force_range=100.0,
        ),
        "hand": dict(
            joint_exprs=[r"^rj_dg_[1-5]_[1-4]$"],
            kp=350.0, kv=9.0, force_range=100.0,
        ),
    },
    # "collision_groups": {7: 0, 9: 0, 10: 0, 11: 0, 12: 0, 13: 2, 14: 3, 15: 4, 16: 1, 17: 0, 18: 2, 19: 3, 20: 4, 21: 1, 22: 1, 23: 2, 24: 3, 25: 4, 26: 1, 27: 1, 28: 2, 29: 3, 30: 4, 31: 1, 32: 1, 33: 2, 34: 3, 35: 4, 36: 1}, # the thumb has two joints with the base, palm, the index and pinky are a group, middle is a group, ring is a group
    # "collision_groups": {7: 0, 9: 0, 10: 0, 11: 0, 12: 0, 13: 2, 14: 3, 15: 4, 16: 5, 17: 0, 18: 2, 19: 3, 20: 4, 21: 5, 22: 1, 23: 2, 24: 3, 25: 4, 26: 5, 27: 1, 28: 2, 29: 3, 30: 4, 31: 5, 32: 1, 33: 2, 34: 3, 35: 4, 36: 5},
    "collision_palm_name": "rl_dg_palm",
    "base_init_pos": EnvConstants.ROBOT_DEFAULT_RIGHT_POS,
    "base_init_quat": EnvConstants.ROBOT_DEFAULT_RIGHT_QUAT,
}

TESOLLO_CFGs = dict(
    left=TESOLLO_HAND_LEFT_CFG,
    right=TESOLLO_HAND_RIGHT_CFG,
    left_with_arm=TESOLLO_LEFT_CFG_WITH_ARM,
    right_with_arm=TESOLLO_RIGHT_CFG_WITH_ARM,
)

# Backward-compatibility aliases
TESOLLO_CFGS = TESOLLO_CFGs
