import os  
from os.path import join 
import numpy as np
import torch
from collections import defaultdict
from typing import Dict
import importlib 
from envs.utils.math_utils import quat_mul, unscale, quat_conjugate, matrix_from_quat, rotation_error_matrix
import wandb
import time

EXCLUDE_LINK_NAME_SUBSTRINGS = {
    'left': ['panda_'],
    'right': ['panda_'],
}

def get_hand_specific_cfg(name="inspire_hand"):
    hand_prefix = name.replace("_hand", "") # xhand still stays xhand
    try:
        module_name = f"envs.hand_cfgs.{hand_prefix}"
        hand_cfg_module = importlib.import_module(module_name)
        # Assume the hand cfgs all ends with *_CFGs inside the module
        cfg_attr = next(
            attr for attr in dir(hand_cfg_module)
            if attr.upper().endswith("_CFGS")
        )
        hand_cfgs = getattr(hand_cfg_module, cfg_attr)
        assert isinstance(hand_cfgs, dict), f"{cfg_attr} should be a dict"
        return hand_cfgs

    except (ImportError, StopIteration, AttributeError, KeyError) as e:
        raise ValueError(f"Invalid hand name or configuration: {name} - {e}")

def get_default_robot_cfg(name="inspire_hand", side="left", wrist_only=True, group_collisions=False, with_arm=False):
    robot_cfg = {
        "name": f"{name}_{side}",
        "gravity_compensation": 0.8,
        "actuators": {
            "all": dict(
                joint_exprs=['.*'],
                kp=100.0,
                kv=10.0,
                force_range=100.0,
            )
        },
        "base_init_pos": [0.0, 0.0, 0.0],
        "base_init_quat": [1.0, 0.0, 0.0, 0.0],
        "action_moving_avg": 1.0,
        "action_mode": "residual",  
        "collect_data": False,
        'wrist_only': False,
        "kpt_link_names": [], # NOTE this can only contact non-collision links, the collision links would be added automatically
        "use_saved_targets": False, # if True, use saved targets for residual action, which is not always achievable, NOTE: need to REMOVE this!
        "hybrid_scales": (0.04, 0.5),
        "show_keypoints": False,
        "visualization": True,
    }
    assert side in ["left", "right"], f"Invalid side {side}"
    # NOTE robot_cfg['wrist_link_name'] should match retargeting results 
    
    hand_cfg = get_hand_specific_cfg(name=name)
    assert hand_cfg is not None, f"Hand config for {name} not found"
    cfg_key = side if not with_arm else f"{side}_with_arm"
    assert hand_cfg.get(cfg_key, None) is not None, f"Hand config for {name} {cfg_key} not found"
    robot_cfg.update(hand_cfg[cfg_key].copy())
    
    if group_collisions:
        assert robot_cfg.get("collision_groups", None) is not None, "Need to set collision_groups"
    
    urdf_path = robot_cfg["urdf_path"] 
    assert os.path.exists(urdf_path), f"{urdf_path} does not exist"  
    return robot_cfg


class BaseRobot:
    def __init__(
        self, 
        robot_cfg, 
        device, 
        backend, 
        num_envs,
        env_frequency=60,
        control_frequency=60,
        obs_scale={'dof_vel': 0.1, 'root_ang_vel': 0.1, 'contact_norm': 0.1},
        reference_data=None,
        visualize_contact=False,
        is_eval=False, 
        disable_collision=False,
        with_arm=False,
    ):

        """
        NOTE need to set fixed=True so the root link is fixed and the 6 wrist joints are actuated
        """
        self.with_arm = with_arm
        self.name = robot_cfg["name"]
        self.cfg = robot_cfg 
        self.device = device
        self.initialized = False
        self.entity = None 
        self.obs_scale = obs_scale # a dict of scales for each observation
        self.init_pos = torch.tensor(
            robot_cfg["base_init_pos"], dtype=torch.float32, device=self.device
        )
        self.init_quat = torch.tensor(
            robot_cfg["base_init_quat"], dtype=torch.float32, device=self.device
        )
        self.action_mode = robot_cfg.get("action_mode")
        self.num_envs = num_envs
        self.backend = backend
        self.control_frequency = control_frequency
        self.env_frequency = env_frequency
        assert not self.initialized, "Robot already initialized"
        # Always rely on robot_cfg['urdf_path'] being correct for the chosen embodiment
        urdf_path = robot_cfg["urdf_path"]
        
        self.entity = self.backend.add_entity(
            morph_type='urdf',
            morph_kwargs=dict(
                file=urdf_path,
                pos=self.init_pos.cpu().numpy(),
                quat=self.init_quat.cpu().numpy(),
                convexify=True,
                fixed=True,
                merge_fixed_links=False, # NOTE: need to keep this to track the fingertip links
                recompute_inertia=True,
                collision=(not disable_collision), 
                visualization=self.cfg.get("visualization", True),
            ),
            material_kwargs=dict(gravity_compensation=robot_cfg["gravity_compensation"]),
            surface_type='default', # Use default unless specified otherwise
        )
        
        # Access joints and links via backend abstraction
        all_joints = self.backend.get_joints(self.entity)
        self.actuated_joints = [joint for joint in all_joints if joint.type in [self.backend.JOINT_TYPE_REVOLUTE, self.backend.JOINT_TYPE_PRISMATIC]]
        self.actuated_dof_names = [joint.name for joint in self.actuated_joints]
        self.actuated_dof_idxs = [joint.dof_idx_local for joint in self.actuated_joints]
        self.ndof = len(self.actuated_joints) # NOTE this is NOT necessarily action dim due to mimic joints
        self.wrist_only = robot_cfg.get("wrist_only", False)
        self.side_key = 'left' if 'left' in self.name else ('right' if 'right' in self.name else None)
        # Support both floating-wrist hands (forearm tx/ty/tz + rpy) and fixed-base arm+hand
        self.wrist_dof_idxs = [joint.dof_idx_local for joint in self.actuated_joints if 'forearm' in joint.name]
        self.arm_dof_idxs = [joint.dof_idx_local for joint in self.actuated_joints if 'panda' in joint.name]
        self.finger_dof_idxs = [joint.dof_idx_local for joint in self.actuated_joints if ('forearm' not in joint.name and 'panda' not in joint.name)]

        self.base_absolute_scales = None
        self.base_absolute_finger_scales = None
        self._base_absolute_scales_max = 1.0
        self._base_absolute_finger_scales_max = 1.0
        if 'absolute_scales' in robot_cfg:
            self.base_absolute_scales = torch.as_tensor(robot_cfg['absolute_scales'], dtype=torch.float32, device=self.device)
            self._base_absolute_scales_max = float(self.base_absolute_scales.max().item()) if self.base_absolute_scales.numel() > 0 else 1.0
        if 'absolute_finger_scales' in robot_cfg:
            self.base_absolute_finger_scales = torch.as_tensor(robot_cfg['absolute_finger_scales'], dtype=torch.float32, device=self.device)
            self._base_absolute_finger_scales_max = float(self.base_absolute_finger_scales.max().item()) if self.base_absolute_finger_scales.numel() > 0 else 1.0
        self.action_scale_curriculum_arm = None
        self.action_scale_curriculum_finger = None
        self._arm_dof_to_scale_idx = {dof_idx: i for i, dof_idx in enumerate(self.arm_dof_idxs)}
        self._finger_dof_to_scale_idx = {dof_idx: i for i, dof_idx in enumerate(self.finger_dof_idxs)}
        # Scales for per-step arm absolute/delta; float or list len=arm joints (defaults later to 0.1 per dof)
        # setup joint limits 
        dof_limits = []
        custom_dof_limits = robot_cfg.get("joint_limits", dict()).copy()
        joint_limit_padding = robot_cfg.get("joint_limit_padding", 0.2)
        for joint in self.actuated_joints:
            if joint.name in custom_dof_limits:
                limit = custom_dof_limits.pop(joint.name)
                limits = np.array(limit)[None,:] # shape (1, 2)
                limits[:, 0] += joint_limit_padding # padding above lower
                limits[:, 1] -= joint_limit_padding # padding below higher
                dof_limits.append(limits)
            else:
                dof_limits.append(joint.dofs_limit)
        assert len(custom_dof_limits) == 0, f"Custom limits {custom_dof_limits} not used"
        dof_limits = np.concatenate(dof_limits) # shape (ndof, 2) # NOTE that joint.dofs_limit is already shape (1, 2)
        # check the joint range is not less than zero 
        assert (dof_limits[:, 1] - dof_limits[:, 0] >= 0).all(), f"Joint limits have negative range: {dof_limits}"
        self.dof_limits = torch.tensor(dof_limits, dtype=torch.float32, device=self.device) # shape (num_joints, 2)
        self.lower_joint_limit_scalar = 1
        self.upper_joint_limit_scalar = 1
        self.dof_range = (self.dof_limits[:, 1] * self.upper_joint_limit_scalar) - (self.dof_limits[:, 0] * self.lower_joint_limit_scalar) # shape (num_joints,)
        self.collect_data = self.cfg.get("collect_data", False)
        if self.collect_data:
            print(f"Collecting data for {self.name}")
        self.action_moving_avg = self.cfg["action_moving_avg"]  
        # time-dependent params state (updated externally per training epoch)
        self.epoch_num_for_time_params = 0
        # Track envs where randomized init (e.g., wrist offset) was applied
        self._randomized_init_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # setup mimic joint mapping, i.e. map the same action input index to multiple joints
        self.mimic_joint_map = self.cfg.get("mimic_joint_map", dict())
        self.setup_action_mapping(self.actuated_joints, self.mimic_joint_map)

        # setup default joint qpos based on mimic joint mapping
        qposes = np.concatenate([joint.init_qpos for joint in self.actuated_joints]) # shape (ndof,) 
        default_qpos = robot_cfg.get("default_qpos", None) 
        if default_qpos is not None:
            assert len(default_qpos) == len(qposes), f"len(default_qpos)={len(default_qpos)} != {self.ndof}"
            qposes[:] = np.array(default_qpos)
        qposes = torch.tensor(qposes, dtype=torch.float32, device=self.device)
        # repeat for each env
        self.init_qpos = qposes.unsqueeze(0).repeat(self.num_envs, 1) 
        # Reference to shared ReferenceData for all demo/retarget queries
        self.reference_data = reference_data
        # Optional override of initial qpos if provided in reference_data.retarget_data
        # matches prior convention retarget_data[side]['init_qpos']
        init_retarget_data = self.reference_data.get_retarget_data(self.side_key) if self.reference_data is not None else {}
        if self.reference_data is not None and 'init_qpos' in init_retarget_data:
            self.set_custom_init_qpos(init_retarget_data['init_qpos'])
      
        self.is_eval = is_eval
        # if self.is_eval and self.num_envs > 1:
        #     print('WARNING: setting robot.is_eval to True, setting the init_qpos for last env to 0s')
        #     self.init_qpos[-1, :] = 0.0
        self.default_init_qpos = self.init_qpos.clone().to(self.device)
        # only take collision geoms for contact forces!
        coll_idxs_local, coll_idxs_global = [], []
        coll_link_names = []
        links = self.backend.get_links(self.entity)
        for i, link in enumerate(links):
            if len(link.geoms) > 0:
                coll_idxs_local.append(i)
                coll_idxs_global.append(link.idx) # NOTE this is global!!
                coll_link_names.append(link.name)
        self.coll_idxs_local = coll_idxs_local # NOTE this is local!!
        self.coll_idxs_global = coll_idxs_global
        self.n_coll_links = len(coll_idxs_local)
        self.coll_link_names = coll_link_names
        # setup link names to track
        link_names = self.cfg.get("kpt_link_names", [])
        link_names += self.coll_link_names
        if 'kpts_data' in init_retarget_data:
            print(f"Overwrite kpt_link_names with saved retarget data")
            link_names = init_retarget_data['kpts_data']['kpt_names']
        else:
            # Sanitize at creation time: remove duplicates and excluded substrings
            side = 'left' if 'left' in self.name else ('right' if 'right' in self.name else None)
            exclude_substrings = EXCLUDE_LINK_NAME_SUBSTRINGS.get(side, []) if side is not None else []
            def _excluded(n: str) -> bool:
                for sub in exclude_substrings:
                    if sub in n:
                        return True
                return False
            filtered = []
            for nm in link_names:
                if _excluded(nm):
                    continue
                if nm in filtered:
                    continue
                filtered.append(nm)
            link_names = filtered
        self.set_kpt_links(link_names)
        print(f"Set kpt_link_names: {self.kpt_link_names}")
        self.kpt_markers = []
        if self.cfg.get("show_keypoints", False):
            KPT_COLOR = [x/255.0 for x in (229, 152, 155)] + [1.0] # pink
            KPT_RADIUS = 0.007
            for _ in range(self.n_kpts):
                marker = self.backend.add_entity(
                    morph_type='sphere',
                    morph_kwargs=dict(
                        radius=KPT_RADIUS, fixed=False, collision=False, # no collision
                    ),
                    surface_type='rough',
                    surface_kwargs=dict(color=KPT_COLOR),
                )
                self.kpt_markers.append(marker)


        # wrist link may be an arm link for arm+hand; just find if present
        self.wrist_link_name = self.cfg.get("wrist_link_name", "base_link")
        self.wrist_link_idx = [i for i, link in enumerate(links) if link.name == self.wrist_link_name][0]
        
        # if limits present in reference data, apply
        if self.reference_data is not None and 'limits' in init_retarget_data:
            self.set_custom_joint_limits(init_retarget_data['limits'])
         
        self.n_links = len(links)
        self.initialized = True
        self.initialize_value_buffers()

        
        self.obs_dim, self.obs_dim_info = self.compute_obs_dim()
        
        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.int32)

        self.episode_data = defaultdict(list) 
        self.hand_links = [link.name for link in links if 'panda' not in link.name]

    
    def get_collision_groups(self):
        return self.cfg.get("collision_groups", dict())
    
    def set_kpt_links(self, kpt_link_names):
        self.kpt_link_names, self.kpt_link_idxs = [], []
        link_names = [link.name for link in self.entity.links]
        for name in kpt_link_names:
            if name in link_names:
                self.kpt_link_names.append(name)
                self.kpt_link_idxs.append(link_names.index(name))
            else:
                print(f"WARNING - Link {name} not found in the URDF")
        self.n_kpts = len(self.kpt_link_names)
        return 
    
    def set_custom_init_qpos(self, joint_qpos: Dict | torch.Tensor):
        if type(joint_qpos) == torch.Tensor:
            self.init_qpos = joint_qpos
            self.curr_targets = joint_qpos.clone()
            return
            
        curr_qpos = self.init_qpos.clone() # shape (num_envs, ndof)
        for jname, qpos in joint_qpos.items():
            if not jname in self.actuated_dof_names:
                print(f"WARNING: {jname} not in actuated joints")
                continue
            idx = self.actuated_dof_names.index(jname) 
            if not isinstance(qpos, torch.Tensor):
                qpos = torch.tensor(qpos, dtype=torch.float32, device=self.device)
            curr_qpos[:, idx] = qpos.clone().to(self.device)
        self.init_qpos = curr_qpos 
        self.curr_targets = curr_qpos.clone()

    def set_custom_joint_limits(self, joint_limits_dict: Dict):
        """ NOTE: skip finger joints """
        joint_limits = self.dof_limits.clone()
        for jname, limit in joint_limits_dict.items():
            if not jname in self.actuated_dof_names:
                print(f"WARNING: {jname} not in actuated joints")
                continue
            if 'forearm' not in jname:
                # only setting wrist joints
                continue 
            idx = self.actuated_dof_names.index(jname)
            # Coerce incoming limit to a flat (2,) tensor [low, high]
            if isinstance(limit, tuple):
                limit = np.array([limit[0].cpu().numpy(), limit[1].cpu().numpy()])
            lim_arr = np.asarray(limit).astype(np.float32)
            if lim_arr.ndim > 1:
                lim_arr = lim_arr.reshape(-1)
            if lim_arr.shape[0] != 2:
                # Try to squeeze to last two values if malformed
                lim_arr = lim_arr[:2] if lim_arr.size >= 2 else np.pad(lim_arr, (0, 2 - lim_arr.size), mode='edge')
            low, high = float(lim_arr[0]), float(lim_arr[1])
            if high < low:
                low, high = high, low
            joint_limits[idx] = torch.tensor([low, high], dtype=torch.float32, device=self.device)
        self.dof_limits = joint_limits
        self.dof_range = (self.dof_limits[:, 1] * self.upper_joint_limit_scalar) - (self.dof_limits[:, 0] * self.lower_joint_limit_scalar) # shape (num_joints,) 

    def setup_action_mapping(self, actuated_joints, mimic_joint_map):
        """Setup so that action translation happens like actions[from_idx] controls joint targets"""
        # if no mimic joint, each action idx maps to a single joint
        if len(mimic_joint_map) == 0:
            self.action_dim = len(actuated_joints)
            self.action_from_idxs = [i for i in range(self.action_dim)] 
            self.joint_from_idxs = [i for i in range(self.action_dim)]
            self.joint_multipliers = torch.tensor(
                [1.0 for i in range(self.action_dim)],
                dtype=torch.float32,
                device=self.device, 
            )
            return
        # if mimic joint, each action idx maps to multiple joints
        action_dim = 0
        action_from_idxs = [] 
        joint_from_idxs = []
        joint_multipliers = []
        joint_name_to_action_idx = dict()
        joint_name_to_dof_idx = dict()
        for joint in actuated_joints: # assume the underlying model is fully actuated
            if joint.name not in mimic_joint_map:
                dof_idx = joint.dof_idx_local
                action_from_idxs.append(action_dim)
                joint_from_idxs.append(dof_idx) 
                joint_name_to_action_idx[joint.name] = action_dim
                joint_name_to_dof_idx[joint.name] = dof_idx
                joint_multipliers.append(1.0)
                action_dim += 1
        for joint in actuated_joints:
            if joint.name in mimic_joint_map:
                parent, ratio = mimic_joint_map[joint.name] 
                action_from_idxs.append(
                    joint_name_to_action_idx[parent]
                ) 
                joint_from_idxs.append(
                    joint_name_to_dof_idx[parent]
                )
                joint_multipliers.append(ratio)
        self.action_dim = action_dim
        self.action_from_idxs = action_from_idxs 
        self.joint_from_idxs = joint_from_idxs

        self.joint_multipliers = torch.tensor(
            joint_multipliers, dtype=torch.float32, device=self.device, 
        )
        return 
    
    def get_action_dim(self):
        assert self.initialized, "Robot not initialized"
        return self.action_dim

    def set_time_dependent_params(self, epoch_num: int):
        """Update internal epoch for time-decayed parameters (e.g., EMA).
        This should be called by the training loop once per epoch.
        """
        self.epoch_num_for_time_params = int(epoch_num)

    def set_action_scale_curriculum(self, arm_scale: torch.Tensor | None, finger_scale: torch.Tensor | None):
        self.action_scale_curriculum_arm = arm_scale
        self.action_scale_curriculum_finger = finger_scale

    def _get_scaled_absolute_scales(self, base_scales: torch.Tensor | None, base_max: float, scale_factor: torch.Tensor | None):
        if base_scales is None:
            return None
        if scale_factor is None:
            scales = base_scales
        else:
            if not torch.is_tensor(scale_factor):
                scale_factor = torch.as_tensor(scale_factor, dtype=torch.float32, device=self.device)
            if base_max > 0:
                normalized = base_scales / base_max
            else:
                normalized = base_scales
            if scale_factor.dim() == 1:
                scales = normalized.unsqueeze(0) * scale_factor[:, None]
            else:
                scales = normalized.unsqueeze(0) * scale_factor
        if scales.dim() == 1:
            scales = scales.unsqueeze(0)
        return scales

    def get_action_scale_vector(self, arm_scale: torch.Tensor | None, finger_scale: torch.Tensor | None):
        scale_vec = torch.ones((self.num_envs, self.action_dim), device=self.device, dtype=torch.float32)
        if self.base_absolute_scales is None or self.base_absolute_finger_scales is None:
            return scale_vec
        arm_scales = self._get_scaled_absolute_scales(
            self.base_absolute_scales,
            self._base_absolute_scales_max,
            arm_scale,
        )
        finger_scales = self._get_scaled_absolute_scales(
            self.base_absolute_finger_scales,
            self._base_absolute_finger_scales_max,
            finger_scale,
        )
        for action_idx, dof_idx in enumerate(self.joint_from_idxs):
            if dof_idx in self._arm_dof_to_scale_idx and arm_scales is not None:
                scale_vec[:, action_idx] = arm_scales[:, self._arm_dof_to_scale_idx[dof_idx]]
            elif dof_idx in self._finger_dof_to_scale_idx and finger_scales is not None:
                scale_vec[:, action_idx] = finger_scales[:, self._finger_dof_to_scale_idx[dof_idx]]
        return scale_vec

    def set_joint_gains(self, kp, kv, fr, joint_idxs=None):
        if joint_idxs is None:
            joint_idxs = self.actuated_dof_idxs
        num_joints = len(joint_idxs)
        batched_kp = torch.tensor(
            [kp]*num_joints, dtype=torch.float32, device=self.device
            ) 
        batched_kv = torch.tensor(
            [kv]*num_joints, dtype=torch.float32, device=self.device
            ) 
            
        self.backend.set_dofs_kp(
            self.entity,
            batched_kp,
            joint_idxs,
        )
        self.backend.set_dofs_kv(
            self.entity,
            batched_kv,
            joint_idxs,
        )
        fr = torch.tensor(
            [fr]*num_joints, dtype=torch.float32, device=self.device
            )
        self.backend.set_dofs_force_range(
            self.entity,
            -1.0 * fr,
            fr,
            joint_idxs,
        )

    def set_inspire_gains(self):
        """ set the tuned values """
        kp, kv = 300.0, 30.0 
        # kp, kv = 5000.0, 50.0
        forearm_trans = [joint.dof_idx_local for joint in self.actuated_joints if 'forearm_t' in joint.name]
        self.set_kp_kv_joints(kp, kv, forearm_trans)

        kp, kv = 300.0, 30.0
        # kp, kv = 5000.0, 50.0 
        forearm_rot = [joint.dof_idx_local for joint in self.actuated_joints if 'roll' in joint.name or 'pitch' in joint.name or 'yaw' in joint.name]
        self.set_kp_kv_joints(kp, kv, forearm_rot)

        kp, kv = 20.0, 2.0
        # kp, kv = 100.0, 10.0
        fingers = [joint.dof_idx_local for joint in self.actuated_joints if '_J1' in joint.name or '_J2' in joint.name or '_J3' in joint.name or '_J4' in joint.name]
        self.set_kp_kv_joints(kp, kv, fingers)
        
    def post_scene_build_setup(self):
        assert self.initialized, "Robot not initialized" 
        self.set_dof_gains_by_group(self.cfg["actuators"])

        # get default wrist pose
        self.backend.set_dofs_position(
            self.entity,
            position=self.init_qpos,
            dofs_idx_local=self.actuated_dof_idxs,
            zero_velocity=True,
            envs_idx=range(self.num_envs),
        )
        wrist_pose = self.backend.get_links_pos(self.entity)[:, self.wrist_link_idx, :]
        self.default_wrist_pose = torch.cat([wrist_pose, self.backend.get_links_quat(self.entity)[:, self.wrist_link_idx, :]], dim=-1)
        
    def find_joints_in_group(self, joint_exprs):
        import re 
        joint_idxs = []
        for joint in self.actuated_joints:
            matched = False 
            jname = joint.name
            for expr in joint_exprs:
                if re.match(expr, jname):
                    matched = True
                    break
            if matched:
                joint_idxs.append(joint.dof_idx_local)
        if len(joint_idxs) == 0:
            print(f"No joints found for {joint_exprs}")
            breakpoint()
        return joint_idxs
    
    def set_dof_gains_by_group(self, actuator_cfgs):
        """ pass in a list of joint_groups """
        for group_name, group in actuator_cfgs.items():
            if self.with_arm and (group_name == "wrist_rot" or group_name == "wrist_trans"):
                continue
            joint_idxs = self.find_joints_in_group(group["joint_exprs"])
            kp = group.get("kp", 200.0)
            kv = group.get("kv", 20.0)
            fr = group.get("force_range", 50.0)
            self.set_joint_gains(kp, kv, fr, joint_idxs)

    def set_init_wrist_pose(self, wrist_pose, env_idxs=None):
        assert self.initialized, "Robot not initialized"
        if env_idxs is None:
            env_idxs = torch.tensor(list(range(self.num_envs)))
        
        wrist_pose = wrist_pose.to(self.device)
        env_idxs = env_idxs.to(self.device)
        # Using link index via backend
        qpos, _ = self.backend.inverse_kinematics(
            self.entity,
            link_idx=self.wrist_link_idx,
            pos=wrist_pose[env_idxs, :3],
            quat=wrist_pose[env_idxs, 3:],
            init_qpos=self.default_init_qpos[env_idxs, :],
            max_samples=5,
            max_solver_iters=10,
            return_error=True,
            envs_idx=env_idxs,
        )
        self.init_qpos[env_idxs, :] = qpos.to(self.device)
        self._randomized_init_mask[env_idxs] = True

    def initialize_value_buffers(self):
        assert self.initialized, "Robot not initialized"  
        self.dof_pos = self.init_qpos.clone()
        self.dof_vel = torch.zeros((self.num_envs, self.ndof), dtype=torch.float32, device=self.device)
        # repeat default init pos
        self.curr_targets = self.init_qpos.clone()
        self.prev_targets = self.init_qpos.clone()
        self.curr_res_qpos = self.init_qpos.clone()
        self.curr_demo_retarget = self.init_qpos.clone()
        self.final_targets = self.init_qpos.clone()

        # track keypoint links 
        self.kpt_pos = torch.zeros((self.num_envs, self.n_kpts, 3), dtype=torch.float32, device=self.device)
        self.wrist_pose = torch.zeros((self.num_envs, 7), dtype=torch.float32, device=self.device) # 4 for quat, 3 for pos
        # contact forces, 3dim per link -> no used anymore, main env thread gets obj-hand filtered contact
        # self.contact_forces = torch.zeros((self.num_envs, self.n_coll_links, 3), dtype=torch.float32, device=self.device)
        self.control_forces = torch.zeros((self.num_envs, self.ndof), dtype=torch.float32, device=self.device)
        self.prev_control_forces = torch.zeros((self.num_envs, self.ndof), dtype=torch.float32, device=self.device)
        
        # Link surface normals for collision links (world frame)
        # Default local normal is +z axis, can be configured per-link if needed
        self.link_surface_normal_local = torch.tensor([0., 0., 1.], device=self.device)
        self.link_normals = torch.zeros((self.num_envs, self.n_coll_links, 3), dtype=torch.float32, device=self.device)

    def update_value_buffers(self):
        assert self.initialized, "Robot not initialized"
        entity = self.entity 
        self.dof_pos[:] = self.backend.get_dofs_position(entity, self.actuated_dof_idxs)
        self.dof_vel[:] = self.backend.get_dofs_velocity(entity, self.actuated_dof_idxs)

        link_pos = self.backend.get_links_pos(entity)
        link_quat = self.backend.get_links_quat(entity)
        self.kpt_pos[:] = link_pos[:, self.kpt_link_idxs, :] 
        # self.contact_forces[:] = entity.get_links_net_contact_force()[:, self.coll_idxs_local, :]
        self.prev_control_forces[:] = self.control_forces
        self.control_forces[:] = self.backend.get_dofs_control_force(entity, self.actuated_dof_idxs)
        self.wrist_pose[:, :3] = link_pos[:, self.wrist_link_idx, :]
        self.wrist_pose[:, 3:] = link_quat[:, self.wrist_link_idx, :]
        
        # Update link surface normals for collision links
        # coll_link_quats = link_quat[:, self.coll_idxs_local, :]  # (N, n_coll_links, 4)
        # self.link_normals[:] = self._compute_link_normals(coll_link_quats)
        
        if len(self.kpt_markers) > 0:
            # update the kpt pos
            kpt_pos = self.backend.get_links_pos(self.entity)[:, self.kpt_link_idxs, :]
            for i, marker in enumerate(self.kpt_markers):
                marker.set_pos(kpt_pos[:, i, :])
    
    # def _compute_link_normals(self, link_quats):
    #     """
    #     Compute world-space link surface normals from link quaternions.
        
    #     Args:
    #         link_quats: (N, n_links, 4) tensor of link quaternions in (w, x, y, z) format
        
    #     Returns:
    #         link_normals: (N, n_links, 3) tensor of world-space link surface normals
    #     """
    #     # Convert quaternions to rotation matrices: (N, n_links, 3, 3)
    #     link_rot_world = matrix_from_quat(link_quats)
        
    #     # Transform local normal to world frame
    #     # local_normal: (3,) -> (1, 1, 3, 1)
    #     local_normal = self.link_surface_normal_local.view(1, 1, 3, 1)
        
    #     # (N, n_links, 3, 3) @ (1, 1, 3, 1) -> (N, n_links, 3, 1) -> (N, n_links, 3)
    #     n_link_world = torch.matmul(link_rot_world, local_normal).squeeze(-1)
        
    #     # Normalize to unit vectors
    #     n_link_world = n_link_world / (torch.norm(n_link_world, dim=-1, keepdim=True) + 1e-8)
        
    #     return n_link_world

    def get_nan_envs(self):
        """ check along the env dim if self.dof_pos, self.dof_vel, self.kpt_pos have NaNs """
        assert self.initialized, "Robot not initialized"
        nan_mask = torch.isnan(self.dof_pos).any(dim=-1)
        for values in [self.dof_vel, self.kpt_pos, self.wrist_pose, self.control_forces]:
            nan_mask |= torch.isnan(values.flatten(start_dim=1)).any(dim=-1)
        return nan_mask
 
    def get_observations(self):
        assert self.initialized, "Robot not initialized"
        target_pos_diff = self.curr_targets - self.dof_pos
        # old obs
        obs_dict = { 
            "dof_target_pos": target_pos_diff, # difference in target joints and current joints
            "dof_pos": unscale( # current joints as normalized -1 to 1
                self.dof_pos,
                self.dof_limits[:, 0] * self.lower_joint_limit_scalar,
                self.dof_limits[:, 1]* self.upper_joint_limit_scalar,
            ),
            "dof_vel": self.dof_vel, # current joints velocity
            "kpt_pos": self.kpt_pos.view(self.num_envs, -1),
            "wrist_pose": self.wrist_pose,
            "curr_step_retarget_demo": self.curr_demo_retarget,
        }
        ###new
        # get kpt tracking error
        # self.kpt_tracking_error = self.kpt_pos - self.reference_data.match_demo_state("kpts_pos_"+self.side_key, self.episode_length_buf)
        # # get wrist pose tracking error
        # reference_wrist_pose = self.reference_data.match_demo_state("wrist_pose_"+self.side_key, self.episode_length_buf)
        # self.wrist_pos_tracking_error = self.wrist_pose[:, :3] - reference_wrist_pose[:, :3]
        # self.wrist_rot_tracking_error = rotation_error_matrix(
        #     self.wrist_pose[:, 3:],            # q1 = current
        #     reference_wrist_pose[:, 3:]        # q2 = reference
        # )
        # obs_dict = { 
        #     "dof_target_pos": target_pos_diff, # difference in target joints and current joints
        #     "dof_pos": unscale( # current joints as normalized -1 to 1
        #         self.dof_pos,
        #         self.dof_limits[:, 0],
        #         self.dof_limits[:, 1],
        #     ),
        #     "prev_targets": self.prev_targets,
        #     "dof_vel": self.dof_vel, # current joints velocity
        #     "kpt_pos": self.kpt_pos.view(self.num_envs, -1),
        #     "kpt_tracking_error": self.kpt_tracking_error.view(self.num_envs, -1),
        #     "wrist_pose": self.wrist_pose.view(self.num_envs, -1), # 4 for quat, 3 for pos
        #     "wrist_pos_tracking_error": self.wrist_pos_tracking_error.view(self.num_envs, -1),
        #     "wrist_rot_tracking_error": self.wrist_rot_tracking_error.view(self.num_envs, -1),
        # }

        for k, scale in self.obs_scale.items():
            if k in obs_dict:
                obs_dict[k] *= scale 
        return obs_dict
    
    def update_demo_retarget(self):
        if self.reference_data is None or self.reference_data.get_joint_seq(side=self.side_key) is None:
            return
        demo_length = self.reference_data.get_demo_length()
        demo_t = torch.where(
            self.episode_length_buf >= demo_length, 
            demo_length - 1,
            self.episode_length_buf
        )
        res_qpos = self.reference_data.get_joint_seq(side=self.side_key)[demo_t, torch.arange(self.num_envs, device=self.device), :]
        self.curr_demo_retarget[:] = res_qpos

    def set_retarget_states(self, timestep):
        if self.reference_data.get_joint_seq(side=self.side_key) is None:
            return 
        res_qpos = self.reference_data.get_joint_seq(side=self.side_key)[timestep, torch.arange(self.num_envs, device=self.device), :]
        self.curr_res_qpos[:] = res_qpos
        self.curr_demo_retarget[:] = res_qpos
    
    def compute_obs_dim(self): 
        dims = dict( 
            qpos_dim = self.ndof,   #old
            qpos_target_dim = self.ndof, #old
            qvel_dim = self.ndof, #old
            kpt_dim = int(len(self.kpt_link_names) * 3),  #old
            wrist_dim = 7,  #old
            curr_step_retarget_demo_dim = self.ndof, #old
            # prev_targets_dim = self.ndof, #new
            # kpt_tracking_error_dim = int(len(self.kpt_link_names) * 3), #new
            # wrist_pos_tracking_error_dim = 3, #new
            # wrist_rot_tracking_error_dim = 9, #new
        )
        return sum(dims.values()), dims

    def translate_actions(self, actions):
        # NOTE: called once per control frequency step
        assert self.initialized, "Robot not initialized"
        assert actions.shape[-1] == self.action_dim, f"actions.shape={actions.shape} != {self.action_dim}" 
        # first map low-dim action to joint targets 
        joint_actions = actions[:, self.action_from_idxs]  # shape (N,ndof) because self.action_from_idxs may contain repeated idxs
        # assume actions are in [-1, 1], scale based on default init pos and limits
        upper_limit = self.dof_limits[:, 1] * self.upper_joint_limit_scalar # shape (n_envs,)
        lower_limit = self.dof_limits[:, 0] * self.lower_joint_limit_scalar# shape shape (n_envs,)
        if self.reference_data and self.reference_data.get_joint_seq(side=self.side_key) is not None:
            demo_length = self.reference_data.get_demo_length()
            demo_t = torch.where(
                self.episode_length_buf >= demo_length, 
                demo_length - 1,
                self.episode_length_buf
                )
            res_qpos = self.reference_data.get_joint_seq(side=self.side_key)[demo_t, torch.arange(self.num_envs, device=self.device), :]
            self.curr_res_qpos[:] = res_qpos
        # update the curr_res_qpos for action modes that rely on the demo qpos at timestep t
        if self.action_mode == "residual":
            assert self.reference_data is not None, "This action mode needs reference data"   
            # NOTE there's an implicit broadcast here bc actions is shape (n_envs, ndof). init_qpos is also shape (ndof,)
            # scale action to add to centering default init pos 
            upper_margin = upper_limit - res_qpos  # shape (n_envs, 1)
            lower_margin = res_qpos - lower_limit  # shape (n_envs, 1)
            if True:
                scale_trans, scale_rot = self.cfg['hybrid_scales']
                upper_margin[:, self.wrist_dof_idxs[:3]] = scale_trans
                upper_margin[:, self.wrist_dof_idxs[3:]] = scale_rot
                lower_margin[:, self.wrist_dof_idxs[:3]] = -scale_trans
                lower_margin[:, self.wrist_dof_idxs[3:]] = -scale_rot
            # joint_actions is -1, 1, make it center around init_qpos
            
            upper = joint_actions >= 0 
            scaled = torch.where(upper, joint_actions * upper_margin, joint_actions * lower_margin) # joint_actions has sign +-1!!
            joint_targets = res_qpos + scaled

        elif self.action_mode == "kinematic":
            joint_targets = res_qpos

        elif self.action_mode == "arm_kinematic":
            joint_targets = res_qpos            
            
        elif self.action_mode == "joint_absolute":
            joint_targets = joint_actions

        elif self.action_mode == "no_movement":
            joint_targets = self.dof_pos

        elif self.action_mode == "joint_delta_arm_abs_fingers":
            # Arm joints move by small deltas each step; fingers use absolute mapping to limits
            # arm: delta from current dof_pos, scaled down
            if len(self.arm_dof_idxs) > 0:
                arm_actions = joint_actions[:, self.arm_dof_idxs]
                scales = self._get_scaled_absolute_scales(
                    self.base_absolute_scales,
                    self._base_absolute_scales_max,
                    self.action_scale_curriculum_arm,
                )
                arm_targets = self.dof_pos[:, self.arm_dof_idxs] + arm_actions * scales
            # fingers: absolute mapping from [-1,1] to [lower,upper]
            if len(self.finger_dof_idxs) > 0:
                finger_actions = joint_actions[:, self.finger_dof_idxs]
                finger_targets = lower_limit[self.finger_dof_idxs] + (upper_limit[self.finger_dof_idxs] - lower_limit[self.finger_dof_idxs]) * (finger_actions + 1) / 2
            joint_targets = torch.concatenate([arm_targets, finger_targets], dim=-1)
        elif self.action_mode == "joint_delta_on_demo_arm_abs_fingers":
            # Arm joints move by small deltas each step; fingers use absolute mapping to limits
            # arm: delta from current dof_pos, scaled down
            if len(self.arm_dof_idxs) > 0:
                arm_actions = joint_actions[:, self.arm_dof_idxs]
                scales = self._get_scaled_absolute_scales(
                    self.base_absolute_scales,
                    self._base_absolute_scales_max,
                    self.action_scale_curriculum_arm,
                )
                arm_targets = self.curr_res_qpos[:, self.arm_dof_idxs] + arm_actions * scales
            # fingers: absolute mapping from [-1,1] to [lower,upper]
            if len(self.finger_dof_idxs) > 0:
                finger_actions = joint_actions[:, self.finger_dof_idxs]
                finger_targets = lower_limit[self.finger_dof_idxs] + (upper_limit[self.finger_dof_idxs] - lower_limit[self.finger_dof_idxs]) * (finger_actions + 1) / 2
            joint_targets = torch.concatenate([arm_targets, finger_targets], dim=-1)
        elif self.action_mode == "joint_delta_on_demo_arm_fingers":
            # Arm joints move by small deltas each step; fingers use absolute mapping to limits
            # arm: delta from current residual qpos, scaled down
            if len(self.arm_dof_idxs) > 0:
                arm_actions = joint_actions[:, self.arm_dof_idxs]
                scales = self._get_scaled_absolute_scales(
                    self.base_absolute_scales,
                    self._base_absolute_scales_max,
                    self.action_scale_curriculum_arm,
                )
                arm_targets = self.curr_res_qpos[:, self.arm_dof_idxs] + arm_actions * scales
            # fingers: delta from current residual qpos, scaled down
            if len(self.finger_dof_idxs) > 0:
                finger_actions = joint_actions[:, self.finger_dof_idxs]
                scales = self._get_scaled_absolute_scales(
                    self.base_absolute_finger_scales,
                    self._base_absolute_finger_scales_max,
                    self.action_scale_curriculum_finger,
                )
                finger_targets = self.curr_res_qpos[:, self.finger_dof_idxs] + finger_actions * scales
            joint_targets = torch.concatenate([arm_targets, finger_targets], dim=-1)
        elif self.action_mode == "joint_delta_on_demo_arm_fingers_xavier":
            # Arm and finger joints move by deltas from residual qpos using raw policy output (no scaling)
            # Designed to work with Xavier uniform initialization with small gain on final actor layer
            if len(self.arm_dof_idxs) > 0:
                arm_actions = joint_actions[:, self.arm_dof_idxs]
                arm_targets = self.curr_res_qpos[:, self.arm_dof_idxs] + arm_actions
            if len(self.finger_dof_idxs) > 0:
                finger_actions = joint_actions[:, self.finger_dof_idxs]
                finger_targets = self.curr_res_qpos[:, self.finger_dof_idxs] + finger_actions
            joint_targets = torch.concatenate([arm_targets, finger_targets], dim=-1)
        elif self.action_mode == "relative":
            # translates policy action to a delta, then add to previous target & clamp 
            deltas = joint_actions * self.relative_step_size # shape (n_envs, ndof) 
            joint_targets = self.dof_pos + deltas 

        elif self.action_mode == "absolute":
            joint_targets = lower_limit + (upper_limit - lower_limit) * (joint_actions + 1) / 2 # shape (n_envs, ndof)
        
        elif self.action_mode == "hybrid": # only residual on wrist joints, absolute on finger joints, use self.wrist_dof_idxs and self.finger_dof_idxs
            assert self.reference_data is not None, "This action mode needs reference data"
            # from objdex paper: wrist delta actions ±4 centimeters for transition and ±0.5 radian for rotation 
            wrist_actions = torch.clamp(joint_actions[:, self.wrist_dof_idxs], -1, 1) # shape (n_envs, 6)
            wrist_trans_actions = joint_actions[:, self.wrist_dof_idxs[:3]] # shape (n_envs, 3)
            wrist_rot_actions = joint_actions[:, self.wrist_dof_idxs[3:]] # shape (n_envs, 3)
            scale_trans, scale_rot = self.cfg['hybrid_scales']
            wrist_trans = self.curr_res_qpos[:, self.wrist_dof_idxs[:3]] + scale_trans * wrist_actions[:, :3] # shape (n_envs, 3)
            wrist_rot = self.curr_res_qpos[:, self.wrist_dof_idxs[3:]] + scale_rot * wrist_actions[:, 3:6] # shape (n_envs, 3)

            finger_actions = joint_actions[:, self.finger_dof_idxs]
            finger_targets = lower_limit[self.finger_dof_idxs] + (upper_limit[self.finger_dof_idxs] - lower_limit[self.finger_dof_idxs]) * (finger_actions + 1) / 2
            joint_targets = torch.concatenate([wrist_trans, wrist_rot, finger_targets], dim=-1)
        
        elif self.action_mode == "arm_hybrid":
            # Like hybrid, but compute arm joint targets by IK to match wrist pose (trans+rot deltas) then concat with absolute finger targets
            assert self.reference_data is not None, "This action mode needs reference data"
            # If no explicit wrist_dof_idxs (arm+hand) assume arm has 7 joints
            wrist_slice = self.wrist_dof_idxs if len(self.wrist_dof_idxs) > 0 else self.arm_dof_idxs
            wrist_actions = torch.clamp(joint_actions[:, wrist_slice], -1, 1)
            scale_trans, scale_rot = self.cfg['hybrid_scales']
            # derive desired wrist pose (world) from current wrist pose + residual
            ref_wrist_pose = self.reference_data.match_demo_state("wrist_pose_"+self.side_key, self.episode_length_buf)
            # Policy provides delta pose directly: first 3 as delta translation, next 4 as delta quaternion (wxyz)
            desired_pos = ref_wrist_pose[:, :3] + scale_trans * wrist_actions[:, :3]
            delta_q = wrist_actions[:, 3:7]
            # normalize delta quaternion
            delta_q = delta_q / (torch.linalg.norm(delta_q, dim=-1, keepdim=True) + 1e-8)
            desired_quat = quat_mul(delta_q, ref_wrist_pose[:, 3:])

            # Run IK to get arm joint targets for all envs at once (ik_qpos: [n_envs, ndof])
            joint_targets = self.curr_res_qpos.clone()
            try:
                ik_qpos, error = self.backend.inverse_kinematics(
                    self.entity,
                    link_idx=self.wrist_link_idx,
                    pos=desired_pos.detach().cpu().numpy(),
                    quat=desired_quat.detach().cpu().numpy(),
                    init_qpos=self.dof_pos.detach().cpu().numpy(),
                    return_error=True,
                    max_samples=5,
                    max_solver_iters=10,
                    pos_tol=5e-4, # 5 mm
                    rot_tol=5e-3, # 0.28 rads
                )
                # Normalize to torch tensor [n_envs, ndof]
                if isinstance(ik_qpos, torch.Tensor):
                    ik_qpos_t = ik_qpos.to(self.device)
                else:
                    ik_qpos_t = torch.tensor(ik_qpos, dtype=torch.float32, device=self.device)
                if ik_qpos_t.ndim == 1:
                    ik_qpos_t = ik_qpos_t.unsqueeze(0)
                if ik_qpos_t.shape[-1] == self.ndof:
                    joint_targets[:, self.arm_dof_idxs] = ik_qpos_t[:, self.arm_dof_idxs]
                # Log IK error averaged over envs per timestep
                # if error is not None:
                #     err_np = error.detach().cpu().numpy() if isinstance(error, torch.Tensor) else np.asarray(error)
                #     mean_err = float(np.mean(err_np))
                #     step = int(episode_length_buf.max().item()) if isinstance(episode_length_buf, torch.Tensor) else int(np.max(episode_length_buf))
                #     wandb.log({f"ik_error/{self.side}": mean_err}, step=step)
            except Exception as e:
                print(f"Error in IK: {e}")
                pass
            # Fingers absolute like hybrid
            finger_actions = joint_actions[:, self.finger_dof_idxs]
            finger_targets = lower_limit[self.finger_dof_idxs] + (upper_limit[self.finger_dof_idxs] - lower_limit[self.finger_dof_idxs]) * (finger_actions + 1) / 2
            joint_targets[:, self.finger_dof_idxs] = finger_targets
            
        else:
            raise NotImplementedError  
        # ignore the mimic values!
        target_dof_pos = joint_targets[:, self.joint_from_idxs] * self.joint_multipliers # shape (n_envs, ndof), 
        target_dof_pos = torch.clamp(target_dof_pos, lower_limit, upper_limit) 
        new_targets = self.action_moving_avg * target_dof_pos + (1 - self.action_moving_avg) * self.curr_targets 
        new_targets = torch.clamp(new_targets, lower_limit, upper_limit)
        self.prev_targets[:] = self.curr_targets
        self.curr_targets[:] = new_targets 
        return new_targets
    
    def set_lower_joint_limit_scalar(self, scalar):
        self.lower_joint_limit_scalar = scalar
    
    def set_upper_joint_limit_scalar(self, scalar):
        self.upper_joint_limit_scalar = scalar

    def map_joint_targets_to_actions(self, joint_targets):
        """
        Translate joint targets to [-1, 1] normalized actions
        """
        assert self.initialized, "Robot not initialized"
        assert joint_targets.shape[-1] == self.ndof, f"joint_targets.shape={joint_targets.shape} != {self.ndof}"
        assert self.action_mode != 'residual', "Residual action not supported"
        upper_limit = self.dof_limits[:, 1] * self.upper_joint_limit_scalar
        lower_limit = self.dof_limits[:, 0] * self.lower_joint_limit_scalar
        # given the desired joint targets, properly scale and shift to map to correct actions
        joint_targets = torch.clamp(joint_targets, lower_limit, upper_limit)
        joint_targets = (joint_targets - lower_limit) / (upper_limit - lower_limit) * 2 - 1
        # map to actions
        actions = torch.zeros((self.num_envs, self.action_dim), dtype=torch.float32, device=self.device)
        for i, idx in enumerate(self.action_from_idxs):
            actions[:, idx] = joint_targets[:, i]
        return actions

    def reset_idx(self, env_idxs=None, episode_start=None):
        assert self.initialized, "Robot not initialized" 
        if env_idxs is None:
            env_idxs = range(self.num_envs) # reset all!
        if isinstance(env_idxs, int):
            env_idxs = [env_idxs] 
        if len(env_idxs) == 0:
            return
        if episode_start is not None:
            assert episode_start.shape[0] == len(env_idxs), f"episode_start.shape={episode_start.shape} != {len(env_idxs)}" 
        # reset value buffers 
        # Prefer randomized init_qpos (e.g., wrist offsets) for envs where applied; otherwise use reference t=episode_start
        init_qpos_ref = None
        if episode_start is not None and self.reference_data:
            assert self.reference_data.get_joint_seq(side=self.side_key) is not None, "Episode start is provided but reference data is not set"
            init_qpos_ref = self.reference_data.get_joint_seq(side=self.side_key)[episode_start, env_idxs, :] # shape (n_envs, ndof)
        
        # Ensure we have a tensor index on the correct device for all downstream ops
        if not isinstance(env_idxs, torch.Tensor):
            env_idxs = torch.tensor(list(env_idxs), dtype=torch.int64, device=self.device)
        else:
            env_idxs = env_idxs.to(self.device)
        # Build per-env init selection
        if init_qpos_ref is None:
            init_qpos = self.init_qpos[env_idxs, :]
        else:
            rand_mask = self._randomized_init_mask[env_idxs] if hasattr(self, "_randomized_init_mask") else None
            init_qpos = init_qpos_ref.clone().to(self.device)
            if rand_mask is not None and rand_mask.any():
                init_qpos[rand_mask] = self.init_qpos[env_idxs][rand_mask]
        self.dof_pos[env_idxs, :] = init_qpos
        self.dof_vel[env_idxs, :] = 0.0
        self.final_targets[env_idxs, :] = self.curr_targets[env_idxs, :].clone()
        self.curr_targets[env_idxs, :] = init_qpos.clone()
        self.prev_targets[env_idxs, :] = init_qpos.clone()
        self.curr_res_qpos[env_idxs, :] = init_qpos.clone()
        self.curr_demo_retarget[env_idxs, :] = init_qpos.clone()
        # avoid doing this it it might NaN  
        self.backend.set_dofs_position(
            self.entity,
            position=self.dof_pos[env_idxs],
            dofs_idx_local=self.actuated_dof_idxs,
            zero_velocity=True,
            envs_idx=env_idxs,
        ) 
 
        self.backend.zero_all_dofs_velocity(self.entity, envs_idx=env_idxs)
        
        prev_kpt_pos = self.kpt_pos[env_idxs, :].clone()
        new_kpt_pos = self.backend.get_links_pos(self.entity)[:, self.kpt_link_idxs, :].to(self.device) 
        self.kpt_pos = self.kpt_pos.to(self.device)
        self.kpt_pos[env_idxs] = new_kpt_pos[env_idxs]
        # reset wrist pose
        self.wrist_pose = self.wrist_pose.to(self.device)
        self.wrist_pose[env_idxs, :3] = new_kpt_pos[env_idxs, self.wrist_link_idx, :].to(self.device)
        quat = self.backend.get_links_quat(self.entity).to(self.device)
        self.wrist_pose[env_idxs, 3:] = quat[env_idxs, self.wrist_link_idx, :]
   
        # self.contact_forces[env_idxs, :] = 0.0
        self.control_forces[env_idxs, :] = 0.0
        self.episode_length_buf[env_idxs] = 0 
        if episode_start is not None:
            self.episode_length_buf[env_idxs] = episode_start
        # self.episode_data = defaultdict(list) NOTE: only clear this after flush is called 
    
    def check_env_idxs(self, env_idxs):
        if env_idxs is None:
            env_idxs = range(self.num_envs)
        if isinstance(env_idxs, int):
            env_idxs = [env_idxs]
        return env_idxs

    def set_joint_position(self, joint_targets, joint_idxs=[], env_idxs=None):
        assert self.initialized, "Robot not initialized"
        env_idxs = self.check_env_idxs(env_idxs)
        if len(joint_idxs) == 0:
            assert joint_targets.shape[-1] == self.ndof, f"joint_targets.shape={joint_targets.shape} != {self.ndof}"
            joint_idxs = self.actuated_dof_idxs
        self.backend.set_dofs_position(
            self.entity,
            position=joint_targets,
            dofs_idx_local=joint_idxs,
            zero_velocity=True,
            envs_idx=env_idxs,
        ) 
        self.dof_pos[env_idxs] = joint_targets
        self.prev_targets[env_idxs] = joint_targets
        self.curr_targets[env_idxs] = joint_targets #self.entity.get_dofs_position(envs_idx=env_idxs)
        self.update_value_buffers()

    def get_wrist_xyz_joints(self):
        # return joint_idxs for wrist joints xyz 
        idxs = []
        for word in ['forearm_tx', 'forearm_ty', 'forearm_tz']:
            for joint in self.actuated_joints:
                if word in joint.name:
                    idxs.append(joint.dof_idx_local)
        return idxs
    
    def get_control_force(self):
        return self.backend.get_dofs_control_force(self.entity, dofs_idx_local=self.actuated_dof_idxs)

    def control_joint_position(self, joint_targets, joint_idxs=[], env_idxs=None):
        assert self.initialized, "Robot not initialized"
        env_idxs = self.check_env_idxs(env_idxs)
        if len(joint_idxs) == 0:
            assert joint_targets.shape[-1] == self.ndof, f"joint_targets.shape={joint_targets.shape} != {self.ndof}"
            joint_idxs = self.actuated_dof_idxs
        upper_limit = self.dof_limits[:, 1] * self.upper_joint_limit_scalar # shape (n_envs,)
        lower_limit = self.dof_limits[:, 0] * self.lower_joint_limit_scalar # shape shape (n_envs,)  
        joint_targets = torch.clamp(joint_targets, lower_limit, upper_limit)
        self.backend.control_dofs_position(
            self.entity,
            joint_targets,
            dofs_idx_local=joint_idxs,
            envs_idx=env_idxs,
        ) 
        self.prev_targets[:] = self.curr_targets
        self.curr_targets[:] = joint_targets
        return

    def step(self, actions, env_idxs=None, is_target_dof=False):
        assert self.initialized, "Robot not initialized"
        # translate the actions to target dof positions
        if not is_target_dof:
            #TODO: remove this, have retargeting not depend on this function here
            target_dof_pos = self.translate_actions(actions) # NOTE: not used for env != control frequency
        else:
            target_dof_pos = actions

        if env_idxs is not None:
            target_dof_pos = target_dof_pos[env_idxs]
        if self.wrist_only:
            self.backend.control_dofs_position(
                self.entity,
                target_dof_pos[:, :6], 
                self.wrist_dof_idxs,
                envs_idx=env_idxs
            )
        else: 
            self.backend.control_dofs_position(
                self.entity,
                target_dof_pos, 
                self.actuated_dof_idxs,
                envs_idx=env_idxs
                )
            # DEBUG: import ipdb; ipdb.set_trace()
            # self.entity.set_dofs_position(
            #     position=target_dof_pos,
            #     dofs_idx_local=self.actuated_dof_idxs,
            #     envs_idx=env_idxs
            # )
        # NOTE: step the scene in the main thread
        self.episode_length_buf += 1
        self.update_demo_retarget() # update the demo retarget so that the next demo step is passed to the model as part of the obs (fixes off by 1 error)
        return 
    
    def get_bc_dist(self):
        # returns current joint target and residual qpos distance
        err = 0.5 * (self.curr_targets - self.curr_res_qpos).pow(2) # shape (n_envs, num_joints)
        # normalize with joint range 
        err /= self.dof_range
        return err

    def get_finger_bc_dist(self):
        err = 0.5 * (self.curr_targets[:, self.finger_dof_idxs] - self.curr_res_qpos[:, self.finger_dof_idxs]).pow(2) # shape (n_envs, num_joints)
        err /= self.dof_range[self.finger_dof_idxs]
        return err

    def flush_episode_data(self):
        if len(self.episode_data) == 0:
            return dict()
        jnames = self.actuated_dof_names    
        kpt_names = self.kpt_link_names
        qpos_dict = dict()
        qpos_targets_dict = dict()
        for i, name in enumerate(jnames):  
            joint_qpos = torch.stack(
                [step_data[:, i] for step_data in self.episode_data['qpos']], dim=0
            )
            if joint_qpos.shape[0] == 1: # shape (num_steps=1, num_envs)
                joint_qpos = joint_qpos[0]
            qpos_dict[name] = joint_qpos
            joint_target = torch.stack(
                [step_data[:, i] for step_data in self.episode_data['qpos_targets']], dim=0
            )
            if joint_target.shape[0] == 1: # shape (num_steps=1, num_envs)
                joint_target = joint_target[0]
            qpos_targets_dict[name] = joint_target # shape (num_step, num_envs) 

        _data = dict(
            joint_qpos=qpos_dict,
            joint_targets=qpos_targets_dict,
            kpt_pos=torch.stack(self.episode_data['kpt_pos'], dim=0), # (num_frames, num_kpts, 3)
            kpt_names=kpt_names, 
            wrist_pose=torch.stack(self.episode_data['wrist_pose'], dim=0), # (num_frames, 7)
            wrist_link_name=self.wrist_link_name,
        )
        self.episode_data = defaultdict(list)
        return _data
    
    def get_control_errors(self):
        err = torch.norm(self.curr_targets - self.dof_pos, p=2, dim=-1) # shape (n_envs,)
        return err

    def collect_data_step(self, collect_all_envs=False):
        if not self.collect_data:
            print("Not collecting data")
            return 
        self.update_value_buffers() 
        
        env_ids = [0]
        if collect_all_envs:
            env_ids = range(self.num_envs)
        # save torch tensors, should be more numerically accurate
        self.episode_data['qpos'].append(self.dof_pos[env_ids].clone())
        self.episode_data['qpos_targets'].append(self.curr_targets[env_ids].clone())
        self.episode_data['kpt_pos'].append(self.kpt_pos[env_ids].clone())
        self.episode_data['wrist_pose'].append(self.wrist_pose[env_ids].clone())
