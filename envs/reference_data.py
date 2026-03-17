import numpy as np
import torch
from typing import Dict, List, Optional, Tuple, Union
import copy
from envs.augmentations import transform_poses_TN7, transform_points_TND3, linspace_batch, slerp_batch, smooth_arm_joints
import time

class ReferenceData:
    """
    Lightweight container for demo_data and retarget_data with simple getters.

    Exposes:
    - get_object_demo_states() -> torch.Tensor [T, N, 8]
    - match_demo_state(key, episode_length_buf) -> torch.Tensor [N, ...]
    - get_joint_seq(side, joint_names, num_envs=None) -> torch.Tensor [T, N, D]
    - get_joint_pos_at_t(side, joint_names, episode_length_buf) -> torch.Tensor [N, D]
    - get_demo_length() -> int

    Goal:
    - used for reward computation
    - used to set robot and object state ONLY if starting from a specific timestep
    """

    def __init__(self, demo_data: Dict, retarget_data: Dict, device: torch.device, num_envs: Optional[int] = None, env_frequency: int = 60, control_frequency: int = 60, clip_length: int = None):
        self.device = device
        self.num_envs = num_envs
        self.demo_data: Dict = demo_data or {}
        self.retarget_data: Dict = retarget_data or {}
        self.joint_names: Dict[str, List[str]] = {}
        self.num_repetitions = int(env_frequency // control_frequency)
        self.clip_length = clip_length

        for side in ["left", "right"]:
            if self.retarget_data != {} and "init_qpos" in self.retarget_data[side]:
                self.joint_names[side] = list(self.retarget_data[side]["init_qpos"].keys())
        self._demo_tensors: Dict[str, torch.Tensor] = {}
        for key in [
            "obj_pos",
            "obj_quat",
            "obj_arti",
            "contact_links_left",
            "contact_links_right",
            "contact_force_normal_left",
            "contact_force_normal_right",
            "contact_forces_left",
            "contact_forces_right",
        ]:
            if key in self.demo_data and self.demo_data[key] is not None:
                arr = self.demo_data[key]
                if isinstance(arr, torch.Tensor):
                    ten = arr.to(self.device)
                else:
                    ten = torch.tensor(np.asarray(arr), dtype=torch.float32, device=self.device)
                ten = ten.unsqueeze(1) if 'obj' in key and (ten.ndim == 1 or ten.shape[1] != 1) else ten
                # Ensure env dim N equals num_envs (if provided) by repeating when N==1
                if self.num_envs is not None and ten.ndim >= 2 and ten.shape[1] == 1 and self.num_envs > 1:
                    repeat_tail = [1] * (ten.ndim - 2)
                    ten = ten.repeat(1, self.num_envs, *repeat_tail)
                
                # ten = self._repeat_timesteps(ten)
                self._demo_tensors[key] = ten

        # Demo length from object position if available, else best-effort from other keys
        if "obj_pos" in self._demo_tensors:
            self._demo_length = int(self._demo_tensors["obj_pos"].shape[0])
        elif len(self._demo_tensors) > 0:
            any_key = next(iter(self._demo_tensors.keys()))
            self._demo_length = int(self._demo_tensors[any_key].shape[0])
        else:
            self._demo_length = 0
        # Validate T consistent across all demo keys
        if self._demo_length > 0:
            for k, v in self._demo_tensors.items():
                assert v.shape[0] == self._demo_length, f"First dim size mismatch for {k}: {v.shape[0]} vs {self._demo_length}"

        # Optional retarget tensors per side
        # Support both structures seen in codebase:
        #  - residual_qpos: Dict[joint_name] -> (T,) or (T, N)
        #  - joint_qpos:    Dict[joint_name] -> (T,) or (T, N)
        #  - kpts_data: {kpt_pos: (T, N, K, 3), kpt_names: (K,)}
        #  - wrist_pose: (T, N, 7)
        self._retarget_tensors: Dict[str, Dict] = {"left": {}, "right": {}}
        for side in ["left", "right"]:
            side_data = self.retarget_data.get(side, {})
            # kpts
            if "kpts_data" in side_data:
                kpt_pos = side_data["kpts_data"].get("kpt_pos")
                ten = kpt_pos.to(self.device) if isinstance(kpt_pos, torch.Tensor) else torch.tensor(np.asarray(kpt_pos), device=self.device)
                if self.num_envs is not None and ten.ndim >= 2 and ten.shape[1] == 1 and self.num_envs > 1:
                    repeat_tail = [1] * (ten.ndim - 2)
                    ten = ten.repeat(1, self.num_envs, *repeat_tail)
                # ten = self._repeat_timesteps(ten)
                self._retarget_tensors[side]["kpts_pos"] = ten
            # wrist pose
            if "wrist_pose" in side_data:
                wp = side_data["wrist_pose"]
                ten = wp.to(self.device) if isinstance(wp, torch.Tensor) else torch.tensor(np.asarray(wp), device=self.device)
                if self.num_envs is not None and ten.ndim >= 2 and ten.shape[1] == 1 and self.num_envs > 1:
                    repeat_tail = [1] * (ten.ndim - 2)
                    ten = ten.repeat(1, self.num_envs, *repeat_tail)
                
                # ten = self._repeat_timesteps(ten)
                self._retarget_tensors[side]["wrist_pose"] = ten

            # joint qpos
            if "residual_qpos" in side_data:
                self.set_joint_seq(side)
        self._initial_demo_tensors = copy.deepcopy(self._demo_tensors)
        self._initial_retarget_tensors = copy.deepcopy(self._retarget_tensors)
        
        # Compute sustained force range (cached)
        self._sustained_force_start: Optional[torch.Tensor] = None
        self._sustained_force_end: Optional[torch.Tensor] = None

    def get_demo_length(self) -> int:
        return self._demo_length * self.num_repetitions

    def set_robots(self, robots):
        self.robots = robots

    def _repeat_timesteps(self, tensor: torch.Tensor):
        if self.num_repetitions <= 1:
            return tensor
        
        return torch.repeat_interleave(tensor, self.num_repetitions, dim=0)
    
    def _clamp_t(self, episode_length_buf: torch.Tensor, length: int) -> torch.Tensor:
        if length <= 0:
            return torch.zeros_like(episode_length_buf)
        return torch.where(
            episode_length_buf >= length, torch.tensor(length - 1, device=episode_length_buf.device, dtype=episode_length_buf.dtype), episode_length_buf
        )

    def get_object_demo_states(self, repeated: bool = True) -> torch.Tensor:
        """Return [T, N, 8] = [x,y,z, qw,qx,qy,qz, arti] on device."""
        assert "obj_pos" in self._demo_tensors and "obj_quat" in self._demo_tensors and "obj_arti" in self._demo_tensors, (
            "obj_pos/obj_quat/obj_arti must exist in demo_data"
        )
        pos = self._demo_tensors["obj_pos"]  # (T, N, 3)
        quat = self._demo_tensors["obj_quat"]  # (T, N, 4)
        arti = self._demo_tensors["obj_arti"]  # (T, N) or (T, N, 1)
        if arti.ndim == 2:
            arti = arti.unsqueeze(-1)
        states = torch.cat([pos, quat, arti], dim=-1)  # (T, N, 8)
        # Validate env dimension against expected num_envs, if provided
        if self.num_envs is not None:
            assert states.shape[1] == self.num_envs or states.shape[1] == 1, (
                f"Need demo_states.shape[1]== {self.num_envs} or 1, but got {states.shape}"
            )
        if repeated:
            states = self._repeat_timesteps(states)
        return states

    def match_demo_state(self, key: str, episode_length_buf: torch.Tensor) -> torch.Tensor:
        """Select per-env demo tensors at current episode steps. Returns [N, ...]."""
        episode_length_buf = episode_length_buf // self.num_repetitions
        # Demo keys directly stored
        if key in self._demo_tensors:
            ten = self._demo_tensors[key]
            t_idx = self._clamp_t(episode_length_buf, ten.shape[0])
            return ten[t_idx, torch.arange(self.num_envs, device=ten.device)]
        # Retarget-derived keys
        if key.startswith("kpts_"):
            side = "left" if key.endswith("left") else ("right" if key.endswith("right") else None)
            assert side is not None and self._retarget_tensors[side]["kpts_pos"] is not None, f"Key {key} not available"
            ten = self._retarget_tensors[side]["kpts_pos"]
            t_idx = self._clamp_t(episode_length_buf, ten.shape[0])
            return ten[t_idx, torch.arange(self.num_envs, device=ten.device)]
        if key.startswith("wrist_pose_"):
            side = "left" if key.endswith("left") else ("right" if key.endswith("right") else None)
            assert side is not None and self._retarget_tensors[side]["wrist_pose"] is not None, f"Key {key} not available"
            ten = self._retarget_tensors[side]["wrist_pose"]
            t_idx = self._clamp_t(episode_length_buf, ten.shape[0])
            return ten[t_idx, torch.arange(self.num_envs, device=ten.device)]
        raise KeyError(f"Unknown demo key: {key}")

    def has_demo_key(self, key: str) -> bool:
        if key in self._demo_tensors:
            return True
        if key.startswith("kpts_"):
            side = "left" if key.endswith("left") else ("right" if key.endswith("right") else None)
            return side is not None and self._retarget_tensors.get(side) is not None
        if key.startswith("wrist_pose_"):
            side = "left" if key.endswith("left") else ("right" if key.endswith("right") else None)
            return side is not None and self._retarget_tensors.get(side) is not None
        return False

    def set_joint_seq(self, side: str) -> torch.Tensor:
        """Return stacked joint positions [T, N, D] for the given joint order.
        Broadcast envs if needed when source has N=1 and num_envs>1.
        """
        joint_names = self.joint_names[side]
        if "joint_qpos" in self._retarget_tensors[side]:
            seq = self._retarget_tensors[side]["joint_qpos"]
            if self.num_envs is not None and seq.shape[1] == 1 and self.num_envs > 1:
                return seq.repeat(1, self.num_envs, 1)
            return seq

        stacked = torch.zeros((self._demo_length, self.num_envs, len(joint_names)), dtype=torch.float32, device=self.device)
        for d, jn in enumerate(joint_names):
            assert jn in self.retarget_data[side]["residual_qpos"], f"Joint {jn} not found in retarget data for side {side}"
            val = torch.tensor(self.retarget_data[side]["residual_qpos"][jn], device=self.device)
            if val.ndim == 1:
                val = val.unsqueeze(1)
            if val.shape[1] == 1 and self.num_envs > 1:
                val = val.repeat(1, self.num_envs)
            stacked[:, :, d] = val
        
        # stacked = self._repeat_timesteps(stacked)
        self._retarget_tensors[side]["joint_qpos"] = stacked

    def get_joint_seq(self, side: str) -> torch.Tensor:
        if self._retarget_tensors[side] == {}:
            return None
        return self._repeat_timesteps(self._retarget_tensors[side]["joint_qpos"])

    def get_retarget_data(self, side: Optional[str] = None) -> Dict:
        if side is None:
            return self.retarget_data
        return self.retarget_data.get(side, {})

    def transform_reference_data(
        self, 
        env_idxs: torch.Tensor, 
        transformation_matrices: torch.Tensor, 
        keys_to_transform: List[str] = None,
        rotation_center: Optional[torch.Tensor] = None
    ):
        """Transform reference data for specified environments.
        
        Args:
            env_idxs: Environment indices to transform
            transformation_matrices: [N_sub, 4, 4] transformation matrices
            keys_to_transform: List of keys to transform
            rotation_center: If provided, the translation component is adjusted so that 
                the final object position is relative to OBJ_DEFAULT_POS. This accounts for 
                references that have different initial object positions.
        """
        # transformation_matrices: [N_sub,4,4] for selected env_idxs
        assert transformation_matrices.ndim == 3 and transformation_matrices.shape[-2:] == (4, 4)
                
        Tm = transformation_matrices.unsqueeze(0).expand(self._demo_length, -1, -1, -1)  # [T,N_sub,4,4]
        R = Tm[:, :, :3, :3]  # [T,N_sub,3,3]
        t = Tm[:, :, :3, 3]   # [T,N_sub,3]
        ############################## Transform reference data ###########################################################
        #NOTE: We do not change the qpos as the action mode can be dependent on the qpos; only transform quantitites that are used for reward and resets
        # Object poses
        if 'object' in keys_to_transform and all(k in self._initial_demo_tensors for k in ["obj_pos", "obj_quat"]):
            pos0 = self._initial_demo_tensors["obj_pos"][:, env_idxs]
            quat0 = self._initial_demo_tensors["obj_quat"][:, env_idxs]
            obj_new = transform_poses_TN7(torch.cat([pos0, quat0], dim=-1), R, t)
            self._demo_tensors["obj_pos"][:, env_idxs] = obj_new[:, :, :3]
            self._demo_tensors["obj_quat"][:, env_idxs] = obj_new[:, :, 3:7]
        
        # Wrist poses per side
        for side in ["left", "right"]:
            wp0 = self._initial_retarget_tensors[side].get("wrist_pose", None)
            if wp0 is not None and 'wrist_pose' in keys_to_transform:
                wp_new = transform_poses_TN7(wp0[:, env_idxs], R, t)
                self._retarget_tensors[side]["wrist_pose"][:, env_idxs] = wp_new

            # Keypoints [T,N,K,3]
            kp0 = self._initial_retarget_tensors[side].get("kpts_pos", None)
            if kp0 is not None and 'kpts_pos' in keys_to_transform:
                kp_new = transform_points_TND3(kp0[:, env_idxs], R, t)
                self._retarget_tensors[side]["kpts_pos"][:, env_idxs] = kp_new
            # Contact links [T,N,P,L,3] if present, contact links valid does not need to be transformed
            key = f"contact_links_{side}"
            if key in self._initial_demo_tensors and 'contact_links' in keys_to_transform:
                cl = self._initial_demo_tensors[key][:, env_idxs]
                if cl is not None and cl.ndim == 5 and (cl.shape[-1] == 3 or cl.shape[-1] == 4): # either 3 [x][y][z] or 4 [x][y][z][part_id]
                    cl_new = cl.clone()
                    tpts = transform_points_TND3(
                        cl[..., :3].reshape(cl.shape[0], cl.shape[1], -1, 3), R, t
                    ).reshape_as(cl_new[..., :3])
                    mask = (cl_new[..., :3] != 0).any(dim=-1, keepdim=True)
                    cl_new[..., :3] = torch.where(mask, tpts, cl_new[..., :3])
                    self._demo_tensors[key][:, env_idxs] = cl_new.reshape_as(cl)