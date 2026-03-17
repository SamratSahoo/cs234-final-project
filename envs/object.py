import os
import cv2
import torch
import numpy as np
from os.path import join
from pathlib import Path
from collections import defaultdict
import random
from envs.utils.math_utils import matrix_from_quat
from envs.augmentations import transform_poses_TN7
from envs.utils.asset_utils import get_asset_path
from envs.constants import EnvConstants


def _object_asset_dir(name):
    """Resolve object asset directory: assets/{name}/ (new) or assets/arctic/{name}/ (legacy)."""
    obj_dir = get_asset_path(name)
    if obj_dir.exists() and obj_dir.is_dir():
        return Path(obj_dir)
    arctic_base = get_asset_path("arctic")
    legacy_dir = Path(arctic_base) / name
    if legacy_dir.exists() and legacy_dir.is_dir():
        return legacy_dir
    raise FileNotFoundError(
        f"Object asset dir not found for name={name}. Tried: {obj_dir}, {legacy_dir}"
    )


def _resolve_path(obj_dir, *candidates):
    """Return the first path under obj_dir that exists. obj_dir is Path."""
    for rel in candidates:
        p = Path(obj_dir) / rel
        if p.exists():
            return str(p)
    return None


def get_arctic_object_cfg(name="box", convexify=True, decomp=True, texture_mesh=False):
    obj_cfg = {
        "name": name,
        "base_init_pos": [0.0, 0.0, 0.3],
        "base_init_quat": [1.0, 0.0, 0.0, 0.0],
        "base_init_qpos": [0.0],
        "num_sample_vertices": 300,
        "convexify": convexify,
        "fixed": False,
        "actuated": False,
        "kp": 1000.0,
        "kv": 100.0,
        "force_range": 200.0,
        "collect_data": False,
        "offset_pos": [0.0, 0.0, 0.0],
        "color": None,
        "show_link_frame": False,
    }

    obj_dir = _object_asset_dir(name)

    if decomp:
        urdf_path = _resolve_path(obj_dir, f"{name}_decomp.urdf", join("decomp", f"{name}_decomp.urdf"))
        if urdf_path is None:
            raise FileNotFoundError(f"Decomp URDF not found for {name} under {obj_dir}")
        print(f"Using the decomp-ed urdf: {urdf_path}")
    else:
        urdf_path = _resolve_path(obj_dir, f"{name}.urdf")
        if urdf_path is None:
            raise FileNotFoundError(f"URDF not found for {name} under {obj_dir}")
    obj_cfg["urdf_path"] = urdf_path

    if texture_mesh:
        obj_cfg["texture_meshes"] = dict()
        for part in ["top", "bottom"]:
            mesh_fname = obj_dir / f"{part}_textured.obj"
            mesh_tex = obj_dir / f"{part}_texture.jpg"
            if mesh_fname.exists() and mesh_tex.exists():
                obj_cfg["texture_meshes"][part] = dict(fname=str(mesh_fname), tex=str(mesh_tex))

    if name == "box":
        obj_cfg["base_init_pos"] = list(EnvConstants.OBJ_DEFAULT_POS)
        obj_cfg["base_init_quat"] = list(EnvConstants.OBJ_DEFAULT_ROT)

    bottom = _resolve_path(obj_dir, "bottom_watertight_tiny.stl", "bottom_watertight_tiny.obj")
    top = _resolve_path(obj_dir, "top_watertight_tiny.stl", "top_watertight_tiny.obj")
    if bottom is None:
        raise FileNotFoundError(f"Bottom mesh not found for {name} under {obj_dir}")
    if top is None:
        raise FileNotFoundError(f"Top mesh not found for {name} under {obj_dir}")
    obj_cfg["bottom_mesh_fname"] = bottom
    obj_cfg["top_mesh_fname"] = top

    return obj_cfg

class ArticulatedObject:
    """ Assume only one joint """
    def __init__(
        self, 
        obj_cfg, 
        device, 
        backend, 
        num_envs,
        scale=1.0,
        obs_scale={'contact_norm': 0.05, 'root_lin_vel': 2.0, 'root_ang_vel': 0.25},
        reference_data=None,
        offset_pos=None,
        visualize_contact=False,   
        disable_collision=False
    ):
        self.name = obj_cfg["name"]
        self.cfg = obj_cfg
        self.kp = obj_cfg["kp"]
        self.kv = obj_cfg["kv"]
        self.force_range = obj_cfg["force_range"]
        self.device = device
        self.initialized = False
        self.heterogenous_demo_states = False
        if offset_pos is None:
            self.offset_pos = torch.zeros(3, device=device)
        else:
            self.offset_pos = offset_pos
        self.entity = None
        self.num_joints = 1 
        self.dof_idxs = None
        self.obs_scale = obs_scale
        self.base_pos = obj_cfg["base_init_pos"]
        self.base_quat = obj_cfg["base_init_quat"]
        self.base_pos = torch.tensor(self.base_pos, dtype=torch.float32, device=self.device)
        self.base_quat = torch.tensor(self.base_quat, dtype=torch.float32, device=self.device)
        self.init_qpos = torch.tensor(obj_cfg["base_init_qpos"], dtype=torch.float32, device=self.device)
        self.demo_dofs = None
        self.num_demo_frames = 0
        self.num_envs = num_envs
        
        self.reference_data = reference_data
        if self.reference_data is not None and self.reference_data.get_demo_length() > 0:
            # set from reference data now; actual placement done post build
            self.num_demo_frames = self.reference_data.get_demo_length()
        self.backend = backend
        self.scale = scale
        print(f"obj_cfg['override_asset_path']={obj_cfg['override_asset_path']}")
        if obj_cfg.get('override_asset_path', False):
            assert os.path.exists(obj_cfg['override_asset_path'])
            self.cfg['urdf_path'] = obj_cfg['override_asset_path']
        
        # NOTE: the object pos and quat are set in the post_scene_build_setup
        fixed_flag = bool(self.cfg.get("fixed", False))
        entity = self.backend.add_entity(
            morph_type='urdf',
            morph_kwargs=dict(
                fixed=fixed_flag,
                # Genesis requires this when setting env-specific poses for fixed links
                # that have geometry (common in multi-env demo playback/retargeting).
                batch_fixed_verts=bool(fixed_flag and self.num_envs > 1),
                file=self.cfg["urdf_path"],
                pos=self.base_pos.cpu().numpy(),
                quat=self.base_quat.cpu().numpy(),
                convexify=self.cfg.get("convexify", True),
                recompute_inertia=False,
                collision=(not disable_collision), 
                visualization=(False if 'texture_meshes' in obj_cfg else True),
                scale=self.scale,
            ),
            surface_type='smooth',
            surface_kwargs=dict(color=obj_cfg.get("color")) if obj_cfg.get("color") is not None else None,
        )

        movable_joints = [joint for joint in entity.joints if joint.type in [backend.JOINT_TYPE_REVOLUTE, backend.JOINT_TYPE_PRISMATIC]]
        assert len(movable_joints) == 1, f"len(movable_joints)={len(movable_joints)}"

        self.texture_meshes = dict()
        if 'texture_meshes' in obj_cfg:
            # add two more meshes for top and bottom
            for part, info in obj_cfg["texture_meshes"].items():
                mesh = backend.add_entity(
                    morph_type='mesh',
                    morph_kwargs=dict(
                        file=info["fname"],
                        fixed=False,
                        scale=0.001 * self.scale,
                        collision=False,  
                    ),
                    surface_type='default',
                    surface_kwargs=dict(image_path=info["tex"]),
                )
                self.texture_meshes[part] = mesh
        self.link_frames = dict()
        if obj_cfg.get("show_link_frame", False):
            for part in ["top", "bottom"]: 
                for axis, color in zip(["x", "y", "z"], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]):
                    mesh = backend.add_entity(
                        morph_type='mesh',
                        morph_kwargs=dict(
                            file=f"/home/mandi/chiral/assets/{axis}_axis.stl",
                            fixed=False,
                            scale=0.2 * self.scale,
                            collision=False,  
                        ),
                        surface_type='rough',
                        surface_kwargs=dict(color=color)
                    )
                    self.link_frames[f"{part}_{axis}"] = mesh
            
        links = backend.get_links(entity)
        self.n_links = len(links)
        self.link_names = [link.name for link in links]
        self.coll_idxs_global = [link.idx for link in links if len(link.geoms) > 0]

        assert all([isinstance(joint.dof_idx_local, int) for joint in movable_joints]), "Only one dof per joint is supported"
        self.dof_idxs = [joint.dof_idx_local for joint in movable_joints]
        self.actuated = self.cfg.get("actuated", False)
        
        self.entity = entity
        self.initialize_value_buffers()
        self.initialized = True
        self.obs_dim, self.obs_dims = self.compute_obs_dim()
        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.int32)

        self.collect_data = self.cfg.get("collect_data", False)
        if self.collect_data:
            print("Collecting data from object")
        self.episode_data = defaultdict(list)
        self.post_built = False
    
    def post_scene_build_setup(self):
        obj_cfg = self.cfg  
        if self.actuated and self.reference_data:
            assert not self.heterogenous_demo_states, "heterogenous_demo_states not supposed with actuated object"
            # set kp kv!
            self.set_joint_gains(self.kp, self.kv, self.force_range)
            demo_dofs = [] # use this to control actuated obj
            for i in range(self.reference_data.get_object_demo_states().shape[0]):
                _state = self.reference_data.get_object_demo_states()[i]  # Already (num_envs, state_dim)
                self.set_object_state(
                    root_pos=_state[:, :3],
                    root_quat=_state[:, 3:7],
                    joint_qpos=_state[:, 7:8],
                )
                dofs_pos = self.backend.get_dofs_position(self.entity)
                demo_dofs.append(dofs_pos[0])
            self.demo_dofs = torch.stack(demo_dofs, dim=0)

        if self.reference_data and self.reference_data.get_object_demo_states() is not None:
            self.set_object_state(
                root_pos=self.reference_data.get_object_demo_states()[0, :, :3],
                root_quat=self.reference_data.get_object_demo_states()[0, :, 3:7],
                joint_qpos=self.reference_data.get_object_demo_states()[0, :, 7:8],
            )
            self.init_qpos = self.reference_data.get_object_demo_states()[0, :, 7:8].clone()
        self.post_built = True      

    def fill_gain_tensor(self, val, num_dofs, num_envs, device):
        # shape is either 1d, num_dofs, or num_envs x num_dofs, fill in the missing dim 
        if isinstance(val, (int, float)):
            val = torch.tensor([val], dtype=torch.float32, device=self.device)
            batched_val = val.repeat(num_dofs)[None].repeat(num_envs, 1)
        elif isinstance(val, torch.Tensor):
            if len(val.shape) == 1 and val.shape[0] == num_dofs:
                batched_val = val[None].repeat(num_envs, 1) # (num_dofs,) -> (1, num_dofs) -> (num_envs, num_dofs)
            elif len(val.shape) == 1 and val.shape[0] == 1:
                batched_val = val.repeat(num_dofs)[None].repeat(num_envs, 1) # (1,) -> (1, num_dofs) -> (num_envs, num_dofs)
            elif len(val.shape) == 1 and val.shape[0] == num_envs:
                batched_val = val[:, None].repeat(1, num_dofs) # (num_envs,) -> (num_envs, 1) -> (num_envs, num_dofs)
            else:
                assert val.shape == (num_envs, num_dofs), f"val.shape={val.shape}"
                batched_val = val
        else:
            raise not NotImplementedError
        if num_envs == 1:
            batched_val = batched_val[0] # remove first dim
        return batched_val.to(device)

    def set_joint_gains(self, kp=None, kv=None, force_range=None, env_idxs=None):
        # When env_idxs is None, Genesis expects 1D tensors to broadcast to all envs
        # When env_idxs is specified, use num_envs for batching
        num_envs = self.num_envs if env_idxs is None else len(env_idxs)
        env_idxs = np.arange(num_envs) if env_idxs is None else env_idxs
        dof_idxs = [i for i in range(7)]
        num_dofs = len(dof_idxs)
        if kp is not None:
            is_num = type(kp) == int or type(kp) == float
            batched_kp = self.fill_gain_tensor(kp if is_num else kp[:, dof_idxs], num_dofs, num_envs, self.device) 
            self.backend.set_dofs_kp(self.entity, batched_kp, dof_idxs, envs_idx=env_idxs)
        if kv is not None:
            is_num = type(kv) == int or type(kv) == float
            batched_kv = self.fill_gain_tensor(kv if is_num else kv[:, dof_idxs], num_dofs, num_envs, self.device)
            self.backend.set_dofs_kv(self.entity, batched_kv, dof_idxs, envs_idx=env_idxs)
        if force_range is not None:
            is_num = type(force_range) == int or type(force_range) == float
            lower_f = self.fill_gain_tensor(-1 * (force_range if is_num else force_range[:, dof_idxs]), num_dofs, num_envs, self.device)
            upper_f = self.fill_gain_tensor((force_range if is_num else force_range[:, dof_idxs]), num_dofs, num_envs, self.device)
            self.backend.set_dofs_force_range(self.entity, lower_f, upper_f, dof_idxs, envs_idx=env_idxs)
        self.backend.zero_all_dofs_velocity(self.entity, envs_idx=env_idxs) 
     
    def sample_mesh_vertices(self, num_samples: int, part="top", seed=42) -> torch.Tensor:
        import trimesh
        mesh_fname = self.cfg[f"{part}_mesh_fname"]
        mesh = trimesh.load(mesh_fname)
        vertices = mesh.vertices
        num_vertices = vertices.shape[0]
        replace = num_samples > num_vertices 
        # make this deterministic
        np.random.seed(seed)
        idxs = np.random.choice(num_vertices, num_samples, replace=replace)
        return torch.tensor(vertices[idxs], dtype=torch.float32)

    def initialize_value_buffers(self):
        self.root_pos = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self.root_quat = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)
        
        self.root_ang_vel = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self.root_lin_vel = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)

        self.part_pos = torch.zeros((self.num_envs, self.n_links, 3), dtype=torch.float32, device=self.device)
        self.part_quat = torch.zeros((self.num_envs, self.n_links, 4), dtype=torch.float32, device=self.device)

        self.dof_pos = torch.zeros((self.num_envs, self.num_joints), dtype=torch.float32, device=self.device)
        self.dof_vel = torch.zeros((self.num_envs, self.num_joints), dtype=torch.float32, device=self.device)
        
        self.contact_force = torch.zeros((self.num_envs, self.n_links, 3), dtype=torch.float32, device=self.device)
        self.state_diff = torch.zeros((self.num_envs, 8), dtype=torch.float32, device=self.device)

    def update_value_buffers(self):
        assert self.initialized, "Object not initialized"
        entity = self.entity
        assert self.dof_idxs is not None, "dof_idxs is None"
        self.root_pos[:] = self.backend.get_pos(entity)
        self.root_quat[:] = self.backend.get_quat(entity)
        self.root_ang_vel[:] = self.backend.get_ang_vel(entity)
        self.root_lin_vel[:] = self.backend.get_lin_vel(entity)

        self.part_pos[:] = self.backend.get_links_pos(entity) # this contains both parts!
        self.part_quat[:] = self.backend.get_links_quat(entity)

        self.dof_pos[:] = self.backend.get_dofs_position(entity, self.dof_idxs)
        self.dof_vel[:] = self.backend.get_dofs_velocity(entity, self.dof_idxs)
        self.contact_force[:] = self.backend.get_links_net_contact_force(entity)
        if self.reference_data and self.reference_data.get_object_demo_states() is not None:
            demo_goal_t = torch.where(
                self.episode_length_buf >= self.num_demo_frames - 1, self.num_demo_frames - 1, self.episode_length_buf + 1).to(self.device)
            self.state_diff[:] = self.reference_data.get_object_demo_states()[demo_goal_t, torch.arange(self.num_envs).to(self.device), :] - torch.cat(
                [self.root_pos, self.root_quat, self.dof_pos], dim=-1)
    
    def get_nan_envs(self):
        """ check if obj state values has nan """
        nan_envs = torch.isnan(self.root_pos).any(dim=-1)
        for values in [self.root_quat, self.root_ang_vel, self.root_lin_vel, self.dof_pos, self.dof_vel]:
            nan_envs |= torch.isnan(values).any(dim=-1)
        return nan_envs
        
    def get_observations(self):
        assert self.initialized, "Object not initialized" 
        obs_dict = { 
            "parts_pos": self.part_pos.flatten(start_dim=1),
            "parts_quat": self.part_quat.flatten(start_dim=1),
            "dof_pos": self.dof_pos, 
            "state_diff": self.state_diff,
            "root_ang_vel": self.root_ang_vel,
            "root_lin_vel": self.root_lin_vel, 
        }
        for k, scale in self.obs_scale.items():
            if k in obs_dict:
                obs_dict[k] *= scale 
        return obs_dict  

    def get_part_pose(self, part='top'):
        idx = self.link_names.index(part)
        pose = torch.cat([self.part_pos[:, idx], self.part_quat[:, idx]], dim=-1)
        return pose

    def compute_obs_dim(self):
        dims = dict( 
            parts_pose_dim=7*self.n_links,
            root_ang_vel_dim=3,
            root_lin_vel_dim=3,
            dof_pos_dim=self.num_joints, 
            state_diff_dim=8,
        )
        return sum(dims.values()), dims

    def transform_object_state(self, Tfinal, env_idxs=None):
        assert self.initialized, "Object not initialized"
        if env_idxs is None:
            env_idxs = np.arange(self.num_envs)
        n = len(env_idxs)
        Tfinal = Tfinal.unsqueeze(0)  # [n, 4, 4] -> [1, n, 4, 4]
        R = Tfinal[:, :, :3, :3]  # [1, n, 3, 3]
        t = Tfinal[:, :, :3, 3]   # [1, n, 3]
        base_pos = torch.tensor(self.base_pos, device=self.device).repeat(1, n, 1)  # [1, n, 3]
        base_quat = torch.tensor(self.base_quat, device=self.device).repeat(1, n, 1)  # [1, n, 4]
        obj_new = transform_poses_TN7(torch.cat([base_pos, base_quat], dim=-1), R, t)  # [1, n, 7]
        self.set_init_object_state(root_pos=obj_new[0, :, :3], root_quat=obj_new[0, :, 3:7], env_idxs=env_idxs)
            
    def reset_idx(self, env_idxs=None, episode_start=None, reset_gains=False):
        assert self.initialized, "Object not initialized"
        if env_idxs is None:
            env_idxs = np.arange(self.num_envs)
        if isinstance(env_idxs, int):
            env_idxs = [env_idxs]
        if episode_start is not None:
            assert episode_start.shape[0] == len(env_idxs), f"reset_episode_start.shape={episode_start.shape}"
        # try randomize the kp/kp
        if env_idxs is None:
            env_idxs = np.arange(self.num_envs)
        
        if not isinstance(env_idxs, torch.Tensor):
            env_idxs = torch.tensor(list(env_idxs), dtype=torch.int64, device=self.device)
        else:
            env_idxs = env_idxs.to(self.device)

        # Use custom init qpos if available, otherwise use reference data or default
        if hasattr(self, 'custom_init_qpos'):
            init_qpos = self.custom_init_qpos[env_idxs].clone().to(self.device)
        elif self.reference_data:
            init_qpos = self.reference_data.get_object_demo_states()[0, env_idxs, 7:8].clone().to(self.device)
            if episode_start is not None and torch.any(episode_start):
                init_qpos = self.reference_data.get_object_demo_states()[episode_start, env_idxs, 7: 8].clone().to(self.device)
        else:
            init_qpos = torch.tile(self.init_qpos[None].to(self.device), (len(env_idxs), 1))
        
        if self.actuated and reset_gains:
            dof_idxs = self.dof_idxs
            num_dofs = len(dof_idxs) 
            rand_scale = torch.rand((len(env_idxs), 1)) * 0.3 + 0.7 # range [0.5, 1.0]
            kp = torch.ones(len(env_idxs), num_dofs) * self.kp * rand_scale
            kp = kp.to(self.device)
            kv = torch.ones(len(env_idxs), num_dofs) * self.kv * rand_scale 
            kv = kv.to(self.device)
            self.backend.set_dofs_kp(self.entity, kp, dof_idxs, envs_idx=env_idxs)
            self.backend.set_dofs_kv(self.entity, kv, dof_idxs, envs_idx=env_idxs)

        self.dof_pos[env_idxs, :] = init_qpos
        self.dof_vel[env_idxs, :] = 0.0
        self.backend.set_dofs_position(
            self.entity,
            position=self.dof_pos[env_idxs],
            dofs_idx_local=self.dof_idxs,
            zero_velocity=True,
            envs_idx=env_idxs,
        )
        # Use custom init pos if available, otherwise use reference data or default
        if hasattr(self, 'custom_init_pos'):
            init_pos = self.custom_init_pos[env_idxs].clone().to(self.device)
        elif self.reference_data:
            init_pos = self.reference_data.get_object_demo_states()[0, env_idxs, :3].clone().to(self.device)
            if episode_start is not None and torch.any(episode_start):
                init_pos = self.reference_data.get_object_demo_states()[episode_start, env_idxs, :3].clone().to(self.device)
        else:
            init_pos = torch.tile(torch.tensor(self.base_pos, device=self.device)[None], (len(env_idxs), 1))
        
        self.root_pos[env_idxs, :] = init_pos + self.offset_pos.to(self.device)
        self.backend.set_pos(self.entity, pos=self.root_pos[env_idxs], envs_idx=env_idxs)
        
        # Use custom init quat if available, otherwise use reference data or default
        if hasattr(self, 'custom_init_quat'):
            init_quat = self.custom_init_quat[env_idxs].clone().to(self.device)
        elif self.reference_data:
            init_quat = self.reference_data.get_object_demo_states()[0, env_idxs, 3:7].clone().to(self.device)
            if episode_start is not None and torch.any(episode_start):
                init_quat = self.reference_data.get_object_demo_states()[episode_start, env_idxs, 3:7].clone().to(self.device)
        else:
            init_quat = torch.tile(torch.tensor(self.base_quat, device=self.device)[None], (len(env_idxs), 1))
        
        self.root_quat[env_idxs, :] = init_quat
        self.backend.set_quat(self.entity, quat=self.root_quat[env_idxs], envs_idx=env_idxs)

        self.root_ang_vel[env_idxs, :] = 0.0
        self.root_lin_vel[env_idxs, :] = 0.0
        self.backend.zero_all_dofs_velocity(self.entity, envs_idx=env_idxs)

        self.part_pos[env_idxs, :, :] = 0.0
        self.part_quat[env_idxs, :, :] = 0.0

        self.contact_force[env_idxs, :] = 0.0
        self.episode_length_buf[env_idxs] = 0
        if episode_start is not None:
            self.episode_length_buf[env_idxs] = episode_start
        self.state_diff[env_idxs, :] = 0.0

    def reset(self):
        self.reset_idx()
    
    def set_init_object_state(self, root_pos, root_quat, joint_qpos=None, env_idxs=None):
        """Set initial object state that persists through resets.
        
        This updates the base_pos, base_quat, and init_qpos that are used during reset_idx.
        Useful for evaluation where you want specific initial conditions.
        
        Args:
            root_pos: Initial position(s), shape (3,) or (num_envs, 3)
            root_quat: Initial quaternion(s), shape (4,) or (num_envs, 4)
            joint_qpos: Initial joint position(s), shape (1,) or (num_envs, 1), optional
            env_idxs: Environment indices to update, if None updates all
        """
        if env_idxs is None:
            env_idxs = np.arange(self.num_envs)
        elif isinstance(env_idxs, int):
            env_idxs = [env_idxs]
        
        # Update base position and quaternion for specified environments
        if root_pos.ndim == 1:
            root_pos = root_pos[None]
        if root_quat.ndim == 1:
            root_quat = root_quat[None]
        if joint_qpos.ndim == 1:
            joint_qpos = joint_qpos[None]
        
        if not hasattr(self, 'custom_init_pos'):
            if self.base_pos.ndim == 2 and self.base_pos.shape[0] == self.num_envs:
                self.custom_init_pos = self.base_pos.clone()
            elif self.base_pos.ndim == 1:
                self.custom_init_pos = torch.tile(torch.tensor(self.base_pos, device=self.device)[None], (self.num_envs, 1))
        if not hasattr(self, 'custom_init_quat'):
            if self.base_quat.ndim == 2 and self.base_quat.shape[0] == self.num_envs:
                self.custom_init_quat = self.base_quat.clone()
            elif self.base_quat.ndim == 1:
                self.custom_init_quat = torch.tile(torch.tensor(self.base_quat, device=self.device)[None], (self.num_envs, 1))
        if not hasattr(self, 'custom_init_qpos'):
            if self.init_qpos.ndim == 2 and self.init_qpos.shape[0] == self.num_envs:
                self.custom_init_qpos = self.init_qpos.clone()
            elif self.init_qpos.ndim == 1:
                self.custom_init_qpos = torch.tile(torch.tensor(self.init_qpos, device=self.device)[None], (self.num_envs, 1))

        self.custom_init_pos[env_idxs] = torch.tensor(root_pos, device=self.device, dtype=torch.float32)
        self.custom_init_quat[env_idxs] = torch.tensor(root_quat, device=self.device, dtype=torch.float32)
        self.custom_init_qpos[env_idxs] = torch.tensor(joint_qpos, device=self.device, dtype=torch.float32)

    def set_object_state(self, root_pos, root_quat, joint_qpos, env_idxs=None):
        assert self.initialized, "Object not initialized"
        if root_pos.shape == (3,):
            root_pos = root_pos[None]
        self.backend.set_pos(self.entity, pos=root_pos, envs_idx=env_idxs)

        if root_quat.shape == (4,):
            root_quat = root_quat[None]
        self.backend.set_quat(self.entity, quat=root_quat, envs_idx=env_idxs)

        if len(joint_qpos.shape) == 1:
            joint_qpos = joint_qpos[None]
        assert joint_qpos.shape[-1] == self.num_joints, f"joint_qpos.shape={joint_qpos.shape}"
        self.backend.set_dofs_position(
            self.entity,
            position=joint_qpos,
            dofs_idx_local=self.dof_idxs,
            zero_velocity=True,
            envs_idx=env_idxs,
        ) 
        self.backend.zero_all_dofs_velocity(self.entity, envs_idx=env_idxs)
        self.update_value_buffers()  
    
    def step(self, env_idxs=None):
        assert self.initialized, "Object not initialized" 
        assert self.post_built, "Must call post_scene_build_setup before stepping"
        if self.actuated: 
            demo_goal_t = torch.where(
                self.episode_length_buf >= self.num_demo_frames - 1, self.num_demo_frames - 1, self.episode_length_buf + 1) 
            targets = self.demo_dofs[demo_goal_t]
            if env_idxs is None:
                env_idxs = np.arange(self.num_envs)
            
            demo_states = self.reference_data.get_object_demo_states()
            env_t = demo_goal_t[env_idxs]
            target_positions = demo_states[env_t, env_idxs, -1]
            self.entity.control_dofs_position(
                position=target_positions, 
                dofs_idx_local=self.dof_idxs, 
                envs_idx=env_idxs
            )
        if len(self.texture_meshes) > 0:
            for part, mesh in self.texture_meshes.items():
                pose = self.get_part_pose(part)
                mesh.set_pos(pose[:, :3])
                mesh.set_quat(pose[:, 3:7])
        if len(self.link_frames) > 0:
            # visualize the root frame on axis meshes:
             for part in ["top"]:
            # for part in ["top", "bottom"]:
                for axis in ["x", "y", "z"]:
                    mesh = self.link_frames[f"{part}_{axis}"]
                    pose = self.get_part_pose(part)
                    mesh.set_pos(pose[:, :3])
                    mesh.set_quat(pose[:, 3:7]) 

        self.episode_length_buf += 1
        return 
     
    def flush_episode_data(self):
        if len(self.episode_data) == 0:
            return dict()
        _data = dict()
        for k in ['obj_pos', 'obj_quat', 'obj_arti']:
            # _data[k] = np.stack(self.episode_data[k], axis=0)
            _data[k] = torch.stack(self.episode_data[k], dim=0)
        self.episode_data = defaultdict(list)
        return _data

    def collect_data_step(self):
        if self.collect_data: # first env only
            self.update_value_buffers() 
            self.episode_data["obj_pos"].append(self.root_pos[0])
            self.episode_data["obj_quat"].append(self.root_quat[0])
            self.episode_data["obj_arti"].append(self.dof_pos[0])
    
    def transform_part_vertices(self, mesh_verts, part="top"):
        """ 
        mesh_verts: (1, num_verts, 3)
        transform the mesh vertices to the current object pose 
        """
        pose = self.get_part_pose(part)
        quat = pose[:, 3:7]
        matrices = matrix_from_quat(quat)
        offsets = pose[:, :3].unsqueeze(1)
        transformed = torch.einsum("nij,nkj->nki", matrices, mesh_verts) + offsets
        return transformed
    
    def get_part_vertices(self, part="top", num_verts=300): 
        mesh_verts = self.sample_mesh_vertices(num_verts, part)[None].to(self.device)
        transformed = self.transform_part_vertices(mesh_verts, part)    
        return transformed
    
    def get_object_vertices(self, num_verts=300):
        """ return:
        - current object's transformed vertices: (num_envs, num_verts * 2_parts, 3) 
        - part ids: (num_envs, num_verts * 2_parts)
        """
        top_verts = self.get_part_vertices("top", num_verts)
        bottom_verts = self.get_part_vertices("bottom", num_verts) 
        verts = torch.cat([top_verts, bottom_verts], dim=1)
        ids = torch.cat([torch.zeros(num_verts), torch.ones(num_verts)]).long()
        return verts, ids
