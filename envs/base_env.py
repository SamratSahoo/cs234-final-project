import os  
import torch
import numpy as np
from envs.robot import BaseRobot, EXCLUDE_LINK_NAME_SUBSTRINGS
from envs.object import ArticulatedObject
from envs.rewards import RewardModule
from envs.reference_data import ReferenceData
from envs.utils.math_utils import matrix_from_quat
from envs.contacts import get_filtered_contacts
from envs.randomizations import RandomizationModule
from envs.curriculum.spatial_augment_curriculum import SpatialAugmentCurriculum
from envs.constants import EnvConstants
from simulator.genesis import GenesisInterface
from typing import Dict
import gc
import random
import math

def get_env_cfg(
    dt=1/60, 
    use_visualizer=False, 
    show_viewer=False, 
    show_fps=False, 
    zero_gravity=False, 
):  
    scene_kwargs = dict(
        dt=dt, 
        zero_gravity=zero_gravity, 
        use_visualizer=use_visualizer,
        show_viewer=show_viewer, 
        show_fps=show_fps,
        batch_dofs_info=False, 
        # NOTE: this will be slower but allows different gains per env,turn this on for actuated object
        n_rendered_envs=None,
        raytrace=False,
        visualize_contact=False,
        enable_joint_limit=True, # enable joint limits for robots
        )
    camera_kwargs = dict(
        front=dict(
            res=(160, 160),
            pos=( 0, -1.6,  2.2),
            lookat=(0.0, -0.1, 1.2),
            fov=30,
        ),
        back=dict(
            res=(160, 160),
            pos=(0.4, 1.5, 1.8),
            lookat=(0.0, -0.15, 1.0),
            fov=25,
        ),
    )
    env_cfg = {
        "num_envs": 1, 
        "episode_length": 10,
        "action_clip": 1.0,
        "action_scale": 1.0,
        "obs_clip": 5.0,
        "scene_kwargs": scene_kwargs,   
        "dt": dt,
        "early_reset_threshold": 0.0,
        "early_reset_interval": 5,
        "early_reset_aux_thres": dict(),
        "record_video": False,
        "render_segmentation": False,
        "texture_cardbox": False,
        "max_video_frames": 0,
        "observe_tip_dist": False,
        "observe_contact_force": False,
        "use_contact_reward": False,
        'use_rl_games': True,
        "is_eval": False, 
        "rand_init_ratio": 0.0, # randomize initial states  
        "env_spacing": EnvConstants.ENV_SPACING,
        "n_envs_per_row": None, # this will default to grid layout 
        "chunk_ep_length": -1,#chunk the episode length
        "plane_urdf_path": 'urdf/plane/plane.urdf',
        'camera_kwargs': camera_kwargs,
        'render_camera': 'front',  
    } 
    return env_cfg 

class BaseEnv:
    """
    Support multiple different embodiments, and either bimanual or single hand
    """
    def __init__(
        self, 
        env_cfg,
        robot_cfgs, # dict of robots 
        object_cfgs, # dict of objects
        reward_cfg, 
        demo_data=[],
        retarget_data=[], # dict of joint_pos after retargeting
        rand_cfg=dict(),
        curriculum_cfg=dict(), 
        device=torch.device('cuda'),
        visualize_contact=False, 
        contact_marker_cfgs=dict(),
        group_collisions=False,
        render_figure=False,
        hide_cardbox=False, 
        postpone_build=False,
        collision_cfg=None,
        obj_scale=None,
    ):
        self.env_cfg = env_cfg
        self.seed = env_cfg.get('seed', 42)
        self.env_frequency = env_cfg.get('env_frequency', 60) 
        self.control_frequency = env_cfg.get('control_frequency', 15)
        self.reward_cfg = reward_cfg
        self.demo_data = demo_data
        self.curr_cfg = curriculum_cfg
        self.rand_cfg = rand_cfg
        self.group_collisions = group_collisions
        self.visualize_contact = visualize_contact
        self.hide_cardbox = hide_cardbox
        self.contact_marker_cfgs = contact_marker_cfgs
        self.num_envs = env_cfg['num_envs']
        self.max_video_frames = env_cfg['max_video_frames']
        self.record_video = env_cfg['record_video']
        self.render_depth = env_cfg.get('render_depth', False)
        self.render_segmentation = env_cfg.get('render_segmentation', False)
        self.show_reference_keypoints = env_cfg.get('show_reference_keypoints', False)
        self.frequency_ratio = self.env_frequency // self.control_frequency
        self.max_episode_length = int(int(env_cfg['episode_length']) * self.frequency_ratio)
        self.max_control_episode_length = env_cfg['episode_length']
        self.chunk_ep_length = env_cfg['chunk_ep_length']
        if self.chunk_ep_length > 0:
            print("Chunking episode length to ", self.chunk_ep_length)
            self.max_episode_length = self.chunk_ep_length

        self.is_eval = env_cfg.get('is_eval', False) # if eval, have the option of skipping some env idxs for vis

        self.clip_actions = env_cfg['action_clip']
        # Arm/finger split clip: from curriculum (arm = curriculum or constant max, finger = constant)
        self.action_residual_finger_clip_constant = float(curriculum_cfg.get('action_residual_finger_clip_constant', 0.0)) if curriculum_cfg else 0.0
        self.action_residual_clip_arm_max = float(curriculum_cfg.get('action_residual_clip_arm_max', 0.0)) if curriculum_cfg else 0.0

        self.action_scale = env_cfg['action_scale']
        self.clip_observations = env_cfg['obs_clip']
        self.dt = env_cfg['dt'] 
        self.early_reset_threshold = torch.full((self.num_envs,), env_cfg.get('early_reset_threshold', 0.0), dtype=torch.float32, device=device)
        self.early_reset_interval = int(env_cfg['early_reset_interval']) 
        self.early_reset_aux_thres = env_cfg.get('early_reset_aux_thres', dict())
        # if true, return obs dict insteaf of obs
        self.use_rl_games = env_cfg['use_rl_games']
        self.use_ert = True
        self.start_step = env_cfg.get('start', None)
        self.end_step = env_cfg.get('end', None)
        clip_length = None
        if self.end_step is not None and self.start_step is not None:
            clip_length = self.end_step - self.start_step
        # if self.num_envs > 3 and self.record_video:
            # print("Warning: setting render env to 1 when there's more than 3 envs")
            # env_cfg['scene_kwargs']['n_rendered_envs'] = 1
        self.max_video_frames = int(self.max_episode_length * 2)
        self.obj_scale = obj_scale if obj_scale is not None else 1

        # Initialize Backend
        self.device = device 
        if env_cfg['backend'] == 'genesis':
            self.backend = GenesisInterface(seed=self.seed)

        self.noise_min = env_cfg.get('noise_min', 0)
        self.noise_max = env_cfg.get('noise_max', 0)
        self.scene_cfg = None # Not storing raw genesis objects here, relying on backend
        # cache rendered envs count for ref kpt overlay
        self.n_rendered_envs = env_cfg['scene_kwargs'].get('n_rendered_envs', None)

        # Legacy group_collisions support (for backward compatibility)
        if self.group_collisions:
            print('Setting the SAME collision grouping to both hands')
            self.env_cfg['scene_kwargs']['enable_self_collision'] = True
            self.env_cfg['scene_kwargs']['self_collision_group_filter'] = True
            collision_groups = robot_cfgs['left'].get('collision_groups', dict())
            self.env_cfg['scene_kwargs']['link_group_mapping'] = collision_groups
        
        # Collision configuration using contype/conaffinity
        self.collision_cfg = collision_cfg
        if render_figure:
            print("Disabling gravity for figure rendering")
            self.env_cfg['scene_kwargs']['zero_gravity'] = True
            
        self.compute_rewards = env_cfg.get('compute_rewards', True)
        # Build shared reference data and pass everywhere
        # Support both single dict (legacy) and list of dicts (multi-reference) formats
        if demo_data is not None or retarget_data is not None:
            # Single reference data (legacy format)
            self.reference_data = ReferenceData(
                demo_data=demo_data, 
                retarget_data=retarget_data, 
                device=device, 
                num_envs=self.num_envs,
                env_frequency=self.env_frequency,
                control_frequency=self.control_frequency,
                clip_length=clip_length
            )
        else:
            self.reference_data = None
            
        if self.reference_data is not None:
            self.reward_module = RewardModule(reward_cfg, self.reference_data, device, self.num_envs)
            self.reward_keys = self.reward_module.get_reward_keys()
            self.demo_length = self.reference_data.get_demo_length()

        self.delta_z = -(EnvConstants.TABLE_POS[2] - self.env_cfg.get('cardboard_pos', EnvConstants.TABLE_POS)[2])
        self.is_finite_horizon = True # need this for rlgames
        self.table_height = EnvConstants.TABLE_HEIGHT + self.delta_z
        
        self.scene = self.backend.init_scene(self.env_cfg['scene_kwargs'])
        
        # Count of early resets triggered by thresholds
        self.early_reset_count = 0
        
        self.rigid_solver = self.backend.solver
        
        self.observe_contact_pos = env_cfg.get('observe_contact_pos', False)
        self.robot_cfgs = robot_cfgs
        self.robots = dict()
        self.retarget_data = retarget_data
        for k, cfg in robot_cfgs.items():
            self.robots[k] = BaseRobot(
                robot_cfg=cfg, 
                backend=self.backend,
                num_envs=self.num_envs,
                env_frequency=self.env_frequency,
                control_frequency=self.control_frequency,
                device=device,
                reference_data=self.reference_data,
                visualize_contact=visualize_contact,
                is_eval=env_cfg['is_eval'], 
                disable_collision=cfg.get('disable_collision', False),
                with_arm=cfg.get('with_arm', False),
                ) 
        self.robot_names = list(self.robots.keys())
        
        self.object_cfgs = object_cfgs
        # use retarget data to set base_init_pos, base_init_quat in obj_cfg
        self.objects = dict()
        if self.curr_cfg is None or self.curr_cfg.get('type', None) is None:
            for cfg in object_cfgs.values():
                cfg['actuated'] = False
        
        for k, cfg in object_cfgs.items():
            # Use offset_pos from cfg if provided (for shifted trajectories), otherwise use default delta_z
            if 'offset_pos' in cfg and cfg['offset_pos'] is not None:
                # If it's already a tensor, use it directly; otherwise convert
                if isinstance(cfg['offset_pos'], torch.Tensor):
                    obj_offset_pos = cfg['offset_pos'].to(device)
                else:
                    obj_offset_pos = torch.tensor(cfg['offset_pos'], dtype=torch.float32, device=device)
                # Add delta_z to the Z component
                obj_offset_pos = obj_offset_pos.clone()
                obj_offset_pos[2] += self.delta_z
            else:
                obj_offset_pos = torch.tensor([0, 0, self.delta_z], dtype=torch.float32, device=device)
            
            self.objects[k] = ArticulatedObject(
                cfg, 
                device=device,
                backend=self.backend,
                num_envs=self.num_envs,
                reference_data=self.reference_data,
                visualize_contact=visualize_contact, 
                offset_pos=obj_offset_pos,
                disable_collision=cfg.get('disable_collision', False), # or render_figure,
                scale=self.obj_scale
                ) 
        self.object_names = list(self.objects.keys())
        self.object = None 
        if len(self.object_names) > 0: 
            self.object = self.objects[self.object_names[0]] # only support one object for now
        self.n_objects = len(self.object_names) # might be 0!!

        # Initialize reference keypoint markers (must be created before scene.build())
        if self.show_reference_keypoints:
            self._init_ref_kpt_markers()
       
        self.use_curriculum = False 
        self.curriculum = None
        self.use_action_residual_curriculum = False
        self.use_action_scale_curriculum = False
        if self.curr_cfg is not None and self.curr_cfg.get('type', None) == 'spatial_augment':
            print("Using SpatialAugment curriculum")
            self.use_curriculum = True
            # Pass live rand_cfg so curriculum can mutate ranges
            self.curriculum = SpatialAugmentCurriculum(
                self.curr_cfg,
                rand_cfg=self.rand_cfg,
                reward_cfg=self.reward_cfg,
                reward_keys=self.reward_keys,
                num_envs=self.num_envs,
                achieved_length=0,
                max_episode_length=self.max_episode_length,
                device=device,
            )
            self.use_action_residual_curriculum = self.curriculum.use_action_residual_curriculum
            self.use_action_scale_curriculum = self.curriculum.use_action_scale_curriculum
                

        #############################Create basic cardboard box#############################
        cardboard_box_kwargs = {
            'pos': EnvConstants.TABLE_POS,
            'quat': EnvConstants.TABLE_QUAT,
            'size': EnvConstants.TABLE_SIZE,
            'fixed': True,
            'visualization': (not self.hide_cardbox),
        }
        self.cardboard_box = self.backend.add_entity(
            morph_type='box',
            morph_kwargs=cardboard_box_kwargs,
            surface_type='rough',
            surface_kwargs=dict(roughness=0.1, color=(167/255, 134/255, 103/255, 1.0)),
        )

        black_box_kwargs = {
            'pos': EnvConstants.BLACK_BOX_POS,
            'quat': EnvConstants.BLACK_BOX_QUAT,
            'size': EnvConstants.BLACK_BOX_SIZE,
            'fixed': True,
            'visualization': (not self.hide_cardbox),
        }
        self.black_box = self.backend.add_entity(
            morph_type='box',
            morph_kwargs=black_box_kwargs,
            surface_type='rough',
            surface_kwargs=dict(roughness=0.1, color=(0.0, 0.0, 0.0, 1.0)),
        )

        self.contact_markers = dict()
        for name, marker_cfg in contact_marker_cfgs.items():
            num_vis_contacts = marker_cfg.get('num_vis_contacts', 0)
            color = marker_cfg.get('color', (1.0, 0.0, 0.0, 0.8))
            radius = marker_cfg.get('radius', 0.007)
            markers = [] 
            for _ in range(num_vis_contacts):
                marker = self.backend.add_entity(
                    morph_type='sphere',
                    morph_kwargs=dict(radius=radius, fixed=False, collision=False),
                    surface_type='smooth',
                    surface_kwargs=dict(color=color)
                )
                markers.append(marker)
            self.contact_markers[name] = markers
        
        plane_urdf_path = env_cfg.get('plane_urdf_path', 'urdf/plane/plane.urdf')
        self.ground = self.backend.add_entity(
            morph_type='urdf',
            morph_kwargs=dict(file=plane_urdf_path, fixed=True)
        )

        self._recording = False
        self._recorded_frames = []
        self.camera_frames = {}
        self.mount_cameras = []
        self._floating_camera = None
        self.cam_cfg = env_cfg['camera_kwargs']
        if self.record_video:
            # assert gs.platform != 'macos', "Cannot render on macos"
            # Assuming backend handles platform check or we ignore it for now
            self.render_camera = env_cfg.get('render_camera', 'front')
            self._add_camera(camera_kwargs=env_cfg['camera_kwargs'])                

        self.k = int(max(self.env_frequency // self.control_frequency, 1))
        self.postpone_build = postpone_build
        if not postpone_build:
            self.build_scene()
            self.post_scene_build_setup()
        else:
            print("Scene created but not built yet") 

    def build_scene(self):
        env_cfg = self.env_cfg
        
        # Apply collision configuration BEFORE scene.build()
        # This ensures contype/conaffinity are set before collision pair validity matrix is computed
        if self.collision_cfg is not None:
            self._apply_collision_cfg_contype(self.collision_cfg)
        
        self.backend.build_scene(dict(
            n_envs=self.num_envs, 
            env_spacing=env_cfg.get('env_spacing', EnvConstants.ENV_SPACING),
            n_envs_per_row=env_cfg.get('n_envs_per_row', None),
        ))

    def post_scene_build_setup(self):
        """ call this separately to customize the scene after env.init()"""
        env_cfg = self.env_cfg  
        rand_cfg = self.rand_cfg
        self.setup_actions(self.robots) 
        self.observe_tip_dist = env_cfg['observe_tip_dist']
        if self.observe_tip_dist:
            # load vertices
            obj = self.objects[self.object_names[0]]
            self.obj_verts = {part: obj.sample_mesh_vertices(300, part) for part in ['top', 'bottom']}
        
        self.observe_contact_force = env_cfg.get('observe_contact_force', False)

        if self.n_objects == 0:
            self.observe_contact_force = False
            print("Disabling contact force observation because no object")
        self.use_contact_reward = env_cfg.get('use_contact_reward', False) 
        
        if self.observe_contact_force or self.use_contact_reward:
            self.num_obj_links = len(self.object.coll_idxs_global)

            # Build filtered robot link indices (exclude Panda arm links) for contact computations
            def _filter_robot_links(side: str):
                robot = self.robots[side]
                substrings = EXCLUDE_LINK_NAME_SUBSTRINGS.get(side, [])
                kept = []
                for local_idx, name in zip(robot.coll_idxs_global, robot.coll_link_names):
                    if any(sub in name for sub in substrings):
                        continue
                    kept.append(local_idx)
                # Fallback to all links if filtering removed everything
                return kept if len(kept) > 0 else robot.coll_idxs_global

            left_keep = _filter_robot_links('left')
            right_keep = _filter_robot_links('right')
            self.num_left_contact_links = len(left_keep)
            # Some utility/eval envs don't construct rewards (no reference_data),
            # so guard reward initialization.
            if hasattr(self, "reward_module") and self.reward_module is not None:
                self.reward_module.post_init(
                    n_contact_links=self.num_left_contact_links, 
                    max_control_episode_length=self.max_control_episode_length
                )
            self.num_robot_links = self.num_left_contact_links + len(right_keep)
            
            self.filter_links_a = torch.tensor(self.object.coll_idxs_global, device=self.device)
            
            self.filter_links_b = torch.tensor(left_keep + right_keep, device=self.device)

            print("num_obj_links", self.num_obj_links) 
        

        self.obs_dim, self.obs_idxs = self.compute_obs_dim() 
        self.num_obs = self.obs_dim
        self.num_privileged_obs = None
        self.num_actions = self.action_dim # need for rsl
        self.rand_init_ratio = env_cfg.get('rand_init_ratio', 0.0) 
        self.initialize_value_buffers()
        
        # # NOTE! seems like scene must be built first
        for name, robot in self.robots.items():
            robot.post_scene_build_setup()
        for name, obj in self.objects.items():
            obj.post_scene_build_setup()
        
        if self.use_curriculum:
            self.curriculum.post_scene_build_setup(self)

        #############################Set actual cardboard box#############################
        if self.env_cfg.get('cardboard_pos', None) is not None or self.env_cfg.get('cardboard_quat', None) is not None:
            assert self.env_cfg.get('cardboard_pos', None) is not None and self.env_cfg.get('cardboard_quat', None) is not None, \
                "Need both cardboard_pos and cardboard_quat"
            cardboard_pos, cardboard_quat = np.array(self.env_cfg.get('cardboard_pos')), np.array(self.env_cfg.get('cardboard_quat'))
            cardboard_pos = np.repeat(cardboard_pos[None], self.num_envs, axis=0) if cardboard_pos.ndim == 1 else cardboard_pos
            cardboard_quat = np.repeat(cardboard_quat[None], self.num_envs, axis=0) if cardboard_quat.ndim == 1 else cardboard_quat
            assert (cardboard_pos.shape[0] == 1 and cardboard_quat.shape[0] == 1) or (cardboard_pos.shape[0] == self.num_envs and cardboard_quat.shape[0] == self.num_envs), \
                "cardboard_pos.shape={cardboard_pos.shape}, cardboard_quat.shape={cardboard_quat.shape}, need to be shape (1, 3) or ({self.num_envs}, 3) and (1, 4) or ({self.num_envs}, 4)"
            self.set_cardboard_state(root_pos=cardboard_pos, root_quat=cardboard_quat)

            # compute the delta_z to move the object position
            obj = self.objects[self.object_names[0]]
            base_pos = obj.base_pos.cpu().numpy()
            new_obj_pos = [base_pos[0], base_pos[1], base_pos[2] + self.delta_z]
            new_obj_pos = np.array(new_obj_pos)
            new_obj_pos = np.repeat(new_obj_pos[None], self.num_envs, axis=0)
            obj.entity.set_pos(
                pos=new_obj_pos,
                envs_idx=torch.arange(self.num_envs),
            )
        self.backend.step()
        self.extras = dict(log=dict())
        self.rew_dict = dict()
        self.obs_dict = dict()
        self._step_env_idxs = list(range(self.num_envs))
        # if self.is_eval and self.num_envs > 1:
        #     self._step_env_idxs = self._step_env_idxs[:-1] # skip the LAST env for eval
        
        self.randomization = RandomizationModule(
            rand_cfg=rand_cfg, 
            solver=self.rigid_solver, 
            task_objects=self.object,
            num_envs=self.num_envs, 
            reference_data=self.reference_data, 
            device=self.device,
            seed=self.seed,
            black_box=self.black_box,
            table=self.cardboard_box,
            robots=self.robots,
            backend=self.backend
        )
        # self.randomization = RandomizationModule(rand_cfg, self.rigid_solver, self.object, self.num_envs, self.reference_data, device=self.device, seed=self.seed)
        if self.record_video:
            for cam_name in self._floating_cameras:
                if cam_name in self.cameras:
                    camera = self.cameras[cam_name]
                    cam_type = cam_name.split('_')[0]
                    if self.is_eval:
                        lookat_pos = np.array(self.cam_cfg[cam_type].get('lookat', [0.0,-0.1, 1.2]))
                        cam_pos = np.array(self.cam_cfg[cam_type].get('pos', [0.0, 0.4, 0.945]))
                        # Apply noise to floating camera if specified
                        noise_mean = self.cam_cfg[cam_type].get('noise_mean', None)
                        noise_std = self.cam_cfg[cam_type].get('noise_std', None)
                        if noise_mean is not None and noise_std is not None:
                            noise = np.random.normal(noise_mean, noise_std, size=(3,))
                            cam_pos = cam_pos + noise
                            lookat_pos = lookat_pos + noise
                        self.backend.set_camera_pose(camera, cam_pos, lookat_pos, (0.0, 1.0, 0.0))
                    else:
                        lookat_pos = np.array(self.cam_cfg[cam_type].get('lookat', [0.0,-0.1, 1.2]))
                        cam_pos = np.array(self.cam_cfg[cam_type].get('pos', [0, -1.6,  2.2]))
                        self.backend.set_camera_pose(camera, cam_pos, lookat_pos, (0.0, 0.0, 1.0))
        
        if self.reference_data:
            self.reference_data.set_robots(self.robots)

        # Collision config is applied in post_scene_build_setup()
    
    def set_ert(self, use_ert):
        self.use_ert = use_ert

    def set_cardboard_state(self, root_pos, root_quat, env_idxs=None):
        self.cardboard_box.set_pos(
            pos=root_pos,
            envs_idx=env_idxs,
        )
        self.cardboard_box.set_quat(
            quat=root_quat, 
            envs_idx=env_idxs,
        )

    def setup_actions(self, robots: Dict[str, BaseRobot]):
        action_dim = 0 
        idxs_to_robot = dict()
        for k, robot in robots.items():
            dim = robot.get_action_dim()
            idxs_to_robot[k] = [i for i in range(action_dim, action_dim+dim)]
            action_dim += dim
        self.action_dim = action_dim
        self.action_idxs_to_robot = idxs_to_robot
        # TODO: sim action latency as in Go2?
        # self.action_latency = 0 
    
    def update_contact_markers(self, contact_dict: Dict[str, torch.Tensor]):
        if len(self.contact_markers) == 0:
            return
        for name, contacts in contact_dict.items():
            if name not in self.contact_markers:
                continue
            markers = self.contact_markers[name]
            contacts = contacts.reshape((contacts.shape[0], -1, 3)) # squeeze middle dims
            # contacts shaped (num_envs, num_contacts, 6)
            num_vis = min(len(markers), contacts.shape[1])
            for i in range(num_vis):
                markers[i].set_pos(contacts[:, i, :3])

    def _init_ref_kpt_markers(self):
        if hasattr(self, 'ref_kpt_markers'):
            return
        self.ref_kpt_markers = dict(left=[], right=[])
        for side, color in [('left', (0.2, 0.8, 0.2, 1.0)), ('right', (0.2, 0.2, 0.9, 1.0))]:
            if side not in self.robots:
                continue
            K = getattr(self.robots[side], 'n_kpts', 0)
            if K <= 0:
                continue
            for _ in range(K):
                marker = self.backend.add_entity(
                    morph_type='sphere',
                    morph_kwargs=dict(radius=0.007, fixed=False, collision=False),
                    surface_type='smooth',
                    surface_kwargs=dict(color=color)
                )
                self.ref_kpt_markers[side].append(marker)

    def show_ref_kpts(self, timestep: int | None = None):
        """Render demo keypoints as spheres at desired positions per demo timestep."""
        if not hasattr(self, 'ref_kpt_markers'):
            return

        # Determine which envs to update (only rendered envs if specified)
        if isinstance(self.n_rendered_envs, int) and self.n_rendered_envs > 0:
            env_idxs = torch.arange(min(self.num_envs, self.n_rendered_envs), device=self.device, dtype=torch.int64)
        else:
            env_idxs = torch.arange(self.num_envs, device=self.device, dtype=torch.int64)

        # Build per-env timestep buffer for those envs
        if timestep is None:
            tbuf = self.episode_length_buf
        else:
            tbuf = torch.full((self.num_envs,), int(timestep), dtype=torch.int32, device=self.device)

        # Fetch demo keypoints and place markers
        if len(self.ref_kpt_markers.get('left', [])) > 0:
            demo_left = self.reference_data.match_demo_state('kpts_left', tbuf)[env_idxs, :, :]  # (Nr, K, 3)
            K = min(demo_left.shape[1], len(self.ref_kpt_markers['left']))
            for i in range(K):
                self.ref_kpt_markers['left'][i].set_pos(demo_left[:, i, :], envs_idx=env_idxs)
        if len(self.ref_kpt_markers.get('right', [])) > 0:
            demo_right = self.reference_data.match_demo_state('kpts_right', tbuf)[env_idxs, :, :]  # (Nr, K, 3)
            K = min(demo_right.shape[1], len(self.ref_kpt_markers['right']))
            for i in range(K):
                self.ref_kpt_markers['right'][i].set_pos(demo_right[:, i, :], envs_idx=env_idxs)
                
    def compute_obs_dim(self):
        obs_dim = 0
        obs_dim_info = dict()
        obs_idxs = dict()
        for k, robot in self.robots.items():
            dim, dim_info = robot.compute_obs_dim()
            obs_dim_info[k] = dim_info
            obs_idxs[k] = (obs_dim, obs_dim + dim)
            obs_dim += dim
        
        for k, obj in self.objects.items():
            dim, dim_info = obj.compute_obs_dim()
            obs_dim_info[k] = dim_info
            obs_idxs[k] = (obs_dim, obs_dim + dim)
            obs_dim += dim
        if self.observe_tip_dist:
            n_kpts = self.robots['left'].n_kpts + self.robots['right'].n_kpts
            obs_dim += n_kpts * 2 # because two obj parts!
        
        if self.observe_contact_force:
            obs_dim += self.num_obj_links * self.num_robot_links * 1 # 3 for force vec
        obs_idxs['episode_length'] = (obs_dim, obs_dim + 1) 
        ep_len_dim = 1 #* 10
        obs_dim += ep_len_dim

        # Action residual curriculum: embed the per-env effective clip value once per joint
        # so the policy can condition on how much action range it has this episode.
        # n_action_residual_obs = action_dim // 2 = number of actuated joints (e.g. 54)
        if self.use_action_residual_curriculum:
            self.n_action_residual_obs = self.action_dim // 2
            obs_idxs['action_residual_clip'] = (obs_dim, obs_dim + self.n_action_residual_obs)
            obs_dim += self.n_action_residual_obs

        if self.use_action_scale_curriculum:
            self.n_action_scale_obs = self.action_dim // 2
            obs_idxs['action_scale'] = (obs_dim, obs_dim + self.n_action_scale_obs)
            obs_dim += self.n_action_scale_obs

        # return 20, obs_idxs
        return obs_dim, obs_idxs
    
    def initialize_value_buffers(self):
        # assume robots and objects have been initialized with buffers
        self.obs_buf = torch.zeros((self.num_envs, self.obs_dim), device=self.device)
        self.rew_buf = torch.zeros(self.num_envs, device=self.device)

        # Per-environment action clip: either (num_envs, 1) or (num_envs, action_dim) when arm/finger split
        # Arm = first 7 + same for second arm (dims 27-33); finger = dims 7-26 and 34-53 (27 dim/arm: 7 arm, 20 finger)
        PER_ARM, ARM_PER_ARM = 27, 7
        use_arm_finger_split = (
            self.use_action_residual_curriculum
            or (
                self.is_eval
                and self.curr_cfg is not None
                and self.curr_cfg.get('type') == 'spatial_augment'
                and (self.action_residual_finger_clip_constant != 0 or self.action_residual_clip_arm_max != 0)
            )
        )
        if use_arm_finger_split and self.action_dim >= PER_ARM:
            self._use_arm_finger_clip_split = True
            arm_idxs = list(range(ARM_PER_ARM)) + (
                list(range(PER_ARM, PER_ARM + ARM_PER_ARM)) if self.action_dim >= 2 * PER_ARM else []
            )
            finger_idxs = list(range(ARM_PER_ARM, PER_ARM)) + (
                list(range(PER_ARM + ARM_PER_ARM, self.action_dim)) if self.action_dim >= 2 * PER_ARM else []
            )
            self._arm_action_idxs = arm_idxs
            self._finger_action_idxs = finger_idxs
            self.clip_actions_per_env = torch.zeros((self.num_envs, self.action_dim), dtype=torch.float32, device=self.device)
            self.clip_actions_per_env[:, finger_idxs] = self.clip_actions + self.action_residual_finger_clip_constant
            if self.is_eval:
                self.clip_actions_per_env[:, arm_idxs] = self.clip_actions + self.action_residual_clip_arm_max
            else:
                # Training: arm clip = base + per-env curriculum extra (broadcast)
                arm_extra = self.curriculum.action_clip_extra.unsqueeze(1).expand(-1, len(arm_idxs))
                self.clip_actions_per_env[:, arm_idxs] = self.clip_actions + arm_extra
        else:
            self._use_arm_finger_clip_split = False
            self.clip_actions_per_env = torch.full((self.num_envs, 1), self.clip_actions, dtype=torch.float32, device=self.device)

        if self.use_action_scale_curriculum:
            self.action_scale_per_env = torch.ones((self.num_envs, self.action_dim), dtype=torch.float32, device=self.device)
        
        self.cumulative_task_rew = torch.zeros(self.num_envs, device=self.device)
        self.cumulative_con_rew = torch.zeros(self.num_envs, device=self.device)
        self.cumulative_imi_rew = torch.zeros(self.num_envs, device=self.device)
        self.cumulative_bc_rew = torch.zeros(self.num_envs, device=self.device)
        self.cumulative_parallel_align_rew = torch.zeros(self.num_envs, device=self.device)
        self.cumulative_sustained_contact_rew = torch.zeros(self.num_envs, device=self.device)
        self.state_obj_pos_error = torch.zeros(self.num_envs, device=self.device)
        self.state_obj_rot_error = torch.zeros(self.num_envs, device=self.device)
        self.obs_sum = torch.zeros(self.num_envs, self.obs_dim, device=self.device)
        # self.cumulative_state_errors = {k: torch.zeros(self.num_envs, device=self.device) for k in self.early_reset_aux_thres.keys()}

        # match isaaclab
        self.reset_terminated = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.reset_time_outs = torch.zeros_like(self.reset_terminated)
        self.reset_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.nan_envs = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        
        # NOTE this must be int dtype for indexing in match_demo_state
        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.int32)
        self.episode_start_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.int32) # this should be demo timestep

        if self.chunk_ep_length > 0:
            # each env idx has a different init timestep
            for i in range(self.num_envs):
                self.episode_start_buf[i] = i % self.chunk_ep_length
                self.episode_length_buf[i] = i % self.chunk_ep_length

        self.max_achieved_length = 0
        self.actions = torch.zeros((self.num_envs, self.action_dim), device=self.device)
        self.last_actions = torch.zeros((self.num_envs, self.action_dim), device=self.device)

        # approximate dist from hand kpt to object surface
        num_obj_parts = 2 
        if self.observe_tip_dist:
            self.kpt_dists_left = torch.zeros((self.num_envs, self.robots['left'].n_kpts, num_obj_parts), device=self.device)
            self.kpt_dists_right = torch.zeros((self.num_envs, self.robots['right'].n_kpts, num_obj_parts), device=self.device)

        if self.observe_contact_force:
            self.contact_forces = torch.zeros((self.num_envs, self.num_obj_links,  self.num_robot_links, 3), device=self.device) 
            self.normal_contact_forces = torch.zeros((self.num_envs, self.num_obj_links,  self.num_robot_links, 3), device=self.device) 
            self.penetration_depth = torch.zeros((self.num_envs), device=self.device) 
            self.n_contacts = torch.zeros((self.num_envs), device=self.device) 
            self.friction_contact_force = torch.zeros((self.num_envs, 3), device=self.device) 

        if self.use_contact_reward:
            self.contact_link_pos = torch.zeros((self.num_envs, self.num_obj_links, self.num_robot_links, 3), device=self.device)
            self.contact_link_valid = torch.zeros((self.num_envs, self.num_obj_links, self.num_robot_links), device=self.device, dtype=torch.bool)
            self.contact_link_count = torch.zeros((self.num_envs, self.num_obj_links, self.num_robot_links), device=self.device, dtype=torch.int32)
        if self.observe_contact_pos:
            self.contact_pos = torch.zeros((500, self.num_envs, 3), device=self.device)
            self.contact_pos_mask = torch.zeros((500, self.num_envs, self.num_obj_links, self.num_robot_links), device=self.device, dtype=torch.bool)
        
        self.extras = dict() 

    def _apply_action_scale_curriculum(self, env_idxs=None):
        if not self.use_action_scale_curriculum:
            return
        for robot in self.robots.values():
            robot.set_action_scale_curriculum(
                self.curriculum.action_scale_arm,
                self.curriculum.action_scale_finger,
            )
        self._update_action_scale_per_env(env_idxs)

    def _update_action_scale_per_env(self, env_idxs=None):
        if not self.use_action_scale_curriculum:
            return
        if env_idxs is None:
            env_idxs = torch.arange(self.num_envs, device=self.device)
        elif not torch.is_tensor(env_idxs):
            env_idxs = torch.as_tensor(env_idxs, device=self.device)
        for name, robot in self.robots.items():
            idxs = self.action_idxs_to_robot[name]
            robot_scales = robot.get_action_scale_vector(
                arm_scale=self.curriculum.action_scale_arm,
                finger_scale=self.curriculum.action_scale_finger,
            )
            self.action_scale_per_env[env_idxs][:, idxs] = robot_scales[env_idxs]
    # def progress_episode_length(self):
    #     self.episode_length_buf += 1
    #     for k, robot in self.robots.items():
    #         robot.episode_length_buf += 1
    #     for k, obj in self.objects.items():
    #         obj.episode_length_buf += 1
    def set_retarget_states(self, step, env_idxs=None):
        if env_idxs is None:
            env_idxs = list(range(self.num_envs))
        """directly set the state of the object and robots from retargeting data, use for visualization"""
        for k, robot in self.robots.items():
            if robot.residual_qpos is not None:
                robot.set_joint_position(
                    joint_targets=robot.residual_qpos[step, torch.arange(self.num_envs, device=self.device), :], 
                    env_idxs=env_idxs,
                )
                robot.set_retarget_states(step)
        if self.n_objects == 1:
            if self.object.demo_dofs is not None:
                targets = self.object.demo_dofs[step][None].repeat(len(env_idxs), 1) 
                self.object.entity.set_dofs_position(targets) 
        self.backend.step()
        self.episode_length_buf += 1 
        self._compute_intermediate_values()
        self.reset_terminated[:], self.reset_time_outs[:] = self._get_dones() 
        self.reset_buf[:] = self.reset_terminated | self.reset_time_outs
        # Count early resets (need_reset but not timeout)
        if self.compute_rewards:
            self._get_rewards()
        if self.record_video:
            self._render_headless()
        return  
    
    def pre_scene_step(self, actions: torch.Tensor):
        """ call this for only stepping the robot/objects"""
        self.last_actions[:] = self.actions
        self.actions[:] = torch.clamp(actions, -self.clip_actions_per_env, self.clip_actions_per_env) * self.action_scale
        
        for k, robot in self.robots.items():
            idxs = self.action_idxs_to_robot[k]
            robot.step(self.actions[:, idxs], self._step_env_idxs)
        for k, obj in self.objects.items():
            obj.step() 

    def step(self, actions):
        assert actions.shape == (self.num_envs, self.action_dim)
        self.last_actions[:] = self.actions
        actions = self.randomization.apply_action_randomization(actions)
        self.actions[:] = torch.clamp(actions, -self.clip_actions_per_env, self.clip_actions_per_env) * self.action_scale
        ##########Calculate environment-wise control target qpos for each robot's PD controller##########
        target_dof_pos_seq = torch.zeros((self.num_envs, self.action_dim, self.k), device=self.device, dtype=torch.float32)
        for i, robot in self.robots.items():
            idxs = self.action_idxs_to_robot[i]
            target_dof_pos = robot.translate_actions(actions[:, idxs]) # (n_envs, n_dof)
            target_dof_pos_seq[:, idxs, :] = self._interpolate_target_dof(robot.dof_pos, target_dof_pos) # (n_envs, n_dof, k)
        ##########K Environment Steps; 1 Control Step##########
        for subk in range(self.k):
            self._sub_step(target_dof_pos_seq[:, :, subk])
        
        
        self.reset_terminated[:], self.reset_time_outs[:] = self._get_dones() 
        ##########################Logging Early Reset Count#########################
        if hasattr(self, 'early_reset_count'):
            early_only = self.reset_terminated & (~self.reset_time_outs)
            inc = int(early_only.sum().item())
            self.early_reset_count += inc

        self.reset_buf[:] = self.reset_terminated | self.reset_time_outs

        rew_dict = dict()
        if self.reference_data:
            rew_dict = self._get_rewards()
        if "log" not in self.extras:
            self.extras["log"] = dict() 

        reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_env_ids) > 0:
            # only log cumulative episode reward if that env_idx is DONE 
            # rew_dict['episode_rew'] = self.cumulative_task_rew[reset_env_ids] 
            self.reset_idx(reset_env_ids)  # rew and obs will be resetted   
        rew_dict = rew_dict if rew_dict is not None else {}
        self.extras["log"].update(rew_dict) 
        if self.use_curriculum:
            rew_grads = self.curriculum.get_reward_grads()
            self.extras["log"].update(
                {f"grad/{k}": v for k, v in rew_grads.items()}
            )
            self.extras["log"].update(
                self.curriculum.get_current_gains()
                )
        # Log early reset count
        if hasattr(self, 'early_reset_count'):
            self.extras["log"]["early_reset_count"] = int(self.early_reset_count)
        
        self.extras["log"]["ert_mean"] = self.early_reset_threshold.mean().item()
        
        # log contact forces
        if self.observe_contact_force:
            self.extras["log"]["contact_force"] = torch.norm(self.contact_forces, dim=-1).max().item()
            self.extras["log"]["normal_contact_force"] = torch.norm(self.normal_contact_forces, dim=-1).max().item()
            self.extras["log"]["penetration_depth"] = self.penetration_depth
            self.extras["log"]["friction_contact_force"] = torch.norm(self.friction_contact_force, dim=-1).max().item()
            self.extras["log"]["n_contacts"] = self.n_contacts
        # get control_force 
        for side in ['left', 'right']:
            robot = self.robots[side]
            control_force = robot.get_control_force()
            self.extras["log"][f"{side}_control_force"] = control_force.mean().item()

        
        # update obs after potential reset_idx: 
        if self.use_rl_games:
            observations = self.get_observations()
            self.obs_buf[:] = observations['policy']
            return observations, self.rew_buf, self.reset_terminated, self.reset_time_outs, self.extras 
        else:
            self.obs_buf[:] = self.get_observations() # if resetted, the obs should be the initial ones
        self.obs_sum[:] += torch.abs(self.obs_buf)  
        return self.obs_buf, None, self.rew_buf, self.reset_buf, self.extras

    def _interpolate_target_dof(self, current_dof_pos: torch.Tensor, target_dof_pos: torch.Tensor):
        assert all(x.dtype == torch.float32 for x in [current_dof_pos, target_dof_pos]), f"dtype must be float32, got {current_dof_pos.dtype}, {target_dof_pos.dtype}"
        interpolated_targets = torch.zeros((self.num_envs, self.action_dim // 2, self.k), device=self.device, dtype=torch.float32)
        for subk in range(self.k):
            interpolated_targets[:, :, subk] = current_dof_pos + ((subk + 1) / float(self.k)) * (target_dof_pos - current_dof_pos)
        return interpolated_targets

    def _sub_step(self, actions):
        """
        actions: torch.Tensor of shape (num_envs, action_dim)
        """

        ##########################DEBUG#########################
        if self.robots['left'].action_mode == 'arm_kinematic' or self.robots['left'].action_mode == 'no_movement' or self.robots['left'].action_mode == 'kinematic':
            left_jt = self.robots['left'].dof_pos[0].detach().cpu().numpy() if isinstance(self.robots['left'].dof_pos, torch.Tensor) else np.asarray(self.robots['left'].dof_pos)[0]
            right_jt = self.robots['right'].dof_pos[0].detach().cpu().numpy() if isinstance(self.robots['right'].dof_pos, torch.Tensor) else np.asarray(self.robots['right'].dof_pos)[0]

        ##########################Step the scene#########################
        for k, robot in self.robots.items():
            idxs = self.action_idxs_to_robot[k]
            robot.step(actions[:, idxs], self._step_env_idxs, is_target_dof=True)
        
        for k, obj in self.objects.items():
            obj.step()
        self.randomization.on_step(self.episode_length_buf)
        self.backend.step()
        if self.record_video:
            # Optionally overlay reference keypoints every step for visualization
            if self.show_reference_keypoints:
                self.show_ref_kpts()
            self._render_headless()
        
        self.episode_length_buf += 1
        self._compute_intermediate_values()
 
    def _quat_multiply(self, q1, q2):
        w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
        w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
        return np.stack([
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ], axis=-1)

    def _quat_normal_perpendicular(self, wxyz):
        q = np.asarray(wxyz, dtype=float)
        norm = np.linalg.norm(q, axis=-1, keepdims=True)
        q = q / (norm + 1e-12)
        
        sqrt2_over_2 = np.sqrt(2) / 2
        q_y90 = np.array([sqrt2_over_2, 0.0, sqrt2_over_2, 0.0])
        
        q_normal = self._quat_multiply(q, q_y90)
        
        norm_normal = np.linalg.norm(q_normal, axis=-1, keepdims=True)
        mask = norm_normal > 1e-8
        safe_norm = np.where(mask, norm_normal, 1.0)
        q_normal_normalized = q_normal / safe_norm
        q_normal = np.where(mask, q_normal_normalized, q_normal)
        return q_normal

    def _get_rewards(self):
        if self.n_objects == 1:
            obj = self.objects[self.object_names[0]]  
            obj_pos, obj_quat, obj_arti = obj.root_pos, obj.root_quat, obj.dof_pos
        else:
            obj_pos, obj_quat, obj_arti = None, None, None
        
        bc_dist = torch.cat([robot.get_bc_dist() for robot in self.robots.values()], dim=-1)
        bc_dist_finger = torch.cat([robot.get_finger_bc_dist() for robot in self.robots.values()], dim=-1)
        joint_vel_arm_left = self.robots['left'].dof_vel[:, self.robots['left'].arm_dof_idxs] if self.robots['left'].with_arm else None
        joint_vel_arm_right = self.robots['right'].dof_vel[:, self.robots['right'].arm_dof_idxs] if self.robots['right'].with_arm else None
        joint_vel_finger_left = self.robots['left'].dof_vel[:, self.robots['left'].finger_dof_idxs]
        joint_vel_finger_right = self.robots['right'].dof_vel[:, self.robots['right'].finger_dof_idxs]
        
        control_force_left = self.robots['left'].get_control_force()  # (N, num_actuated_dofs)
        actuated_to_pos_left = {dof_idx: pos for pos, dof_idx in enumerate(self.robots['left'].actuated_dof_idxs)}
        finger_positions_left = [actuated_to_pos_left[idx] for idx in self.robots['left'].finger_dof_idxs if idx in actuated_to_pos_left]
        joint_forces_left = control_force_left[:, finger_positions_left]  # (N, num_finger_dofs)
        
        control_force_right = self.robots['right'].get_control_force()  # (N, num_actuated_dofs)
        actuated_to_pos_right = {dof_idx: pos for pos, dof_idx in enumerate(self.robots['right'].actuated_dof_idxs)}
        finger_positions_right = [actuated_to_pos_right[idx] for idx in self.robots['right'].finger_dof_idxs if idx in actuated_to_pos_right]
        joint_forces_right = control_force_right[:, finger_positions_right]  # (N, num_finger_dofs)

        reward_kwargs = dict(
            actions=self.actions,
            bc_dist=bc_dist,
            obj_pos=obj_pos,
            obj_quat=obj_quat,
            obj_arti=obj_arti,
            kpts_left=self.robots['left'].kpt_pos,
            kpts_right=self.robots['right'].kpt_pos,
            episode_length_buf=self.episode_length_buf,
            contact_link_pos_left=None,
            contact_link_valid_left=None,
            contact_link_pos_right=None,
            contact_link_valid_right=None,
            wrist_pose_left=self.robots['left'].wrist_pose,
            wrist_pose_right=self.robots['right'].wrist_pose,
            contact_forces=None,
            bc_dist_finger=bc_dist_finger,
            joint_vel_arm_left=joint_vel_arm_left,
            joint_vel_arm_right=joint_vel_arm_right,
            joint_vel_finger_left=joint_vel_finger_left,
            joint_vel_finger_right=joint_vel_finger_right,
            joint_forces_left=joint_forces_left,
            joint_forces_right=joint_forces_right,
            )
        if self.use_contact_reward:
            # Build mappings from global link idx to link name
            left_contact_idx_to_name = {link.idx: link.name for link in self.robots['left'].entity.links}
            right_contact_idx_to_name = {link.idx: link.name for link in self.robots['right'].entity.links}
            
            # Get quaternions for filtered contact links only (not all robot links)
            # Create mapping from global index to local index for each robot
            left_global_to_local = {link.idx: i for i, link in enumerate(self.robots['left'].entity.links)}
            right_global_to_local = {link.idx: i for i, link in enumerate(self.robots['right'].entity.links)}
            
            # Get filtered global indices
            left_keep_global = self.filter_links_b[:self.num_left_contact_links].cpu().numpy()
            right_keep_global = self.filter_links_b[self.num_left_contact_links:].cpu().numpy()
            
            # Get local indices for filtered links
            left_keep_local = [left_global_to_local[gidx] for gidx in left_keep_global]
            right_keep_local = [right_global_to_local[gidx] for gidx in right_keep_global]
            
            # Get quaternions for filtered links only
            left_quats = self.backend.get_links_quat(self.robots['left'].entity, left_keep_local).cpu().numpy()
            right_quats = self.backend.get_links_quat(self.robots['right'].entity, right_keep_local).cpu().numpy()
            
            link_surface_normal_left = self._quat_normal_perpendicular(left_quats)
            link_surface_normal_right = self._quat_normal_perpendicular(right_quats)

            reward_kwargs.update(
                contact_link_pos_left=self.contact_link_pos[:, :, :self.num_left_contact_links], # N, 2, num_collision_links, 3
                contact_link_valid_left=self.contact_link_valid[:, :, :self.num_left_contact_links],
                contact_link_pos_right=self.contact_link_pos[:, :, self.num_left_contact_links:],
                contact_link_valid_right=self.contact_link_valid[:, :, self.num_left_contact_links:],
            )
        if self.observe_contact_force:
            reward_kwargs.update(
                contact_forces=self.contact_forces
            )
        rewards, rew_dict = self.reward_module.compute_reward(
            **reward_kwargs
        )
        
        if not self.use_rl_games:
            # scale the reward by 0.1 manually to match the scale in rl_games
            rewards *= 0.1

        self.rew_dict = rew_dict 
        self.rew_buf[:] = rewards
        # there's potentially nan values 
        self.rew_buf[self.nan_envs] = -1.0
        task_rewards = rew_dict['task_rew'] # use task_rew for reset
        task_rewards[self.nan_envs] = -1.0
        rew_dict['task_rew'] = task_rewards
        self.cumulative_task_rew[:] += task_rewards if self.n_objects == 1 else rewards 
        
        if 'con_rew' in rew_dict:
            con_rew = rew_dict['con_rew']
            con_rew[self.nan_envs] = -1.0
            self.cumulative_con_rew[:] += con_rew
        if 'imi_rew' in rew_dict:
            imi_rew = rew_dict['imi_rew']
            imi_rew[self.nan_envs] = -1.0
            self.cumulative_imi_rew[:] += imi_rew
        if 'bc_rew' in rew_dict:
            bc_rew = rew_dict['bc_rew']
            bc_rew[self.nan_envs] = -1.0
            self.cumulative_bc_rew[:] += bc_rew
        if 'parallel_align_rew' in rew_dict:
            parallel_align_rew = rew_dict['parallel_align_rew']
            parallel_align_rew[self.nan_envs] = -1.0
            self.cumulative_parallel_align_rew[:] += parallel_align_rew
        if 'sustained_contact_rew' in rew_dict:
            sustained_contact_rew = rew_dict['sustained_contact_rew']
            sustained_contact_rew[self.nan_envs] = -1.0
            self.cumulative_sustained_contact_rew[:] += sustained_contact_rew
        if 'pos_dist' in rew_dict:
            state_error = rew_dict['pos_dist']
            state_error[self.nan_envs] = EnvConstants.MAX_ERROR
            self.state_obj_pos_error[:] = state_error
        if 'rot_dist' in rew_dict:
            state_error = rew_dict['rot_dist']
            state_error[self.nan_envs] = EnvConstants.MAX_ERROR
            self.state_obj_rot_error[:] = state_error

        return rew_dict 


    def _get_dones(self):
        stepped_length = self.episode_length_buf - self.episode_start_buf
        if self.chunk_ep_length > 0:
            timeout = stepped_length >= self.chunk_ep_length
        else:
            timeout = self.episode_length_buf >= self.max_episode_length  # returns true for end of episode

        timeout = timeout | self.nan_envs

        if self.is_eval:
            return timeout, timeout # always let it run to last frame for eval

        object_fell_off = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        first_obj = None

        if self.n_objects == 1:
            first_obj = self.objects[self.object_names[0]]
            object_fell_off = first_obj.root_pos[:, 2] < self.table_height
            
            need_reset = timeout | object_fell_off | self.nan_envs
        else:
            need_reset = timeout | self.nan_envs

        # Check if any environment has a positive early reset threshold
        if self.early_reset_threshold.any() and self.use_ert:
            # early reset curriculum (per-environment thresholds)
            cumulative_rew = self.cumulative_task_rew + self.cumulative_imi_rew + self.cumulative_bc_rew + self.cumulative_con_rew + self.cumulative_parallel_align_rew + self.cumulative_sustained_contact_rew #cumulative_task_rew
            for interval in range(0, self.max_episode_length, self.early_reset_interval):
                # Per-environment threshold: self.early_reset_threshold is shape (num_envs,)
                threshold_for_interval = self.early_reset_threshold * interval
                need_reset = torch.where(
                    (stepped_length > interval) & (self.early_reset_threshold > 0.0),
                    (cumulative_rew < threshold_for_interval) | need_reset, #NOTE: should be | need_reset
                    need_reset
                )
        
        for key, error in zip(
            ['pos_dist', 'rot_dist'],
            [self.state_obj_pos_error, self.state_obj_rot_error]
        ):
            thres = self.early_reset_aux_thres.get(key, 0.0)
            if thres > 0.0:
                need_reset = need_reset | (error > thres)

        for key, cum_rew in zip(
            ['con', 'imi', 'bc'],
            [self.cumulative_con_rew, self.cumulative_imi_rew, self.cumulative_bc_rew]
        ):  
            thres = self.early_reset_aux_thres.get(key, 0.0)
            if thres > 0.0:
                for interval in range(0, self.max_episode_length, 20):   
                    need_reset = torch.where(
                        (stepped_length > interval), cum_rew < thres * interval, need_reset
                    )
        return need_reset, timeout    
    
    def prepare_sliced_contact(self, source='policy', part='top', side='left'):
        """ this does not have to always return the same shape """
        if source == 'policy' and self.use_contact_reward:
            _pos = self.contact_link_pos 
            # set the invalid positions all to 0
            _pos[~self.contact_link_valid] = 0
            part_idx = 0 if part == 'top' else 1
            _pos = _pos[:, part_idx, :]
            if side == 'left':
                _pos = _pos[:, :self.num_left_contact_links]    
            else:
                _pos = _pos[:, self.num_left_contact_links:]

        else:        
            _pos = self.reward_module.match_demo_state(f'contact_links_{side}', self.episode_length_buf) # (N, 2*nlinks, 4) -> last dim is part id
            part_id = 2 if part == 'bottom' else 1
            if len(_pos.shape) == 4:
               # for retargeted contact, the shape is (N, 2, nlinks, 4) 
               _pos = _pos.reshape(self.num_envs, -1, 4)
            # only take positions that has the correct part id
            demo_part_valid = (_pos[:, :, -1] == part_id)# skip valid mask& demo_valid_contact
            # set invalid positions to 0
            _pos[~demo_part_valid] = 0
            _pos = _pos[:, :, :3]
        return _pos 
        
    def _compute_intermediate_values(self):
        for name, robot in self.robots.items():
            robot.update_value_buffers()
            self.nan_envs[:] = self.nan_envs | robot.get_nan_envs()

        for name, obj in self.objects.items():
            obj.update_value_buffers() 
            self.nan_envs[:] = self.nan_envs | obj.get_nan_envs()

        if self.observe_contact_force or self.use_contact_reward:
            entity_a = self.object.entity
            contact_info = get_filtered_contacts(
                contact_data=self.backend.get_contact_data(entity_a),
                n_contacts=self.backend.get_n_contacts(entity_a),
                entity_a_geom_start=self.backend.get_geom_start(entity_a),
                entity_a_geom_end=self.backend.get_geom_end(entity_a),
                entity_a_link_start=self.backend.get_link_start(entity_a),
                entity_a_link_end=self.backend.get_link_end(entity_a),
                filter_links_a=self.filter_links_a,
                filter_links_b=self.filter_links_b,
                return_link_force=self.observe_contact_force,
                return_link_pos=self.use_contact_reward,
                device=self.device,
            )
            
            self.penetration_depth[:] = contact_info['penetration_depth'].mean(dim=0).squeeze(0)
            self.n_contacts[:] = (self.backend.get_n_contacts(self.robots['left'].entity) + self.backend.get_n_contacts(self.robots['right'].entity)) / 2

            if self.observe_contact_force:
                contact_force = contact_info["contact_force_link_a"] # shape (n_env, n_obj_links, n_robot_links, 3)
                self.contact_forces[:] = contact_force
                self.normal_contact_forces[:] = contact_info["normal_contact_force_link_a"]
                self.friction_contact_force[:] = contact_info['friction_contact_force'].mean(dim=0).squeeze(0)

            if self.use_contact_reward and self.num_obj_links > 0:
                self.contact_link_pos[:] = contact_info['contact_pos_link_a']
                self.contact_link_valid[:] = contact_info['contact_pos_link_a_valid']
                self.contact_link_count[:] = contact_info['contact_link_count']
            if self.observe_contact_pos:
                self.contact_pos[:] = contact_info['contact_pos']
                self.contact_pos_mask[:] = contact_info['contact_pos_link_mask']
            
        contact_dict = dict()
        for key in self.contact_markers.keys():
            source, part, side = key.split('_')
            contact_dict[key] = self.prepare_sliced_contact(source, part, side) 
        self.update_contact_markers(contact_dict)

    def _apply_collision_cfg_contype(self, collision_cfg: dict):
        """Apply collision configuration using contype/conaffinity bitmasks.
        
        collision_cfg format:
        {
            'link_groups': {
                'group_name': ['link1', 'link2', ...],
                ...
            },
            'group_interactions': [
                ('group1', 'group2'),  # These two groups can collide
                ('group1', 'group3'),
                ...
            ]
        }
        """
        link_groups = collision_cfg.get('link_groups', {})
        group_interactions = collision_cfg.get('group_interactions', [])
        
        if not link_groups or not group_interactions:
            print("Warning: collision_cfg missing link_groups or group_interactions")
            return
        
        # Assign each group a unique bit
        group_to_bit = {name: (1 << i) for i, name in enumerate(link_groups.keys())}
        
        # Build conaffinity for each group from interaction pairs
        group_affinities = {name: 0 for name in link_groups.keys()}
        for interaction in group_interactions:
            if len(interaction) != 2:
                print(f"Warning: invalid interaction format: {interaction}")
                continue
            group1, group2 = interaction
            if group1 in group_to_bit and group2 in group_to_bit:
                # Set bits for both directions (symmetric)
                group_affinities[group1] |= group_to_bit[group2]
                group_affinities[group2] |= group_to_bit[group1]
        
        # Debug: print group config
        print(f"\n=== Collision Config Debug ===")
        print(f"Groups: {list(link_groups.keys())}")
        print(f"Group bits: {group_to_bit}")
        print(f"Group affinities: {group_affinities}")
        print(f"Total entities: {len(self.robots)} robots, {len(self.objects)} objects")
        
        # Apply contype/conaffinity to all links in each group
        modified_count = 0
        missing_links = []
        for group_name, link_names in link_groups.items():
            contype = group_to_bit[group_name]
            conaffinity = group_affinities[group_name]
            
            print(f"\nProcessing group '{group_name}': contype={contype}, conaffinity={conaffinity}")
            print(f"  Looking for {len(link_names)} links: {link_names[:3]}..." if len(link_names) > 3 else f"  Looking for {len(link_names)} links: {link_names}")
            
            for link_name in link_names:
                found = False
                for entity_dict in [self.robots, self.objects]:
                    for entity_name, entity_wrapper in entity_dict.items():
                        entity = entity_wrapper.entity
                        if entity is None:
                            print(f"  Warning: entity {entity_name} has no .entity")
                            continue
                        for link in entity.links:
                            if link.name == link_name:
                                found = True
                                num_geoms = len(link.geoms)
                                for geom in link.geoms:
                                    geom._contype = contype
                                    geom._conaffinity = conaffinity
                                    modified_count += 1
                                print(f"  ✓ Set {num_geoms} geoms for link '{link_name}' in entity '{entity_name}'")
                if not found:
                    missing_links.append(link_name)
        
        if missing_links:
            print(f"\n⚠️  Warning: {len(missing_links)} links not found: {missing_links[:5]}...")
        
        print(f"\n=== Summary: Modified {modified_count} geoms across {len(link_groups)} groups ===\n")

    def update_collision_detection(self, disable_substrings: list[str] | None = None):
        """Minimally tighten collision to speed up simulation.
        - Masks: allow only object↔robot and object↔ground.
        - Optionally disable collision on links with name substrings.
        """
        BIT_OBJ = 0x02
        BIT_ROBOT = 0x04

        # Robots: collide only with the object
        for side in ["left", "right"]:
            if side in self.robots:
                ent = self.robots[side].entity
                for link in ent.links:
                    for g in link.geoms:
                        g.contype = BIT_ROBOT
                        g.conaffinity = BIT_OBJ

        def _disable_collision_on_names(entity, substrs):
            for link in entity.links:
                if any(s in link.name for s in substrs):
                    for g in link.geoms:
                        g.contype = 0

        for side in ["left", "right"]:
            if side in self.robots:
                _disable_collision_on_names(self.robots[side].entity, disable_substrings)

    def get_observations(self):
        value_list = []
        all_obs_dict = dict()
        for name, robot in self.robots.items():
            obs_dict = robot.get_observations()
            value_list.extend(list(obs_dict.values()))
            all_obs_dict[name] = obs_dict
        
        for name, obj in self.objects.items():
            obs_dict = obj.get_observations()
            value_list.extend(list(obs_dict.values()))
            all_obs_dict[name] = obs_dict

        if self.chunk_ep_length > 0:
            normalize_ep_len = 2.0 * self.episode_length_buf[:, None].float() / self.demo_length - 1.0
        else:
            normalize_ep_len = 2.0 * self.episode_length_buf[:, None].float() / self.max_episode_length - 1.0
        value_list.append(normalize_ep_len)

        if self.observe_tip_dist:
            obj = self.objects[self.object_names[0]]
            # compute the kpt distances to the object surface
            for side, dists_tensor in zip(['left', 'right'], [self.kpt_dists_left, self.kpt_dists_right]):
                robot = self.robots[side]
                for i, part in enumerate(['top', 'bottom']):
                    part_pose = obj.get_part_pose(part)
                    dists_tensor[:, :, i] = self.compute_closest_vertice_dist_single(
                        self.obj_verts[part], robot.kpt_pos, part_pose
                    )
                    name = f"{side}_kpt_dist_{part}"
                    # print(name, np.round(dists_tensor[:, :, i].cpu().numpy(), 2))
            
            value_list.extend([
                self.kpt_dists_left.flatten(start_dim=1),
                self.kpt_dists_right.flatten(start_dim=1),
                ])

        if self.observe_contact_force:
            force_norm = torch.norm(self.contact_forces, dim=-1) * 0.01 # scale down! max contact force can go to 1000+
            value_list.append(force_norm.flatten(start_dim=1))

        # Action residual curriculum: embed the effective clip value (base + extra) once per joint
        # so the policy knows how much action range it has this episode
        if self.use_action_residual_curriculum:
            if getattr(self, '_use_arm_finger_clip_split', False):
                # Per-joint-type clip: first n_action_residual_obs dims (one per joint type)
                clip_obs = self.clip_actions_per_env[:, :self.n_action_residual_obs]
            else:
                clip_obs = self.clip_actions_per_env.expand(-1, self.n_action_residual_obs)
            value_list.append(clip_obs)

        if self.use_action_scale_curriculum:
            scale_obs = self.action_scale_per_env[:, :self.n_action_scale_obs]
            value_list.append(scale_obs)

        obs = torch.cat(value_list, dim=-1)
        self.obs_dict = all_obs_dict
        # if sum(torch.isnan(obs).flatten()) > 0:
        #     print("NAN OBSERVATIONS")
        #     breakpoint()
        nan_mask = torch.isnan(obs) 
        obs[nan_mask] = -self.clip_observations
        # if there's nan, need immediately reset 
        all_obs_dict['nan_mask'] = nan_mask
        obs = torch.clamp(obs, -self.clip_observations, self.clip_observations)
        obs = self.randomization.apply_observation_randomization(obs)
        if self.use_rl_games:
            return dict(policy=obs, itemized=all_obs_dict, critic=obs) # critic for sil
        return obs 

    def get_privileged_observations(self): 
        return None

    def normalize_episode_rew(self, rewards: torch.Tensor):
        # rewards should be shape (num_envs,)
        avg_rew = rewards / self.max_episode_length
        return avg_rew.mean().item()

    def reset_idx(self, env_idxs=[]):
        if len(env_idxs) == 0:
            return  
        
        self.randomization.on_reset_idx(env_idxs)
        env_idxs = env_idxs.to(self.device)
        progressed = self.episode_length_buf[env_idxs] - self.episode_start_buf[env_idxs]
        progressed_avg = torch.mean(progressed.float()).item()
        self.max_achieved_length = int(self.max_achieved_length * 0.5 + progressed_avg * 0.5)
        if self.use_curriculum:
            episode_rewards = dict()
            if 'task' in self.reward_keys:
                episode_rewards['task'] = self.normalize_episode_rew(self.cumulative_task_rew[env_idxs])
            if 'con' in self.reward_keys:
                episode_rewards['con'] = self.normalize_episode_rew(self.cumulative_con_rew[env_idxs])
            if 'imi' in self.reward_keys:
                episode_rewards['imi'] = self.normalize_episode_rew(self.cumulative_imi_rew[env_idxs])
            if 'bc' in self.reward_keys:
                episode_rewards['bc'] = self.normalize_episode_rew(self.cumulative_bc_rew[env_idxs])
            if 'parallel_align' in self.reward_keys:
                episode_rewards['parallel_align'] = self.normalize_episode_rew(self.cumulative_parallel_align_rew[env_idxs])
            if 'sustained_contact' in self.reward_keys:
                episode_rewards['sustained_contact'] = self.normalize_episode_rew(self.cumulative_sustained_contact_rew[env_idxs])
            self.curriculum.update_progress(episode_rewards, self.max_achieved_length)

        if self.chunk_ep_length > 0:
            self.episode_start_buf[env_idxs] = (env_idxs % self.chunk_ep_length).to(torch.int32).to(self.device)
            self.episode_length_buf[env_idxs] = self.episode_start_buf[env_idxs]
        else:
            self.episode_length_buf[env_idxs] = 0
            self.episode_start_buf[env_idxs] = 0 
        
        if self.rand_init_ratio > 0.0:
            # randomly sample non-zero initial timestep
            # num_rand = int(self.rand_init_ratio * len(env_idxs)) + 1
            # treat this as probability 
            torand = torch.rand(len(env_idxs)) <= self.rand_init_ratio
            # randomly sample from any t within max_episode_length
            # end_t = min(self.max_achieved_length + 1, self.max_episode_length - 1) original
            end_t = self.max_episode_length - 1
            rand_t = torch.randint(40, end_t, (len(env_idxs),), dtype=torch.int32, device=self.device)
            ep_starts = torch.zeros(len(env_idxs), dtype=torch.int32, device=self.device)
            ep_starts[torand] = rand_t[torand] 
            if self.env_cfg.get('rand_init_noise', False):
                self.reference_data._randomize_reference_data(ep_starts, env_idxs, self.env_cfg.get('rand_init_noise_std', 0.3))
            self.episode_length_buf[env_idxs] = ep_starts
            self.episode_start_buf[env_idxs] = ep_starts
        
        for k, robot in self.robots.items():
            robot.reset_idx(env_idxs, self.episode_start_buf[env_idxs])

        for k, obj in self.objects.items():
            obj.reset_idx(env_idxs, self.episode_start_buf[env_idxs])
        
        # Apply arm noise for fine-tuning after normal robot reset
            
        self.last_actions[env_idxs] = 0.0

        # Action residual curriculum: resample per-env arm clip extras for the new episode
        if self.use_action_residual_curriculum:
            self.curriculum.sample_action_clip_extra(env_idxs)
            if getattr(self, '_use_arm_finger_clip_split', False):
                arm_extra = self.curriculum.action_clip_extra[env_idxs].unsqueeze(1).expand(-1, len(self._arm_action_idxs))
                self.clip_actions_per_env[env_idxs][:, self._arm_action_idxs] = self.clip_actions + arm_extra
            else:
                self.clip_actions_per_env[env_idxs, 0] = self.clip_actions + self.curriculum.action_clip_extra[env_idxs]

        if self.use_action_scale_curriculum:
            if self.is_eval:
                self.curriculum.set_action_scale_to_max(env_idxs)
            else:
                self.curriculum.sample_action_scale(env_idxs)
            self._apply_action_scale_curriculum(env_idxs)
        
        self.reset_buf[env_idxs] = True
        self.reset_terminated[env_idxs] = True
        self.reset_time_outs[env_idxs] = True

        # self.rew_buf[env_idxs] = 0.0
        self.cumulative_task_rew[env_idxs] = 0.0
        self.cumulative_con_rew[env_idxs] = 0.0
        self.cumulative_imi_rew[env_idxs] = 0.0
        self.cumulative_bc_rew[env_idxs] = 0.0
        self.cumulative_parallel_align_rew[env_idxs] = 0.0
        self.cumulative_sustained_contact_rew[env_idxs] = 0.0
        self.state_obj_pos_error[env_idxs] = 0.0
        self.state_obj_rot_error[env_idxs] = 0.0
        # self.obs_buf[env_idxs] = 0.0
        
        self.obs_sum[env_idxs] = 0.0   

        # self._compute_intermediate_values()
        if self.observe_tip_dist:
            self.kpt_dists_left[env_idxs] = 0.0
            self.kpt_dists_right[env_idxs] = 0.0
        
        if self.observe_contact_force:
            self.contact_forces[env_idxs] = 0.0
            self.normal_contact_forces[env_idxs] = 0.0
        
        if self.use_contact_reward:
            self.contact_link_pos[env_idxs] = 0.0
            self.contact_link_valid[env_idxs] = False
        if self.observe_contact_pos:  
            self.contact_pos[env_idxs] = 0.0
            self.contact_pos_mask[env_idxs] = False
             
    def reset(self): 
        # reset all envs
        env_idxs = torch.arange(self.num_envs)
        self.reset_idx(env_idxs)  
        if self.use_rl_games:
            return self.get_observations(), dict()
        else:
            self.obs_buf[:] = self.get_observations()
        self.backend.step()
        
        return self.obs_buf, None #self.extras

    def transform_vertice_frame(self, vertices, pose):
        """ transform the vertices to the object frame """
        # vertices: (N, K, 3), pose: (N, 7)
        quat = pose[:, 3:7]
        matrices = matrix_from_quat(quat)
        offsets = pose[:, :3].unsqueeze(1)
        transformed = torch.einsum("nij,nkj->nki", matrices, vertices) + offsets
        return transformed
        
    def compute_closest_vertice_dist_single(self, verts, keypoint_pos, pose):
        # verts: (N, K, 3), keypoint_pos: (N, 3), pose: (N, 7)
        verts = verts.unsqueeze(0).repeat((keypoint_pos.shape[0], 1, 1)).to(pose.device)
        verts = self.transform_vertice_frame(verts, pose)
        dists = torch.cdist(keypoint_pos, verts, p=2)
        min_dists = torch.min(dists, dim=-1).values
        return min_dists
        
    def _apply_camera_offset_noise(self, offset_T, noise_mean, noise_std):
        """Apply Gaussian noise to camera offset transformation matrix."""
        offset_T = np.array(offset_T, dtype=np.float32)
        noise = np.random.normal(noise_mean, noise_std, size=(3,))
        noisy_offset_T = offset_T.copy()
        noisy_offset_T[0:3, 3] += noise
        return noisy_offset_T.tolist()
    
    def _add_camera(self, camera_kwargs):
        ''' Set camera position and direction, NOTE this must be done BEFORE scene.build()''' 
        cameras = dict()
        for name, kwargs in camera_kwargs.items():
            res = kwargs.get('res', EnvConstants.CAMERA_RES)
            if self.num_envs < 3:
                res = (500, 500)
            fov = kwargs.get('fov', 30)
            if self.env_cfg['scene_kwargs'].get('raytrace', False): # ray tracing cam
                res = kwargs.get('raytrace_res', (1024, 1024))
                fov = kwargs.get('raytrace_fov', 18) 
            GUI = kwargs.get('GUI', False) 
            if 'wrist_cam' in name:
                for i in self.backend.rendered_envs:
                    cameras[name+'_'+str(i)] = self.backend.add_camera(
                        name=name+'_'+str(i),
                        camera_kwargs=dict(
                            res=res,
                            fov=fov,
                            GUI=GUI,
                            env_idx=i
                        )
                    )
                    robot = self.robots[name.split('_')[2]]
                    base_link = robot.entity.links[robot.wrist_link_idx] # first moving link by default
                    self.mount_cameras.append(name+'_'+str(i))
                    # Get offset_T and apply noise if specified
                    offset_T = kwargs.get('offset_T', None)
                    if offset_T is not None:
                        noise_mean = kwargs.get('noise_mean', None)
                        noise_std = kwargs.get('noise_std', None)
                        if noise_mean is not None and noise_std is not None:
                            # Apply Gaussian noise to the offset transformation
                            offset_T = self._apply_camera_offset_noise(offset_T, noise_mean, noise_std)
                    self.backend.attach_camera(cameras[name+'_'+str(i)], base_link, offset_T)
            else:
                for i in self.backend.rendered_envs:
                    cameras[name+'_'+str(i)] = self.backend.add_camera(
                        name=name,
                        camera_kwargs=dict(
                            res=res,
                            fov=fov,
                            GUI=GUI,
                            env_idx=i
                        )
                    )
        
        # Create floating cameras for each environment before scene build
        self._floating_cameras = []
        if self.render_camera in camera_kwargs:
            self._setup_floating_cameras(cameras, camera_kwargs)
        
        # Keep single floating camera for backward compatibility
        # Use the first floating camera if available, otherwise fall back to cameras dict
        if len(self._floating_cameras) > 0:
            self._floating_camera = cameras.get(self._floating_cameras[0], None)
        else:
            self._floating_camera = cameras.get(self.render_camera, None)
        self.cameras = cameras 
        self._recording = False
        self._recorded_frames = []
        n_rendered = self.n_rendered_envs if self.n_rendered_envs is not None else self.num_envs
        self._recorded_frames_per_env = {i: [] for i in range(n_rendered)}
        self.camera_frames = {}
    
    def _setup_floating_cameras(self, cameras, camera_kwargs):
        """Setup floating cameras positioned relative to each environment"""
        # Get camera config (used for both eval and training)
        cam_cfg = camera_kwargs.get(self.render_camera, {})
        obj = self.objects[self.object_names[0]]        
        obj_pos = obj.base_pos.cpu().numpy()
        obj_pos[2] += self.delta_z  # Account for cardboard position offset
        
        for env_idx in self.backend.rendered_envs:
            cam_name = f'{self.render_camera}_{env_idx}'
            cameras[cam_name] = self.backend.add_camera(
                name=cam_name,
                camera_kwargs=dict(
                    up=(0.0, 1.0, 0.0) if self.is_eval else (0.0, 0.0, 1.0),
                    res=cam_cfg.get('res', (160, 160)),
                    fov=cam_cfg.get('fov', 30),
                    GUI=cam_cfg.get('GUI', False),
                    env_idx=env_idx
                )
            )
            self._floating_cameras.append(cam_name)
    
    def start_recording(self):
        self._recorded_frames = []
        n_rendered = self.n_rendered_envs if self.n_rendered_envs is not None else self.num_envs
        self._recorded_frames_per_env = {i: [] for i in range(n_rendered)}
        self.camera_frames = {}
        if self.record_video:
            self._recording = True

    def get_current_visual_obs(self):
        current_frames = {}
        if len(self.mount_cameras) > 0:
            for name in self.mount_cameras:
                self.cameras[name].move_to_attach()
                frame, depth_arr, seg_arr, normal_arr = self.cameras[name].render(depth=self.render_depth, segmentation=self.render_segmentation)
                current_frames[name] = {'rgb': frame, 'depth': depth_arr, 'seg': seg_arr, 'normal': normal_arr}
        
        if self._floating_camera is not None:
            frame, depth_arr, seg_arr, normal_arr = self._floating_camera.render(segmentation=self.render_segmentation)
            if self.render_segmentation: 
                frame = np.concatenate(
                    [frame, seg_arr[:,:,None]], axis=-1
                )
            current_frames['floating'] = {'rgb': frame, 'depth': depth_arr, 'seg': seg_arr, 'normal': normal_arr}
        
        return current_frames

    def _render_headless(self): 
        if self._recording and len(self._recorded_frames) < self.max_video_frames and self.record_video:
            # Render from each floating camera for each environment
            if len(self._floating_cameras) > 0:
                for env_idx, cam_name in enumerate(self._floating_cameras):
                    frame, depth_arr, seg_arr, normal_arr = self.cameras[cam_name].render(segmentation=self.render_segmentation)
                    if self.render_segmentation: 
                        frame = np.concatenate([frame, seg_arr[:,:,None]], axis=-1)
                    self._recorded_frames_per_env[env_idx].append(frame)
            
            # Also keep single camera rendering for backward compatibility
            if self._floating_camera is not None:
                frame, depth_arr, seg_arr, normal_arr = self._floating_camera.render(segmentation=self.render_segmentation)
                if self.render_segmentation: 
                    frame = np.concatenate([frame, seg_arr[:,:,None]], axis=-1)
                self._recorded_frames.append(frame)

    def get_recorded_frames(self, wait_for_max=True): 
        """ Stops recording if frames were yielded """
        if len(self._recorded_frames) == 0: 
            return None
        if wait_for_max and len(self._recorded_frames) < self.max_video_frames:
            return None
        frames = self._recorded_frames
        self._recorded_frames = []
        self._recording = False
        return frames
    
    def get_recorded_frames_per_env(self, wait_for_max=True):
        """Get recorded frames for each environment separately.
        
        Returns:
            dict: Dictionary mapping env_idx to list of frames, or None if no frames recorded
        """
        if not self._recorded_frames_per_env or all(len(frames) == 0 for frames in self._recorded_frames_per_env.values()):
            return None
        if wait_for_max and any(len(frames) < self.max_video_frames for frames in self._recorded_frames_per_env.values() if len(frames) > 0):
            return None
        frames_per_env = self._recorded_frames_per_env
        n_rendered = self.n_rendered_envs if self.n_rendered_envs is not None else self.num_envs
        self._recorded_frames_per_env = {i: [] for i in range(n_rendered)}
        self._recording = False
        return frames_per_env
    
    def export_video(self, path, wait_for_max=True):
        if len(self._recorded_frames) == 0:
            return 
        frames = self.get_recorded_frames(wait_for_max=wait_for_max)
        if frames is not None:
            rgb_frames = [frame[:,:,:3] for frame in frames]
            if frames[0].shape[-1] == 4: # fill background with white
                mask_frames = [frame[:,:,3:] for frame in frames]
                # use mask frames to fill in white background 
                rgb_frames = np.array(rgb_frames)
                mask_frames = np.array(mask_frames)
                mask_frames = np.repeat(mask_frames, 3, axis=-1) 
                # max_id = mask_frames.max()
                ground_id = self.ground.idx
                rgb_frames[mask_frames == ground_id] = 255
                rgb_frames = np.clip(rgb_frames, 0, 255).astype(np.uint8)                 
                rgb_frames = [rgb_frames[i] for i in range(len(rgb_frames))]
            path = path + ".mp4" if not path.endswith(".mp4") else path
            from moviepy.editor import ImageSequenceClip 
            clip = ImageSequenceClip(rgb_frames, fps=int(1/self.dt/2))
            clip.write_videofile(path) 
        return frames

    def set_curriculum(self, epoch_num):
        self.epoch_num = epoch_num 
        reset_reward_tracker = False
        reset_env = False
        if self.use_curriculum:
            zero_gains, gains_decayed, reason, reset_env = self.curriculum.set_curriculum(epoch_num)
            rew_weights_decayed = False
            #TODO all this curriculum stuff needs to be put into curriculum specific classes
            rew_weights_decayed = self.curriculum.decay_reward_weights(self.reward_module)
            reset_reward_tracker = (rew_weights_decayed or gains_decayed)
        return reset_reward_tracker, reset_env

    def set_time_dependent_params(self, epoch_num):
        self.epoch_num = epoch_num
        for k, robot in self.robots.items():
            robot.set_time_dependent_params(epoch_num)

    def close(self):
        self.backend.destroy()  # don’t call _gc_exit() manually :contentReference[oaicite:0]{index=0}
        # force Python & CUDA to free everything
        gc.collect()
        torch.cuda.empty_cache()
        return
