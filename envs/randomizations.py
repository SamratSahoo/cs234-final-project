import random  
import torch 
from envs.augmentations import create_transformation_matrix
from collections import defaultdict

class RandomizationModule: 
    """
    Handles randomization of the environment physics 
    """
    def __init__(self, rand_cfg, solver, task_objects, num_envs, reference_data, device, seed, robots=None, black_box=None, table=None, backend=None):
        self.randomize = rand_cfg.get('randomize', False)
        self.rand_cfg = rand_cfg
        
        self.device = device        
        self.backend = backend

        self.num_envs = num_envs
        # self.object = task_object
        self.black_box = black_box
        self.table = table

        self.object = task_objects
        self.objects = None

        self.reference_data = reference_data
        
        self.rng = torch.Generator(device=device)
        self.transform_matrices = None
        self.rng.manual_seed(seed)
        self.robots = robots
        # Gate reference randomization by number of episodes since last change
        if 'types' in self.rand_cfg:
            self.episodes_without_rand = {key: torch.zeros(self.num_envs, device=self.device, dtype=torch.int32) for key in self.rand_cfg['types'].keys()}
        self.transform_matrices = None
        self.env_rand_state = defaultdict(lambda: None)
        # self.backend = backend # Already set above

        self.correlated_action_noise = None
        self.correlated_observation_noise = None

    def on_step(self, episode_length_buf):
        if not self.randomize:
            return 
        self._randomize_force_torque(episode_length_buf)

    def set_randomization_state(self, env_rand_state):
        env_idxs = torch.arange(self.num_envs)
        print(f"Setting randomization state only works for all {self.num_envs} environments at once")
        assert not (self.rand_cfg['types'].get('reference', False) and self.rand_cfg['types'].get('object_init', False)), "Reference and object init cannot be enabled at the same time"
        if self.rand_cfg['types'].get('reference', False):
            self.reference_data.transform_reference_data(
                env_idxs=env_idxs,
                transformation_matrices=torch.from_numpy(env_rand_state['reference']).to(self.device),
                keys_to_transform=self.rand_cfg.get('keys_to_transform'),
            )
        if self.rand_cfg['types'].get('object_init', False):
            self.object.transform_object_state(torch.from_numpy(env_rand_state['object_init']).to(self.device), env_idxs=env_idxs)
        if self.rand_cfg['types'].get('friction', False):
            self.backend.set_friction(torch.from_numpy(env_rand_state['friction']).to(self.device), geoms_idx=torch.arange(self.backend.n_geoms, device=self.device), env_idxs=env_idxs)
        if self.rand_cfg['types'].get('com', False):
            self.backend.set_com(torch.from_numpy(env_rand_state['com']).to(self.device), links_idx=self.object.coll_idxs_global, env_idxs=env_idxs)
        if self.rand_cfg['types'].get('mass', False):
            self.backend.set_mass(torch.from_numpy(env_rand_state['mass']).to(self.device), links_idx=self.object.coll_idxs_global, env_idxs=env_idxs)
        if self.rand_cfg['types'].get('z_transform', False):
            self._adjust_scene_for_z_transform(torch.from_numpy(env_rand_state['z_transform']).to(self.device), env_idxs)
        if self.rand_cfg['types'].get('wrist_pos', False):
            self._apply_wrist_offset_to_init_wrist_pose(torch.from_numpy(env_rand_state['wrist_pos']).to(self.device), env_idxs)

        # The get and set friction should handle all friction for all geoms
        # if self.rand_cfg['types'].get('hand_friction', False):
        #     self._randomize_link_friction(
        #         friction_range=self.rand_cfg['friction'], 
        #         env_idxs=env_idxs, 
        #         entity=self.robots['left'].entity, 
        #         link_names=self.robots['left'].hand_links
        #     )
        #     self._randomize_link_friction(
        #         friction_range=self.rand_cfg['friction'], 
        #         env_idxs=env_idxs, 
        #         entity=self.robots['right'].entity, 
        #         link_names=self.robots['right'].hand_links
        #     )

    def apply_action_randomization(self, action, env_idxs=None):
        if self.rand_cfg['types'].get('action_noise_correlated', False):
            action = self._randomize_action_noise(action, correlated=True, 
                noise_range=self.rand_cfg.get('correlated_action_noise_range'), env_idxs=env_idxs
            )

        if self.rand_cfg['types'].get('action_noise_uncorrelated', False):
            action = self._randomize_action_noise(action, correlated=False, 
                noise_range=self.rand_cfg.get('uncorrelated_action_noise_range'), env_idxs=env_idxs
            )
        
        return action

    def apply_observation_randomization(self, observation, env_idxs=None):
        if self.rand_cfg['types'].get('observation_noise_correlated', False):
            observation = self._randomize_observation_noise(observation, correlated=True, 
                noise_range=self.rand_cfg.get('correlated_observation_noise_range'), env_idxs=env_idxs
            )

        if self.rand_cfg['types'].get('observation_noise_uncorrelated', False):
            observation = self._randomize_observation_noise(observation, correlated=False, 
                noise_range=self.rand_cfg.get('uncorrelated_observation_noise_range'), env_idxs=env_idxs
            )
        
        return observation

    def on_reset_idx(self, env_idxs):
        if not self.randomize:
            return
        
        #================= assertion checks =================================
        assert not (self.rand_cfg['types'].get('reference', False) and self.rand_cfg['types'].get('object_init', False)), "Reference and object init cannot be enabled at the same time"

        #================================ Randomize the physics =================================
        if self.rand_cfg['types'].get('friction', False):
            self._randomize_link_friction(friction_range=self.rand_cfg['friction'], env_idxs=env_idxs)
        if self.rand_cfg['types'].get('hand_friction', False):
            self._randomize_link_friction(
                friction_range=self.rand_cfg['hand_friction_range'], 
                env_idxs=env_idxs, 
                entity=self.robots['left'].entity, 
                link_names=self.robots['left'].hand_links
            )
            self._randomize_link_friction(
                friction_range=self.rand_cfg['hand_friction_range'], 
                env_idxs=env_idxs, 
                entity=self.robots['right'].entity, 
                link_names=self.robots['right'].hand_links
            )
        
        if self.rand_cfg['types'].get('gravity', False):
            self._randomize_gravity(gravity_range=self.rand_cfg.get('gravity', (0, 0.4)), env_idxs=env_idxs)
        if self.rand_cfg['types'].get('robot_stiffness', False):
            self._randomize_entity_joint_stiffness(
                stiffness_range=self.rand_cfg.get('robot_stiffness_range', (0.75, 1.5)), 
                env_idxs=env_idxs,
                entity=self.robots['left'].entity,
                dof_idxs=self.robots['left'].actuated_dof_idxs
            )
            self._randomize_entity_joint_stiffness(
                stiffness_range=self.rand_cfg.get('robot_stiffness_range', (0.75, 1.5)), 
                env_idxs=env_idxs,
                entity=self.robots['right'].entity,
                dof_idxs=self.robots['right'].actuated_dof_idxs
            )

        if self.rand_cfg['types'].get('object_stiffness', False):
            self._randomize_entity_joint_stiffness(
                stiffness_range=self.rand_cfg.get('object_stiffness_range', (0.75, 1.5)), 
                env_idxs=env_idxs,
                entity=self.object.entity,
                dof_idxs=self.object.dof_idxs
            )

        if self.rand_cfg['types'].get('frictionloss', False):
            self._randomize_entity_joint_frictionloss(
                frictionloss_range=self.rand_cfg.get('frictionloss_range', (0.75, 1.5)), 
                env_idxs=env_idxs,
                entity=self.object.entity,
                dof_idxs=self.object.dof_idxs
            )
        
        if self.rand_cfg['types'].get('armature', False):
            self._randomize_entity_joint_armature(
                armature_range=self.rand_cfg.get('armature_range', (0.75, 1.5)), 
                env_idxs=env_idxs,
                entity=self.object.entity,
                dof_idxs=self.object.dof_idxs
            )

        if self.rand_cfg['types'].get('robot_damping', False):  
            self._randomize_entity_joint_damping(
                damping_range=self.rand_cfg.get('robot_damping_range', (0.3, 3)),                 
                env_idxs=env_idxs,
                entity=self.robots['left'].entity,
                dof_idxs=self.robots['left'].actuated_dof_idxs
            )
            self._randomize_entity_joint_damping(
                damping_range=self.rand_cfg.get('robot_damping_range', (0.3, 3)),                 
                env_idxs=env_idxs,
                entity=self.robots['right'].entity,
                dof_idxs=self.robots['right'].actuated_dof_idxs
            )

        if self.rand_cfg['types'].get('object_damping', False):  
            self._randomize_entity_joint_damping(
                damping_range=self.rand_cfg.get('object_damping_range', (0.3, 3)),                 
                env_idxs=env_idxs,
                entity=self.object.entity,
                dof_idxs=self.object.dof_idxs
            )

        if self.rand_cfg['types'].get('robot_lower_joint_limit', False):
            self._randomize_robot_lower_joint_limit(
                limit_range=self.rand_cfg.get('robot_lower_joint_limit_range', (0, 0.01)),
                robot=self.robots['left']
            )
            self._randomize_robot_lower_joint_limit(
                limit_range=self.rand_cfg.get('robot_lower_joint_limit_range', (0, 0.01)),
                robot=self.robots['right']
            )

        if self.rand_cfg['types'].get('robot_upper_joint_limit', False):
            self._randomize_robot_upper_joint_limit(
                limit_range=self.rand_cfg.get('robot_upper_joint_limit_range', (0, 0.01)),
                robot=self.robots['left']
            )
            self._randomize_robot_upper_joint_limit(
                limit_range=self.rand_cfg.get('robot_upper_joint_limit_range', (0, 0.01)),
                robot=self.robots['right']
            )

        if self.rand_cfg['types'].get('com', False):
            self._randomize_com_displacement(com_range=self.rand_cfg['com'], env_idxs=env_idxs)
        if self.rand_cfg['types'].get('mass', False):
            self._randomize_mass(mass_range=self.rand_cfg['mass'], env_idxs=env_idxs)
        if self.rand_cfg['types'].get('mass_top', False):
            self._randomize_mass(mass_range=self.rand_cfg['mass_top'], env_idxs=env_idxs, part="top")
        if self.rand_cfg['types'].get('mass_bottom', False):
            self._randomize_mass(mass_range=self.rand_cfg['mass_bottom'], env_idxs=env_idxs, part="bottom")

        #================================ Randomize the robot and object state =================================
        # NOTE: randomize_reference and randomize_object_init both change the object state, so can only use one
        if self.rand_cfg['types'].get('reference', False):
            self._randomize_reference(env_idxs=env_idxs)
        elif self.rand_cfg['types'].get('object_init', False):
            self._randomize_object_init(env_idxs=env_idxs)
        if self.rand_cfg['types'].get('z_transform', False):
            self._randomize_z_transform(env_idxs=env_idxs)
        if self.rand_cfg['types'].get('wrist_pos', False):
            self._randomize_wrist_position(env_idxs=env_idxs)

    def get_randomization_state(self, env_idxs=None):
        assert env_idxs is None or len(env_idxs) == self.num_envs, "env_idxs must be None or have length equal to num_envs"
        assert not (self.rand_cfg['types'].get('reference', False) and self.rand_cfg['types'].get('object_init', False)), "Reference and object init cannot be enabled at the same time"
        env_idxs = torch.arange(self.num_envs)
        if self.rand_cfg['types'].get('reference', False):
            if self.transform_matrices is not None:
                self.env_rand_state['reference'] = self.transform_matrices[env_idxs].cpu().numpy()
        if self.rand_cfg['types'].get('object_init', False):
            self.env_rand_state['object_init'] = self.object_transform_matrices[env_idxs].cpu().numpy()
        if self.rand_cfg['types'].get('friction', False) or self.rand_cfg['types'].get('hand_friction', False):
            self.env_rand_state['friction'] = self.backend.get_friction(geoms_idx=torch.arange(self.backend.n_geoms, device=self.device), env_idxs=env_idxs).cpu().numpy()
        if self.rand_cfg['types'].get('com', False):
            self.env_rand_state['com'] = self.backend.get_com(links_idx=self.object.coll_idxs_global, env_idxs=env_idxs).cpu().numpy()
        if self.rand_cfg['types'].get('mass', False):
            self.env_rand_state['mass'] = self.backend.get_mass(links_idx=self.object.coll_idxs_global, env_idxs=env_idxs).cpu().numpy()
        if self.rand_cfg['types'].get('z_transform', False):
            self.env_rand_state['z_transform'] = self.transform_z_transform.repeat(env_idxs.numel(), 1).cpu().numpy()
        if self.rand_cfg['types'].get('wrist_pos', False):
            self.env_rand_state['wrist_pos'] = self.wrist_offset.repeat(env_idxs.numel(), 1).cpu().numpy()
        return self.env_rand_state

    def _randomize_reference(self, env_idxs=None):
        env_idxs = env_idxs if env_idxs is not None else range(self.num_envs)
        #========= Restricts the amount of resets to not slow down training==============
        counts = self.episodes_without_rand["reference"][env_idxs.to(self.device)]
        change_mask = counts >= self.rand_cfg.get('min_episodes_randomize_reference')
        # import ipdb; ipdb.set_trace()
        if change_mask.sum() == 0:
            self.episodes_without_rand["reference"][env_idxs] = counts + 1
            return
        if torch.rand(1, generator=self.rng, device=self.device) < self.rand_cfg.get('prob_override_randomize_reference'):
            pass
        elif (change_mask.sum() / self.num_envs) <= self.rand_cfg.get('percent_envs_needed_to_rand'):
            self.episodes_without_rand["reference"][env_idxs] = counts + 1
            return
        # print(f"Env idx {env_idxs.numel()}, Change mask: {change_mask.sum()} / {self.num_envs} = {change_mask.sum() / self.num_envs} <= {self.rand_cfg.get('percent_envs_needed_to_rand')}")
        
        #========= Reset the counters for the envs that are being reset==============
        self.episodes_without_rand["reference"][env_idxs[change_mask]] = 0
        self.episodes_without_rand["reference"][env_idxs[~change_mask]] = counts[~change_mask] + 1
        env_idxs = env_idxs[change_mask]
        T, n = self.reference_data.get_demo_length(), env_idxs.numel()
        # Angles in [min_rot, max_rot]
        pre_augmented_cardboard_pos = torch.tensor(self.rand_cfg.get('default_cardboard_pos'), device=self.device)
        max_rot, min_rot = self.rand_cfg.get('max_rot_rad'), self.rand_cfg.get('min_rot_rad')
        rot = (torch.rand(n, 1, generator=self.rng, device=self.device) * 2.0 - 1.0) * (max_rot - min_rot) + min_rot  # (n,1)
        # Build rotation matrices (around z) via create_transformation_matrix
        Tmats = create_transformation_matrix(rot, pre_augmented_cardboard_pos, self.device)   # (n,4,4)
        # Translations per env (desired offset from OBJ_DEFAULT_POS)
        tx_lo = min(self.rand_cfg['min_trans_x'], self.rand_cfg['max_trans_x'])
        tx_hi = max(self.rand_cfg['min_trans_x'], self.rand_cfg['max_trans_x'])
        ty_lo = min(self.rand_cfg['min_trans_y'], self.rand_cfg['max_trans_y'])
        ty_hi = max(self.rand_cfg['min_trans_y'], self.rand_cfg['max_trans_y'])
        tz_lo = min(self.rand_cfg['min_trans_z'], self.rand_cfg['max_trans_z'])
        tz_hi = max(self.rand_cfg['min_trans_z'], self.rand_cfg['max_trans_z'])

        # uniform random in [0, 1)
        t = torch.rand(n, 3, generator=self.rng, device=self.device)

        # map to [lo, hi]
        t[:, 0] = t[:, 0] * (tx_hi - tx_lo) + tx_lo
        t[:, 1] = t[:, 1] * (ty_hi - ty_lo) + ty_lo
        t[:, 2] = t[:, 2] * (tz_hi - tz_lo) + tz_lo
        Ttrans = torch.zeros(n, 4, 4, device=self.device)
        Ttrans[:, :, :] = torch.eye(4, device=self.device)
        Ttrans[:, :3, 3] = t
        Tfinal = Ttrans @ Tmats
        self.transform_matrices = Tfinal
        self.reference_data.transform_reference_data(
            env_idxs=env_idxs,
            transformation_matrices=Tfinal,
            keys_to_transform=self.rand_cfg.get('keys_to_transform'),
            rotation_center=pre_augmented_cardboard_pos,
        )

    def _randomize_object_init(self, env_idxs=None):
        env_idxs = env_idxs if env_idxs is not None else torch.arange(self.num_envs)
        n = len(env_idxs)
        rot = (torch.rand(n, 1, generator=self.rng, device=self.device) * 2.0 - 1.0) * (self.rand_cfg.get('max_rot_rad') - self.rand_cfg.get('min_rot_rad') + self.rand_cfg.get('min_rot_rad'))
        default_pos = torch.tensor(self.rand_cfg.get('default_cardboard_pos'), device=self.device)
        Tmats = create_transformation_matrix(rot, default_pos, self.device)
        tx, ty, tz = (
            random.uniform(self.rand_cfg.get('min_trans_x'),self.rand_cfg.get('max_trans_x')),
            random.uniform(self.rand_cfg.get('min_trans_y'),self.rand_cfg.get('max_trans_y')),
            random.uniform(self.rand_cfg.get('min_trans_z'),self.rand_cfg.get('max_trans_z'))
        )

        t = torch.rand(n, 3, generator=self.rng, device=self.device)
        t[:, 0] = t[:, 0] * (2 * tx) - tx
        t[:, 1] = t[:, 1] * (2 * ty) - ty
        t[:, 2] = t[:, 2] * (2 * tz) - tz
        Ttrans = torch.eye(4, device=self.device).repeat(n, 1, 1)
        Ttrans[:, :3, 3] = t
        self.object_transform_matrices  = Ttrans @ Tmats
        self.object.transform_object_state(self.object_transform_matrices, env_idxs=env_idxs)
            
    def _randomize_link_friction(self, friction_range=(0.3, 1.5), env_idxs=None, link_names=None, entity=None):
        env_idxs = env_idxs if env_idxs is not None else range(self.num_envs)
        if link_names is None or entity is None:
            _min, _max = friction_range 
            ratios = torch.rand((len(env_idxs), 1), dtype=float, device=self.device).repeat(1, self.backend.n_geoms)
            ratios = ratios * (_max - _min) + _min

            self.backend.set_friction(
                friction_ratio=ratios, 
                geoms_idx=torch.arange(self.backend.n_geoms, device=self.device),
                env_idxs=env_idxs
            )
        else:
            _min, _max = friction_range 
            ratios = torch.rand((len(env_idxs), len(link_names)), dtype=float, device=self.device)
            ratios = ratios * (_max - _min) + _min

            self.backend.set_link_friction(
                entity=entity,
                link_names=link_names,
                env_idxs=env_idxs,
                ratios=ratios
            )
    
    def _randomize_com_displacement(self, com_range=(-0.05, 0.05), env_idxs=None):
        if self.object is None:
            return
        env_idxs = env_idxs if env_idxs is not None else range(self.num_envs)
        _min, _max = com_range 
        # randomize object links com 
        obj_link_ids = self.object.coll_idxs_global
        n_links = len(obj_link_ids)
        com_displacement = torch.rand((len(env_idxs), n_links, 3), dtype=torch.float, device=self.device)
        com_displacement = com_displacement * (_max - _min) + _min
        self.backend.set_com(com_displacement, obj_link_ids, env_idxs)

    def _randomize_mass(self, mass_range=(-0.1, 0.5), env_idxs=None, part=None):
        if self.object is None:
            return
        env_idxs = env_idxs if env_idxs is not None else range(self.num_envs)
        _min, _max = mass_range
        obj_link_ids = self.object.coll_idxs_global
        
        if part is not None:
            filtered_ids = []
            for link in self.object.entity.links:
                if part in link.name and link.idx in obj_link_ids:
                    filtered_ids.append(link.idx)
            obj_link_ids = filtered_ids

        if len(obj_link_ids) > 0:
            n_links = len(obj_link_ids)
            mass_shift = torch.rand((len(env_idxs), n_links), dtype=torch.float, device=self.device)
            mass_shift = mass_shift * (_max - _min) + _min
            self.backend.set_mass(mass_shift, obj_link_ids, env_idxs)
    
    def _randomize_force_torque(self, episode_length_buf):
        """ apply random external force on the object """
        if not self.rand_cfg.get('external_force', False):
            return 

        if self.object is None:
            return 
        # only apply at probality of force_prob
        force_prob = self.rand_cfg.get('force_prob', 0.5)
        torand = torch.rand(self.num_envs, dtype=float) < force_prob
        
        pos = self.object.part_pos # (N, 2, 3)
        obj_link_idxs = self.object.coll_idxs_global 
        # random sample around the object pos
        rand_force = torch.randn_like(pos)
        rand_force += pos

        xy_force_scale = self.rand_cfg.get('force_scale', 5.0)
        z_force_scale = self.rand_cfg.get('z_force_scale', xy_force_scale)
        # Per-axis scaling: XY by xy_force_scale, Z by z_force_scale, with random factor
        component_scales = torch.ones_like(rand_force, device=rand_force.device, dtype=rand_force.dtype) * xy_force_scale
        component_scales[:, :, 2] = z_force_scale
        force_scales = torch.rand_like(rand_force) * 1.5
        rand_force = rand_force * force_scales * component_scales
        rand_force[~torand, :] = 0.0

        if self.rand_cfg.get('force_xy_only', False):
            rand_force[:, :, 2] = 0

        # We only want negative forces when applying it to the z direction
        rand_force[:, :, 2] = -torch.abs(rand_force[:, :, 2])

        self.backend.apply_force(
            force=rand_force, links_idx=obj_link_idxs,
        )

        # random torque
        rand_torque = torch.randn((self.num_envs, len(obj_link_idxs), 3), dtype=float)
        torque_scale = self.rand_cfg.get('torque_scale', 5.0)
        torque_scales = torch.rand_like(rand_torque) * 1.5 * torque_scale
        rand_torque *= torque_scales.to(rand_torque.device)
        rand_torque[~torand, :] = 0.0 
        self.backend.apply_torque(
            torque=rand_torque, links_idx=obj_link_idxs
        )
    
    def _randomize_z_transform(self, env_idxs=None):
        assert self.black_box and self.table, "Random Z transform requires both the table and black box"

        self.transform_z_transform = random.uniform(self.rand_cfg.get("random_transform_lower", 0.0), self.rand_cfg.get("random_transform_upper", 0.1))
        self._adjust_scene_for_z_transform(env_idxs)

    def _randomize_wrist_position(self, env_idxs=None): 
        wrist_offset_x = random.uniform(self.rand_cfg['min_wrist_offset_x'], self.rand_cfg['max_wrist_offset_x'])
        wrist_offset_y = random.uniform(self.rand_cfg['min_wrist_offset_y'], self.rand_cfg['max_wrist_offset_y'])
        wrist_offset_z = random.uniform(self.rand_cfg['min_wrist_offset_z'], self.rand_cfg['max_wrist_offset_z'])
        self.wrist_offset = torch.tensor([wrist_offset_x, wrist_offset_y, wrist_offset_z], device=self.device)
        self._apply_wrist_offset_to_init_wrist_pose(self.wrist_offset, env_idxs)

    def _randomize_observation_noise(self, observation, correlated=False, noise_range=(0, 0.001), env_idxs=None):
        if env_idxs is None:
            env_idxs = torch.arange(self.num_envs)
        _min, _max = noise_range
        noise_std = torch.rand(self.num_envs, device=observation.device) * (_max - _min) + _min
        if correlated:
            if self.correlated_observation_noise is None:
                self.correlated_observation_noise = torch.randn(self.num_envs, 1, device=observation.device) * noise_std[:, None]
            return observation[env_idxs] + self.correlated_observation_noise[env_idxs]
        else:
            std = noise_std[env_idxs][:, None]
            uncorrelated_noise = torch.randn_like(observation[env_idxs]) * std
            return observation[env_idxs] + uncorrelated_noise

    def _randomize_action_noise(self, action, correlated=False, noise_range=(0, 0.001), env_idxs=None):
        if env_idxs is None:
            env_idxs = torch.arange(self.num_envs)

        _min, _max = noise_range
        noise_std = torch.rand(self.num_envs, device=action.device) * (_max - _min) + _min
        if correlated:
            if self.correlated_action_noise is None:
                self.correlated_action_noise = torch.randn(self.num_envs, 1, device=action.device) * noise_std[:, None]
            return action[env_idxs] + self.correlated_action_noise[env_idxs]
        else:
            std = noise_std[env_idxs][:, None]
            uncorrelated_noise = torch.randn_like(action[env_idxs]) * std
            return action[env_idxs] + uncorrelated_noise

    def _randomize_gravity(self, gravity_range=(0, 0.4), env_idxs=None):
        _min, _max = gravity_range 
        scale = torch.rand(len(env_idxs), dtype=float, device=self.device)
        scale = (scale * (_max - _min) + _min) * -9.81
        
        gravity_scales = torch.zeros((len(env_idxs), 3), device=self.device)
        gravity_scales[:, 2] = scale
        
        self.backend.set_gravity(gravity_range, env_idxs)

    def _randomize_robot_lower_joint_limit(self, limit_range=(0, 0.01), robot=None):
        _min, _max = limit_range        
        limit_scaling = 1 + (random.normalvariate(mu=0, sigma=1)) * (_max - _min) + _min

        robot.set_lower_joint_limit_scalar(limit_scaling)

    def _randomize_robot_upper_joint_limit(self, limit_range=(0, 0.01), robot=None):
        _min, _max = limit_range        
        limit_scaling = 1 + (random.normalvariate(mu=0, sigma=1)) * (_max - _min) + _min

        robot.set_upper_joint_limit_scalar(limit_scaling)

    def _randomize_entity_joint_stiffness(self, stiffness_range=(0.75, 1.5), entity=None, dof_idxs=None, env_idxs=None):
        if env_idxs is None:
            env_idxs = torch.arange(self.num_envs)

        _min, _max = stiffness_range 
        stiffness = torch.randn(len(env_idxs), len(dof_idxs), device=self.device) * (_max - _min) + _min

        self.backend.set_stiffness(
            stiffness=stiffness,
            entity=entity,
            dof_idxs=dof_idxs,
            env_idxs=env_idxs
        )

    def _randomize_entity_joint_frictionloss(self, frictionloss_range=(0.75, 1.5), entity=None, dof_idxs=None, env_idxs=None):
        if env_idxs is None:
            env_idxs = torch.arange(self.num_envs)

        _min, _max = frictionloss_range 
        friction_loss = torch.randn(len(env_idxs), len(dof_idxs)) * (_max - _min) + _min

        self.backend.set_frictionloss(
            frictionloss=friction_loss,
            entity=entity,
            dof_idxs=dof_idxs,
            env_idxs=env_idxs
        )

    def _randomize_entity_joint_armature(self, armature_range=(0.75, 1.5), entity=None, dof_idxs=None, env_idxs=None):
        if env_idxs is None:
            env_idxs = torch.arange(self.num_envs)

        _min, _max = armature_range 
        armature = torch.randn(len(env_idxs), len(dof_idxs)) * (_max - _min) + _min

        self.backend.set_armature(
            armature=armature,
            entity=entity,
            dof_idxs=dof_idxs,
            env_idxs=env_idxs
        )


    def _randomize_entity_joint_damping(self, damping_range=(0.3, 3),entity=None, dof_idxs=None,env_idxs=None):
        if env_idxs is None:
            env_idxs = torch.arange(self.num_envs)
            
        _min, _max = damping_range
        damping = torch.randn(len(env_idxs), len(dof_idxs), device=self.device) * (_max - _min) + _min

        self.backend.set_damping(
            damping=damping,
            entity=entity,
            dof_idxs=dof_idxs,
            env_idxs=env_idxs
        )

    def _apply_wrist_offset_to_init_wrist_pose(self, wrist_offset, env_idxs=None):
        for side in ['left', 'right']:
            wrist_offset = wrist_offset.to(self.device)
            wrist_pose = self.robots[side].default_wrist_pose.clone().to(self.device)
            wrist_pose[:, 0] = wrist_pose[:, 0] + wrist_offset[0] if side == 'left' else wrist_pose[:, 0] - wrist_offset[0]
            wrist_pose[:, 1] += wrist_offset[1]
            wrist_pose[:, 2] += wrist_offset[2]
            self.robots[side].set_init_wrist_pose(wrist_pose, env_idxs)
