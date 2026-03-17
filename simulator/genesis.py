from simulator.base_sim import SimInterface
from typing import Any, Dict, List, Optional
import torch
import genesis as gs

def get_scene_cfg(
    dt=1/60, 
    zero_gravity=False, 
    show_viewer=False, 
    show_fps=False, 
    batch_dofs_info=False, 
    use_visualizer=False,
    n_rendered_envs=None,
    raytrace=False,
    visualize_contact=False,
    enable_joint_limit=True,
    enable_self_collision=False,
    substeps=5,
    max_collision_pairs=100,
    # Extra options
    self_collision_group_filter=False,
    link_group_mapping=None,
):  
    rigid_options = gs.options.RigidOptions(
        dt=dt,
        constraint_solver=gs.constraint_solver.Newton,
        enable_collision=True,
        enable_joint_limit=enable_joint_limit,
        max_collision_pairs=max_collision_pairs,
        batch_dofs_info=batch_dofs_info,
        enable_self_collision=enable_self_collision,
    )
    
    # Apply extra options
    if self_collision_group_filter:
        rigid_options.self_collision_group_filter = True
    if link_group_mapping is not None:
        rigid_options.link_group_mapping = link_group_mapping

    scene_cfg = dict(
        sim_options=gs.options.SimOptions(
            dt=dt,
            substeps=substeps,
            gravity=(0, 0, -9.81) if not zero_gravity else (0, 0, 0),
            #  gravity=(0, 0, 0),
        ), 
        vis_options=gs.options.VisOptions(
            rendered_envs_idx=list(range(n_rendered_envs)),
            show_world_frame=False,
            segmentation_level="entity", # "link" or "entity" or 'geom'
            # NOTE set to false to speed up rendering!!
            ),
        rigid_options=rigid_options,
        viewer_options=gs.options.ViewerOptions( 
            camera_pos=(0.5, 1.5, 1.8), # looking from behind
            camera_lookat=(0.0, -0.15, 1.0),
            camera_fov=30,
        ),
        # use_visualizer=use_visualizer,
        show_viewer=show_viewer,
        show_FPS=show_fps, 
    )
    
    if raytrace:
        scene_cfg['renderer'] = gs.renderers.RayTracer(
            env_surface=gs.surfaces.Emission(
                emissive_texture=gs.textures.ImageTexture(
                    image_path="textures/indoor_bright.png",
                ),
            ),
            env_radius=10.0,
            env_euler=(0, 0, 180),
            lights=[
                {"pos": (0.0, 0.0, 10.0), "radius": 1.0, "color": (15.0, 15.0, 15.0)},
            ],
        )
    return scene_cfg

class GenesisInterface(SimInterface):
    def __init__(self, seed=42, device: str = "cuda") -> None:
        super().__init__(seed, device)
        if not gs._initialized:
            gs.init(seed=seed, backend=gs.gpu, logging_level='warning')
        
        from genesis.engine.solvers.rigid.rigid_solver_decomp import RigidSolver
        self.GenesisRigidSolver = RigidSolver

        self._scene = None
        # Map genesis joint types to abstract constants
        self.JOINT_TYPE_REVOLUTE = gs.JOINT_TYPE.REVOLUTE
        self.JOINT_TYPE_PRISMATIC = gs.JOINT_TYPE.PRISMATIC
    
    @property
    def scene(self) -> Any:
        return self._scene

    def init_scene(self, scene_cfg: Dict) -> Any:
        # If scene_cfg is a dict of kwargs for get_scene_cfg, we process it
        # However, BaseEnv might pass the result of get_scene_cfg.
        # But since we moved get_scene_cfg here, BaseEnv should pass the KWARGS for it.
        # Let's assume input is the kwargs for get_scene_cfg OR the ready config dict
        
        # Checking if it has 'sim_options' key which implies it is already processed
        if 'sim_options' in scene_cfg:
             processed_cfg = scene_cfg
        else:
             processed_cfg = get_scene_cfg(**scene_cfg)

        self._scene = gs.Scene(**processed_cfg)
        self.rendered_envs = list(range(scene_cfg['n_rendered_envs']))
        
        # Find solver
        for solver in self._scene.sim.solvers:
            if type(solver) is self.GenesisRigidSolver:
                self.solver = solver
                break
        return self._scene

    def build_scene(self, build_cfg: Dict):
        self._scene.build(**build_cfg)

    def step(self):
        self._scene.step()
    
    def destroy(self):
        gs.destroy()

    def add_entity(self, morph_type: str, morph_kwargs: Dict, surface_kwargs: Dict = None, surface_type: str = 'default', material_kwargs: Dict = None) -> Any:
        # Construct surface
        surface = None
        if surface_type == 'rough':
            surface = gs.surfaces.Rough(**(surface_kwargs or {}))
        elif surface_type == 'smooth':
            surface = gs.surfaces.Smooth(**(surface_kwargs or {}))
        elif surface_type == 'emission':
             if surface_kwargs and 'image_path' in surface_kwargs:
                 texture = gs.textures.ImageTexture(image_path=surface_kwargs.pop('image_path'))
                 surface = gs.surfaces.Emission(emissive_texture=texture, **surface_kwargs)
             else:
                 surface = gs.surfaces.Emission(**(surface_kwargs or {}))
        elif surface_type == 'default':
            if surface_kwargs and 'image_path' in surface_kwargs:
                texture = gs.textures.ImageTexture(image_path=surface_kwargs.pop('image_path'))
                surface = gs.surfaces.Default(diffuse_texture=texture, **surface_kwargs)
            else:
                 surface = gs.surfaces.Default(**(surface_kwargs or {}))

        # Construct morph
        morph = None
        if morph_type == 'box':
            morph = gs.morphs.Box(**morph_kwargs)
        elif morph_type == 'sphere':
            morph = gs.morphs.Sphere(**morph_kwargs)
        elif morph_type == 'urdf':
            morph = gs.morphs.URDF(**morph_kwargs)
        elif morph_type == 'plane':
            pass
        elif morph_type == 'mesh':
            morph = gs.morphs.Mesh(**morph_kwargs)
        
        if morph is None:
             raise ValueError(f"Unknown morph type: {morph_type}")

        material = None
        if material_kwargs:
            material = gs.materials.Rigid(**material_kwargs)

        entity = self._scene.add_entity(morph, surface=surface, material=material)
        return entity

    def add_camera(self, name: str, camera_kwargs: Dict) -> Any:
        return self._scene.add_camera(**camera_kwargs)

    def attach_camera(self, camera, base_link, offset_T):
        camera.attach(base_link, offset_T)

    def set_camera_pose(self, camera, cam_pos, lookat_pos, up):
        camera.set_pose(pos=cam_pos, lookat=lookat_pos, up=up)
    
    @property
    def n_geoms(self) -> int:
        return self.solver.n_geoms


    def set_friction(self, friction_ratio, geoms_idx, env_idxs):
        self.solver.set_geoms_friction_ratio(
            friction_ratio, 
            geoms_idx=geoms_idx, 
            envs_idx=env_idxs
        )

    def set_com(self, com_shift, links_idx, env_idxs):
        self.solver.set_links_COM_shift(
            com_shift, 
            links_idx=links_idx, 
            envs_idx=env_idxs
        )

    def set_mass(self, mass_shift, links_idx, env_idxs):
        self.solver.set_links_mass_shift(
            mass_shift, 
            links_idx=links_idx, 
            envs_idx=env_idxs
        )

    def get_friction(self, geoms_idx, env_idxs):
        return self.solver.get_geoms_friction_ratio(
            geoms_idx=geoms_idx, 
            envs_idx=env_idxs
        )
    
    def get_com(self, links_idx, env_idxs):
        return self.solver.get_links_COM_shift(
            links_idx=links_idx, 
            envs_idx=env_idxs
        )

    def get_mass(self, links_idx, env_idxs):
        return self.solver.get_links_mass_shift(
            links_idx=links_idx, 
            envs_idx=env_idxs
        )

    def apply_force(self, force, links_idx):
        self.solver.apply_links_external_force(
            force=force, links_idx=links_idx,
        )
    
    def apply_torque(self, torque, links_idx):
        self.solver.apply_links_external_torque(
            torque=torque, links_idx=links_idx,
        )


    def set_link_friction(self, entity, link_names, ratios, env_idxs):
        links_idx_local = [i for i, link in enumerate(entity.links) if link.name in link_names]
        entity.set_friction_ratio(
            friction_ratio=ratios, 
            links_idx_local=links_idx_local,
            envs_idx=env_idxs
        )
    
    def set_gravity(self, gravity_scales, env_idxs):        
        gravity_scales_np = gravity_scales.cpu().numpy()
        env_idxs_np = env_idxs.cpu().numpy()
        
        # Genesis set_gravity doesn't support batch indexing, need to loop
        for i, env_idx in enumerate(env_idxs_np):
            self.solver.set_gravity(
                gravity=gravity_scales_np[i], envs_idx=int(env_idx)
            )
    
    def set_stiffness(self, stiffness, entity, dof_idxs, env_idxs):
        stiffness = stiffness.cpu().numpy()
        env_idxs = env_idxs.cpu().numpy()

        for i, env_idx in enumerate(env_idxs):
            entity.set_dofs_stiffness(
                stiffness=stiffness[i], dofs_idx_local=dof_idxs, envs_idx=int(env_idx)
            )

    def set_frictionloss(self, frictionloss, entity, dof_idxs, env_idxs):
        frictionloss = frictionloss.cpu().numpy()
        env_idxs = env_idxs.cpu().numpy()

        for i, env_idx in enumerate(env_idxs):
            entity.set_dofs_frictionloss(
                frictionloss=frictionloss[i], dofs_idx_local=dof_idxs, envs_idx=int(env_idx)
            )

    def set_armature(self, armature, entity, dof_idxs, env_idxs):
        armature = armature.cpu().numpy()
        env_idxs = env_idxs.cpu().numpy()

        for i, env_idx in enumerate(env_idxs):
            entity.set_dofs_armature(
                armature=armature[i], dofs_idx_local=dof_idxs, envs_idx=int(env_idx)
            )

    def set_damping(self, damping, entity, dof_idxs, env_idxs):
        damping = damping.cpu().numpy()
        env_idxs = env_idxs.cpu().numpy()

        for i, env_idx in enumerate(env_idxs):
            entity.set_dofs_damping(
                damping=damping[i], dofs_idx_local=dof_idxs, envs_idx=int(env_idx)
            )

    def get_joints(self, entity: Any) -> List[Any]:
        return entity.joints

    def get_links(self, entity: Any) -> List[Any]:
        return entity.links

    def get_dofs_position(self, entity: Any, dofs_idx_local: List[int] = None) -> torch.Tensor:
        return entity.get_dofs_position(dofs_idx_local)

    def get_dofs_velocity(self, entity: Any, dofs_idx_local: List[int] = None) -> torch.Tensor:
        return entity.get_dofs_velocity(dofs_idx_local)

    def set_dofs_position(self, entity: Any, position: torch.Tensor, dofs_idx_local: List[int] = None, zero_velocity: bool = False, envs_idx: Any = None):
        entity.set_dofs_position(
            position=position,
            dofs_idx_local=dofs_idx_local,
            zero_velocity=zero_velocity,
            envs_idx=envs_idx,
        )

    def set_dofs_kp(self, entity: Any, kp: torch.Tensor, dofs_idx_local: List[int] = None, envs_idx=None):
        if envs_idx is None:
            entity.set_dofs_kp(kp, dofs_idx_local, envs_idx=envs_idx)
        else:
            for i, idx in enumerate(envs_idx):
                entity.set_dofs_kp(kp[i], dofs_idx_local, envs_idx=idx)

    def set_dofs_kv(self, entity: Any, kv: torch.Tensor, dofs_idx_local: List[int] = None, envs_idx=None):
        if envs_idx is None:
            entity.set_dofs_kv(kv, dofs_idx_local, envs_idx=envs_idx)
        else:
            for i, idx in enumerate(envs_idx):
                entity.set_dofs_kv(kv[i], dofs_idx_local, envs_idx=idx)

    def set_dofs_force_range(self, entity: Any, lower: torch.Tensor, upper: torch.Tensor, dofs_idx_local: List[int] = None, envs_idx=None):
        if envs_idx is None:
            entity.set_dofs_force_range(lower, upper, dofs_idx_local, envs_idx=envs_idx)
        else:
            for i, idx in enumerate(envs_idx):
                entity.set_dofs_force_range(lower[i], upper[i], dofs_idx_local, envs_idx=idx)

    def control_dofs_position(self, entity: Any, target_pos: torch.Tensor, dofs_idx_local: List[int] = None, envs_idx: Any = None):
        entity.control_dofs_position(
            target_pos,
            dofs_idx_local=dofs_idx_local,
            envs_idx=envs_idx,
        )

    def get_links_pos(self, entity: Any, links_idx_local: List[int] = None) -> torch.Tensor:
        return entity.get_links_pos(links_idx_local)

    def get_links_quat(self, entity: Any, links_idx_local: List[int] = None) -> torch.Tensor:
        return entity.get_links_quat(links_idx_local)

    def get_dofs_control_force(self, entity: Any, dofs_idx_local: List[int] = None) -> torch.Tensor:
        return entity.get_dofs_control_force(dofs_idx_local)

    def zero_all_dofs_velocity(self, entity: Any, envs_idx: Any = None):
        entity.zero_all_dofs_velocity(envs_idx=envs_idx)

    def inverse_kinematics(self, entity: Any, link_idx: int, pos: torch.Tensor, quat: torch.Tensor, init_qpos: torch.Tensor, **kwargs):
        # Genesis expects link object, but we abstracted it to pass link index.
        # We need to map index back to link object or entity.links[idx].
        # Assuming link_idx is local index in entity.links
        link = entity.links[link_idx]
        return entity.inverse_kinematics(
            link=link,
            pos=pos,
            quat=quat,
            init_qpos=init_qpos,
            **kwargs
        )

    def get_pos(self, entity: Any) -> torch.Tensor:
        return entity.get_pos()

    def get_quat(self, entity: Any) -> torch.Tensor:
        return entity.get_quat()

    def get_ang_vel(self, entity: Any) -> torch.Tensor:
        return entity.get_ang()

    def get_lin_vel(self, entity: Any) -> torch.Tensor:
        return entity.get_vel()

    def set_pos(self, entity: Any, pos: torch.Tensor, envs_idx: Any = None):
        entity.set_pos(pos=pos, envs_idx=envs_idx)

    def set_quat(self, entity: Any, quat: torch.Tensor, envs_idx: Any = None):
        entity.set_quat(quat=quat, envs_idx=envs_idx)

    def get_links_net_contact_force(self, entity: Any) -> torch.Tensor:
        return entity.get_links_net_contact_force()

    def get_contact_data(self, entity):
        contact_data = entity._solver.collider._collider_state.contact_data
        return contact_data

    def get_n_contacts(self, entity):
        val = entity._solver.collider._collider_state.n_contacts
        return torch.tensor(val.to_numpy())    

    def get_geom_start(self, entity):
        return entity.geom_start

    def get_geom_end(self, entity):
        return entity.geom_end

    def get_link_start(self, entity):
        return entity.link_start
    
    def get_link_end(self, entity):
        return entity.link_end

