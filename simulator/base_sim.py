from abc import ABC, abstractmethod
import torch
from typing import Optional, List, Union, Tuple, Dict, Any

class SimInterface(ABC):
    """
    Abstract base class for simulator interfaces.
    """
    def __init__(self, seed: Any = None, device: str = "cuda"):
        self.solver = None
        self.seed = seed
        self.device = device
    
    @abstractmethod
    def init_scene(self, scene_cfg: Dict) -> Any:
        """Initialize the scene with the given configuration"""
        pass
        
    @abstractmethod
    def build_scene(self, build_cfg: Dict):
        """Build the scene"""
        pass

    @abstractmethod
    def step(self):
        """Step the simulation"""
        pass
        
    @abstractmethod
    def destroy(self):
        """Clean up resources"""
        pass

    @abstractmethod
    def add_entity(self, morph_type: str, morph_kwargs: Dict, surface_kwargs: Dict = None, surface_type: str = 'default', material_kwargs: Dict = None) -> Any:
        """Add an entity to the scene"""
        pass
        
    @abstractmethod
    def add_camera(self, name: str, camera_kwargs: Dict) -> Any:
        """Add a camera to the scene"""
        pass

    @abstractmethod
    def attach_camera(self, camera, base_link, offset_T):
        pass

    @abstractmethod
    def set_camera_pose(self, camera, cam_pos, lookat_pos, up):
        pass

    @abstractmethod
    def set_friction(self, friction_ratio: torch.Tensor, geoms_idx: torch.Tensor, env_idxs: torch.Tensor):
        pass

    @abstractmethod
    def set_com(self, com_shift: torch.Tensor, links_idx: List[int], env_idxs: torch.Tensor):
        pass

    @abstractmethod
    def set_mass(self, mass_shift: torch.Tensor, links_idx: List[int], env_idxs: torch.Tensor):
        pass

    @abstractmethod
    def get_friction(self, geoms_idx: torch.Tensor, env_idxs: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def get_com(self, links_idx: List[int], env_idxs: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def get_mass(self, links_idx: List[int], env_idxs: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def apply_force(self, force: torch.Tensor, links_idx: List[int]):
        pass

    @abstractmethod
    def apply_torque(self, torque: torch.Tensor, links_idx: List[int]):
        pass

    @abstractmethod
    def set_link_friction(self, entity: Any, link_names: List[str], ratios: torch.Tensor, env_idxs: torch.Tensor):
        pass

    @abstractmethod
    def set_gravity(self, gravity_scales: torch.Tensor, env_idxs: torch.Tensor):
        pass

    @abstractmethod
    def set_stiffness(self, stiffness: torch.Tensor, entity: Any, dof_idxs: List[int], env_idxs: torch.Tensor):
        pass

    @abstractmethod
    def set_damping(self, damping: torch.Tensor, entity: Any, dof_idxs: List[int], env_idxs: torch.Tensor):
        pass

    @abstractmethod
    def set_frictionloss(self, frictionloss: torch.Tensor, entity: Any, dof_idxs: List[int], env_idxs: torch.Tensor):
        pass

    @abstractmethod
    def set_armature(self, armature: torch.Tensor, entity: Any, dof_idxs: List[int], env_idxs: torch.Tensor):
        pass

    @property
    @abstractmethod
    def n_geoms(self) -> int:
        pass

    @property
    @abstractmethod
    def scene(self) -> Any:
        pass

    @abstractmethod
    def get_joints(self, entity: Any) -> List[Any]:
        """Get list of joints for the entity"""
        pass

    @abstractmethod
    def get_links(self, entity: Any) -> List[Any]:
        """Get list of links for the entity"""
        pass

    @abstractmethod
    def get_dofs_position(self, entity: Any, dofs_idx_local: List[int] = None) -> torch.Tensor:
        pass

    @abstractmethod
    def get_dofs_velocity(self, entity: Any, dofs_idx_local: List[int] = None) -> torch.Tensor:
        pass

    @abstractmethod
    def set_dofs_position(self, entity: Any, position: torch.Tensor, dofs_idx_local: List[int] = None, zero_velocity: bool = False, envs_idx: Any = None):
        pass

    @abstractmethod
    def set_dofs_kp(self, entity: Any, kp: torch.Tensor, dofs_idx_local: List[int] = None):
        pass

    @abstractmethod
    def set_dofs_kv(self, entity: Any, kv: torch.Tensor, dofs_idx_local: List[int] = None):
        pass

    @abstractmethod
    def set_dofs_force_range(self, entity: Any, lower: torch.Tensor, upper: torch.Tensor, dofs_idx_local: List[int] = None):
        pass

    @abstractmethod
    def control_dofs_position(self, entity: Any, target_pos: torch.Tensor, dofs_idx_local: List[int] = None, envs_idx: Any = None):
        pass

    @abstractmethod
    def get_links_pos(self, entity: Any, links_idx_local: List[int] = None) -> torch.Tensor:
        pass

    @abstractmethod
    def get_links_quat(self, entity: Any, links_idx_local: List[int] = None) -> torch.Tensor:
        pass

    @abstractmethod
    def get_dofs_control_force(self, entity: Any, dofs_idx_local: List[int] = None) -> torch.Tensor:
        pass

    @abstractmethod
    def zero_all_dofs_velocity(self, entity: Any, envs_idx: Any = None):
        pass

    @abstractmethod
    def inverse_kinematics(self, entity: Any, link_idx: int, pos: torch.Tensor, quat: torch.Tensor, init_qpos: torch.Tensor, **kwargs):
        pass

    @abstractmethod
    def get_pos(self, entity: Any) -> torch.Tensor:
        pass

    @abstractmethod
    def get_quat(self, entity: Any) -> torch.Tensor:
        pass

    @abstractmethod
    def get_ang_vel(self, entity: Any) -> torch.Tensor:
        pass

    @abstractmethod
    def get_lin_vel(self, entity: Any) -> torch.Tensor:
        pass

    @abstractmethod
    def set_pos(self, entity: Any, pos: torch.Tensor, envs_idx: Any = None):
        pass

    @abstractmethod
    def set_quat(self, entity: Any, quat: torch.Tensor, envs_idx: Any = None):
        pass

    @abstractmethod
    def get_links_net_contact_force(self, entity: Any) -> torch.Tensor:
        pass
    
    @abstractmethod
    def get_contact_data(self, entity):
        pass

    @abstractmethod
    def get_n_contacts(self, entity):
        pass
    
    @abstractmethod
    def get_geom_start(self, entity):
        pass

    @abstractmethod
    def get_geom_end(self, entity):
        pass

    @abstractmethod
    def get_link_start(self, entity):
        pass
    
    @abstractmethod
    def get_link_end(self, entity):
        pass

    # Constants
    JOINT_TYPE_REVOLUTE = 0
    JOINT_TYPE_PRISMATIC = 1
