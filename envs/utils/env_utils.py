from envs.base_env import BaseEnv
import pickle
from rl.rl_games_wrapper import RlGamesVecEnvWrapper, RlGamesGpuEnv
from rl.utils import replace_project_root_in_cfg
import yaml
import os
import copy
from rl_games.common import env_configurations, vecenv
from rl_games.common.algo_observer import IsaacAlgoObserver
from rl_games.torch_runner import Runner
from envs.robot import get_default_robot_cfg

def _set_by_path(d: dict, path: list[str], value):
    cur = d
    for key in path[:-1]:
        if key not in cur or not isinstance(cur[key], dict):
            cur[key] = {}
        cur = cur[key]
    cur[path[-1]] = value


def _normalize_object_cfg_paths(env_kwargs: dict) -> None:
    try:
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    except Exception:
        return
    for _cfg in env_kwargs.get("object_cfgs", {}).values():
        for key in ("urdf_path", "top_mesh_fname", "bottom_mesh_fname"):
            val = _cfg.get(key)
            if not isinstance(val, str) or not val or not os.path.isabs(val):
                continue
            if os.path.exists(val):
                continue
            if "dex_sim2real" in val:
                rest = val.split("dex_sim2real", 1)[-1].lstrip(os.sep).lstrip("/")
                candidate = os.path.join(repo_root, rest)
                if os.path.exists(candidate):
                    _cfg[key] = candidate
                    continue
            if key in ("top_mesh_fname", "bottom_mesh_fname"):
                part = "top" if "top" in key else "bottom"
                val = _cfg.get(key, "")
                dirs_to_try = [os.path.dirname(val)]
                if "dex_sim2real" in val:
                    rest = val.split("dex_sim2real", 1)[-1].lstrip(os.sep).lstrip("/")
                    dirs_to_try.append(os.path.join(repo_root, os.path.dirname(rest)))
                for dirname in dirs_to_try:
                    if dirname and os.path.isdir(dirname):
                        for ext in ("stl", "obj"):
                            cand = os.path.join(dirname, f"{part}_watertight_tiny.{ext}")
                            if os.path.exists(cand):
                                _cfg[key] = cand
                                break
                        if _cfg.get(key) != val:
                            break


def _deep_update(dst: dict, src: dict) -> dict:
    """Update nested dict, supporting dotted keys like 'a..b..c': val.

    - If key contains "..", split and set by path.
    - If value is a dict and dst has a dict at that key, recurse.
    - Otherwise assign.
    """
    for k, v in (src or {}).items():
        if isinstance(k, str) and ".." in k:
            _set_by_path(dst, k.split(".."), v)
            continue
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = v
    return dst


def _ensure_rand_cfg_for_override(env_kwargs: dict) -> None:
    """Ensure env_kwargs has a top-level rand_cfg that is the dict we want to mutate.

    When loading from checkpoint, rand_cfg may only live under curriculum_cfg. BaseEnv
    is passed kwargs and uses env_kwargs['rand_cfg']; if that is missing or a new empty
    dict created by _set_by_path, overrides would not affect the env. So we point
    env_kwargs['rand_cfg'] at curriculum_cfg['rand_cfg'] when appropriate.
    """
    if env_kwargs.get("rand_cfg") is not None and isinstance(env_kwargs["rand_cfg"], dict):
        return
    curr = env_kwargs.get("curriculum_cfg")
    if isinstance(curr, dict) and isinstance(curr.get("rand_cfg"), dict):
        env_kwargs["rand_cfg"] = curr["rand_cfg"]
    elif env_kwargs.get("rand_cfg") is None:
        env_kwargs["rand_cfg"] = {}
    

def setup_eval_vec_env(env_kwargs: dict, 
        with_arm: bool, 
        num_envs: int = 1, 
        n_rendered_envs: int = 1, 
        remove_object: bool = False,
        override_env_params: dict | None = None,
        save_env_cfg_path: str | None = None):
    assert with_arm is True, "setup_eval_env is currently only supported for with_arm=True environments; \
        need to integrate setup_base_eval_env() for with_arm=False environments"
    if type(env_kwargs['demo_data']) == list:
        env_kwargs['env_cfg']['episode_length'] = env_kwargs['demo_data'][0]['obj_pos'].shape[0]
    else:
        env_kwargs['env_cfg']['episode_length'] = env_kwargs['demo_data']['obj_pos'].shape[0] #TODO: make this cleaner
    if remove_object:
        if type(env_kwargs['demo_data']) == list:
            for i in range(len(env_kwargs['demo_data'])):
                env_kwargs['demo_data'][i]['obj_pos'][:, :, 1] = env_kwargs['demo_data'][i]['obj_pos'][:, :, 1] - 1.0
        else:
            env_kwargs['demo_data']['obj_pos'][:, :, 1] = env_kwargs['demo_data']['obj_pos'][:, :, 1] - 1.0

        for _cfg in env_kwargs['object_cfgs'].values():
            pos = list(_cfg.get('base_init_pos', [0.0, 0.0, 0.0]))
            pos[1] = pos[1] - 1.0
            _cfg['base_init_pos'] = pos

    #===================Override env_kwargs with override_env_params if specified=====================
    if isinstance(override_env_params, dict) and len(override_env_params) > 0:
        # If override sets curriculum_cfg to null but training used action-residual curriculum,
        # do not clear curriculum_cfg so that obs_dim stays the same as the checkpoint (avoids
        # "size mismatch for a2c_network.actor_mlp.0.weight" when loading the policy).
        override = override_env_params
        if override.get("curriculum_cfg") is None:
            orig_curr = env_kwargs.get("curriculum_cfg")
            if (
                orig_curr
                and isinstance(orig_curr, dict)
                and orig_curr.get("use_action_residual_curriculum")
            ):
                override = {k: v for k, v in override.items() if k != "curriculum_cfg"}
        # Ensure top-level rand_cfg exists and is the same dict the curriculum uses, so that
        # rand_cfg..* overrides update the dict that BaseEnv and RandomizationModule actually use.
        _ensure_rand_cfg_for_override(env_kwargs)
        env_kwargs = _deep_update(env_kwargs, override)

    env_kwargs['env_cfg']['backend'] = 'genesis'
    #===================Always have the following for eval environments=====================
    if n_rendered_envs is not None:
        env_kwargs['env_cfg']['scene_kwargs']['n_rendered_envs'] = n_rendered_envs
    env_kwargs['env_cfg']['num_envs'] = num_envs
    env_kwargs['env_cfg']['is_eval'] = True
    env_kwargs['env_cfg']['early_reset_threshold'] = 0.0
    env_kwargs['env_cfg']['n_envs_per_row'] = num_envs
    #=================Save env_cfg if specified=============================================
    if save_env_cfg_path is not None:
        save_dir = os.path.dirname(save_env_cfg_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        with open(save_env_cfg_path, 'wb') as f:
            pickle.dump(env_kwargs, f)
        print(f"Saved env_cfg to: {save_env_cfg_path}")
    env = BaseEnv(**env_kwargs)
    vec_env = RlGamesVecEnvWrapper(env)
    vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kwargs: RlGamesGpuEnv(config_name, num_actors, **kwargs))
    env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kwargs: vec_env})
    return vec_env

def setup_eval_agent_from_checkpoint(checkpoint_path: str, num_envs: int):
    ckpt_dir = os.path.dirname(os.path.dirname(checkpoint_path))
    agent_yaml_path = os.path.join(ckpt_dir, 'params', 'agent.yaml')
    assert os.path.exists(agent_yaml_path)
    with open(agent_yaml_path, 'r') as f:
        agent_yaml = yaml.safe_load(f)
    replace_project_root_in_cfg(agent_yaml)
    agent_cfg = copy.deepcopy(agent_yaml)
    config_dict = agent_cfg["params"]["config"]
    config_dict["num_actors"] = num_envs
    config_dict["minibatch_size"] = int(num_envs * 8)
    config_dict["mini_epochs"] = max(1, int(num_envs / 4096 * 5))
    runner = Runner()
    runner.load(agent_cfg)
    agent = runner.create_player()
    agent.restore(checkpoint_path)
    return agent

def setup_no_ref_eval_wrapped_env(
    env_yaml,
    init_gs=False,
    episode_length=73,
    num_envs=1,
    n_rendered_envs=None,
    override_env_params: dict | None = None,
    object_urdf_path: str | None = None,
    object_offset_pos: list | None = None,
    object_init_pos: list | None = None,
    object_init_quat: list | None = None,
):
    """Setup RL agent from configuration."""
    with open(env_yaml, 'r') as f:
        env_kwargs = yaml.safe_load(f)
    replace_project_root_in_cfg(env_kwargs)
    for side in ['left', 'right']:
        rcfg = env_kwargs['robot_cfgs'][side]
        base_name = rcfg.get('name', f'xhand_{side}').rsplit('_', 1)[:-1]
        base_name = '_'.join(base_name) # Infer base hand name from cfg name (e.g., 'xhand_left' -> 'xhand' or 'tesollo_hand_left' -> 'tesollo_hand')
        robot_cfg = get_default_robot_cfg(name=base_name, side=side, with_arm=env_kwargs['robot_cfgs'][side]['with_arm'])
        robot_cfg.update(env_kwargs['robot_cfgs'][side])
        env_kwargs['robot_cfgs'][side] = robot_cfg
    if isinstance(override_env_params, dict) and len(override_env_params) > 0:
        env_kwargs = _deep_update(env_kwargs, override_env_params)

    _normalize_object_cfg_paths(env_kwargs)

    # Optional object URDF override (useful for sim2real / scaled assets).
    if object_urdf_path is not None:
        assert os.path.exists(object_urdf_path), f"object_urdf_path={object_urdf_path} does not exist"
        obj_dir = os.path.dirname(object_urdf_path)
        for _cfg in env_kwargs.get('object_cfgs', {}).values():
            # `ArticulatedObject` understands this flag and will load from it.
            _cfg['override_asset_path'] = object_urdf_path
            _cfg['urdf_path'] = object_urdf_path

            # Best-effort update of top/bottom mesh paths (used for vertex sampling).
            for part in ['bottom', 'top']:
                for ext in ['stl', 'obj']:
                    cand = os.path.join(obj_dir, f"{part}_watertight_tiny.{ext}")
                    if os.path.exists(cand):
                        _cfg[f"{part}_mesh_fname"] = cand
                        break
    
    # Add object offset_pos if specified (for shifted trajectories)
    if object_offset_pos is not None:
        import torch
        for _cfg in env_kwargs.get('object_cfgs', {}).values():
            _cfg['offset_pos'] = torch.tensor(object_offset_pos, dtype=torch.float32)
    
    if object_init_pos is not None:
        for _cfg in env_kwargs.get('object_cfgs', {}).values():
            _cfg['base_init_pos'] = object_init_pos

    if object_init_quat is not None:
        for _cfg in env_kwargs.get('object_cfgs', {}).values():
            _cfg['base_init_quat'] = object_init_quat

    env_kwargs['env_cfg']['backend'] = 'genesis'
    env_kwargs['env_cfg']['num_envs'] = num_envs
    env_kwargs['env_cfg']['episode_length'] = episode_length
    env_kwargs['env_cfg']['n_envs_per_row'] = num_envs
    if n_rendered_envs is not None:
        env_kwargs['env_cfg']['scene_kwargs']['n_rendered_envs'] = n_rendered_envs
    env = BaseEnv(**env_kwargs)
    env_wrapped = RlGamesVecEnvWrapper(env)
    vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kwargs: RlGamesGpuEnv(config_name, num_actors, **kwargs))
    env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kwargs: env_wrapped})
    return env_wrapped