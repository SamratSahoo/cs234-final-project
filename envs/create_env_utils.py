import yaml
from omegaconf import OmegaConf
import os
import numpy as np
from rl_games.common import env_configurations, vecenv

from envs.utils.asset_utils import get_rl_config_path
from rl.rl_games_wrapper import RlGamesVecEnvWrapper, RlGamesGpuEnv

def get_agent_cfg(agent_cfg_path=None, update_kwargs=None):
    path = agent_cfg_path if agent_cfg_path is not None else get_rl_config_path("rl_games_ppo_cfg")
    cfg = load_yaml_cfg(path)
    if update_kwargs:
        def set_deep(d, dotted_key, value):
            parts = dotted_key.split('.')
            cur = d
            for i, p in enumerate(parts):
                is_last = (i == len(parts) - 1)
                if is_last:
                    cur[p] = value
                else:
                    if p not in cur or not isinstance(cur[p], dict):
                        cur[p] = {}
                    cur = cur[p]
        for k, v in update_kwargs.items():
            set_deep(cfg, k, v)
    return cfg

def register_vectorized_env(env):
    env = RlGamesVecEnvWrapper(env, use_sil=False)
    # register the environment to rl-games registry
    # note: in agents configuration: environment name must be "rlgpu"
    vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kwargs: RlGamesGpuEnv(config_name, num_actors, **kwargs))
    env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kwargs: env})
    return env