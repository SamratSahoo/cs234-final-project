import yaml
from omegaconf import OmegaConf
import os
import numpy as np

from envs.utils.asset_utils import get_rl_config_path


def get_project_root():
    """Return the project root directory (parent of the directory containing rl/)."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def replace_project_root_in_cfg(cfg, project_root=None):
    """Recursively replace ${PROJECT_ROOT_DIR} with project root in all string values. Mutates cfg in place."""
    if project_root is None:
        project_root = get_project_root()
    if isinstance(cfg, dict):
        for k, v in cfg.items():
            if isinstance(v, str):
                cfg[k] = v.replace("${PROJECT_ROOT_DIR}", project_root)
            else:
                replace_project_root_in_cfg(v, project_root)
    elif isinstance(cfg, list):
        for i, v in enumerate(cfg):
            if isinstance(v, str):
                cfg[i] = v.replace("${PROJECT_ROOT_DIR}", project_root)
            else:
                replace_project_root_in_cfg(v, project_root)


def parse_clip_string(clip):
    vals = clip.split('-')
    if len(vals) == 3:
        print("Default to using subject s01 and clip 01")
        vals += ['s01', 'u01']
    assert len(vals) == 5, "Clip should be in format: obj_name-start-end-subject-clip"
    obj_name = vals[0]
    start = int(vals[1])
    end = int(vals[2])
    subject = vals[3]
    use_clip = vals[4].replace('u', '') # just 01/02
    return obj_name, start, end, subject, use_clip

def _deep_find_key(node, key):
    """Recursively search for a plain key (no dots) anywhere in nested dict/list."""
    if isinstance(node, dict):
        if key in node:
            return node[key]
        for v in node.values():
            found = _deep_find_key(v, key)
            if found is not None:
                return found
    elif isinstance(node, (list, tuple)):
        for item in node:
            found = _deep_find_key(item, key)
            if found is not None:
                return found
    return None

def determine_experiment_name(data, keys, extra_str=""):
    """Build experiment name by fetching values from dict or list of dicts.
    - If key contains dots: interpret as a dotted path (top-down).
    - Else: recursively search for the first occurrence of that key anywhere.
    """
    sources = []
    if isinstance(data, dict):
        sources = [data]
    elif isinstance(data, (list, tuple)):
        sources = [x for x in data if isinstance(x, dict)]
    else:
        sources = [vars(data)] if hasattr(data, "__dict__") else []

    parts_out = []
    for k in keys:
        v = None
        for s in sources:
            v = _deep_find_key(s, k)
            if v is not None:
                break
        if v is None:
            continue
        if isinstance(v, (list, tuple)):
            val = ",".join(str(x) for x in v)
        else:
            val = str(v)
        parts_out.append(f"{k}{val}")
    return ("_".join(parts_out) + extra_str) if parts_out or extra_str else ""

def get_final_kwargs(default_cfg, input_cfg):
    out = dict(default_cfg)
    for k, v in (input_cfg or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = get_final_kwargs(out[k], v)
        else:
            out[k] = v
    return out


def dump_yaml(filename: str, data: dict | object, sort_keys: bool = False):
    """Saves data into a YAML file safely.

    Note:
        The function creates any missing directory along the file's path.

    Args:
        filename: The path to save the file at.
        data: The data to save either a dictionary or class object.
        sort_keys: Whether to sort the keys in the output file. Defaults to False.
    """
    # check ending
    if not filename.endswith("yaml"):
        filename += ".yaml"
    # create directory
    if not os.path.exists(os.path.dirname(filename)):
        os.makedirs(os.path.dirname(filename), exist_ok=True) 
    # make all the numpy arrays into lists, recursively
    def to_list(d):
        for k, v in d.items():
            if isinstance(v, dict):
                to_list(v)
            elif isinstance(v, np.ndarray):
                d[k] = v.tolist()
    
    # save data
    with open(filename, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=sort_keys)

def load_yaml_cfg(path):
    project_root = get_project_root()
    conf = OmegaConf.load(path)
    # Extract parent folder name from config file path for CONFIG_FOLDER_NAME variable
    config_folder_name = os.path.basename(os.path.dirname(os.path.abspath(path)))
    # Merge so ${PROJECT_ROOT_DIR} and ${CONFIG_FOLDER_NAME} resolve everywhere in the config
    conf = OmegaConf.merge(OmegaConf.create({
        "PROJECT_ROOT_DIR": project_root,
        "CONFIG_FOLDER_NAME": config_folder_name
    }), conf)
    kwargs = OmegaConf.to_container(conf, resolve=True)
    return kwargs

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