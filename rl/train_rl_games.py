import os
import sys

os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["NVIDIA_DRIVER_CAPABILITIES"] = "all"
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ["WANDB_DISABLE_GIT"] = "true"
os.environ["WANDB_DISABLE_CODE"] = "true"

# Add project root to path so that `from envs.xxx` works when run as script
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
    
import torch  
import wandb 
import pickle
import argparse
import numpy as np
import time
from omegaconf import OmegaConf
from pathlib import Path

import tempfile
if 'TI_OFFLINE_CACHE_FILE_PATH' not in os.environ:
    # Create a fresh cache directory for this run to avoid PTX compilation errors
    taichi_cache_dir = tempfile.mkdtemp(prefix='taichi_cache_')
    os.environ['TI_OFFLINE_CACHE_FILE_PATH'] = taichi_cache_dir
    os.environ['TI_OFFLINE_CACHE'] = '1'  # Enable offline cache
    print(f"Setting Taichi cache directory to: {taichi_cache_dir}")

# Optionally set Genesis cache directory as well
if 'GS_CACHE_FILE_PATH' not in os.environ:
    genesis_cache_dir = tempfile.mkdtemp(prefix='genesis_cache_')
    os.environ['GS_CACHE_FILE_PATH'] = genesis_cache_dir
    print(f"Setting Genesis cache directory to: {genesis_cache_dir}")


from rl_games.common.algo_observer import IsaacAlgoObserver
from rl_games.torch_runner import Runner 

from envs.base_env import BaseEnv, get_env_cfg
from envs.object import get_arctic_object_cfg
from envs.robot import get_default_robot_cfg
from envs.demo_data import get_demo_data, load_genesis_retarget_data, get_first_obj_pos_from_reference 
from rl.utils import parse_clip_string, determine_experiment_name, get_final_kwargs, load_yaml_cfg, get_agent_cfg, dump_yaml
from envs.create_env_utils import register_vectorized_env

import sys

print("Available GPUs:", torch.cuda.device_count())
print("Slurm Nodes:", os.environ.get('SLURM_NNODES', -1))
local_rank = int(os.environ.get("LOCAL_RANK", "0"))
world_size = int(os.environ.get("WORLD_SIZE", "1"))
global_rank = int(os.environ.get("RANK", "0"))
DEVICE = f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu'

script_path = os.path.abspath(sys.argv[0])
root_dir = os.path.dirname(os.path.dirname(script_path))


def _resolve_reference_npys_for_asset(
    asset_path: str,
    template_paths: str | list[str] | None,
    clip_start: int,
    clip_end: int,
) -> list[str]:
    asset_dir = os.path.dirname(asset_path)
    reference_dir = f"{asset_dir}/reference_data"
    if not os.path.isdir(reference_dir):
        return []
    all_files = os.listdir(reference_dir)
    references = []
    for f in all_files:
        if 'action' in f or "mp4" in f:
            continue

        references.append(f"{reference_dir}/{f}")

    return references


def run_training(experiment_name, scale, asset_path, env_kwargs, env_save_kwargs, method_run_cfg, exp_cfg, log_root_path, obj_name, start, end, subject_name, use_clip, args):
    os.environ["WANDB_DIR"] = os.path.join(log_root_path, experiment_name, "wandb")
    os.makedirs(os.environ["WANDB_DIR"], exist_ok=True)

    env_kwargs_copy = env_kwargs.copy()
    env_save_kwargs_copy = env_save_kwargs.copy()

    env_kwargs_copy['obj_scale'] = scale
    env_save_kwargs_copy['obj_scale'] = scale

    env_kwargs_copy['object_cfgs']['box']['override_asset_path'] = asset_path
    env_save_kwargs_copy['object_cfgs']['box']['override_asset_path'] = asset_path

    demo_fname = exp_cfg.get('demo_data')
    retarget_fname = exp_cfg.get('retarget_data')

    # Use demonstration's first position when reference data exists; otherwise fall back to default.
    asset_init_pos = get_first_obj_pos_from_reference(demo_fname)
    env_kwargs_copy['object_cfgs']['box']['base_init_pos'] = list(asset_init_pos)
    env_save_kwargs_copy['object_cfgs']['box']['base_init_pos'] = list(asset_init_pos)

    frame_start, frame_end = (0, None) if not exp_cfg.get('splice_data') else (start, end)
        
    if exp_cfg.get('demo_data'):
        env_kwargs_copy['demo_data'] = get_demo_data(
                data_fname=demo_fname,
                frame_start=frame_start,
                frame_end=frame_end,
                obj_default_pos=asset_init_pos,
                x_offset=0,
                override_offsets=exp_cfg.get('override_demo_data_offset', None)
            )
        
    if exp_cfg.get('retarget_data'):
        env_kwargs_copy['retarget_data'] = load_genesis_retarget_data(
            data_fname=retarget_fname,
            frame_start=frame_start,
            frame_end=frame_end
        )

    env = BaseEnv(
        **env_kwargs_copy
    )
    def dump_geom_kind(scene):
        for ent in scene.entities:
            for link in ent.links:
                kinds = []
                for g in link.geoms:
                    t = getattr(g, "type", None)
                    kinds.append(str(t) if t is not None else type(g).__name__)
                print(f"{link.name}: {kinds}")
    def print_sdf_presence(env):
        rs = env.rigid_solver
        possible = [getattr(rs, a, None) for a in ("sdf", "_sdf", "_solver")]
        for p in possible:
            if p is None:
                continue
            sdf_info = getattr(p, "_sdf_info", None)
            if sdf_info is not None:
                # best-effort counters; names vary by version
                n_cells = getattr(sdf_info, "n_cells_total", None) or getattr(sdf_info, "n_cells", None)
                print("SDF present. Total cells:", int(n_cells) if n_cells is not None else "(unknown)")
                return
        print("No SDF grids detected (likely all convex).")
    dump_geom_kind(env.scene)
    print_sdf_presence(env)

    ######################Create agent################################
    action_mode, num_envs = get_action_mode(method_run_cfg), method_run_cfg['env_cfg']['num_envs']
    agent_cfg = get_agent_cfg(exp_cfg['agent_yaml'], update_kwargs={
        "params.config.full_experiment_name": experiment_name,
        "params.config.train_dir": log_root_path,
        "params.config.name": exp_cfg['robot'],
        "params.seed": exp_cfg['seed'],
        "params.config.num_actors": num_envs,
        "params.config.minibatch_size": int(num_envs * 8),
        "params.config.mini_epochs": max(1, int(num_envs / 4096 * 5)), # 5 epochs per 4096 samples
        "params.config.horizon_length": int(exp_cfg['horizon'] // (int(os.environ.get('SLURM_NNODES', 1)) * torch.cuda.device_count())) if args.multi_gpu else exp_cfg['horizon'],
        "params.config.learning_rate": exp_cfg['learning_rate'],
        "params.config.bc_target_is_zero": action_mode == "residual",
        "params.config.max_epochs": int(exp_cfg['max_epochs']),
        "params.config.warmup_epochs": int(exp_cfg['warmup_epochs']),
        "params.config.save_frequency": int(method_run_cfg['env_cfg']['save_freq']),
        "params.config.bc_coef": exp_cfg['bc_coef'],
        "params.config.multi_gpu": args.multi_gpu
    })
    print(agent_cfg['params']['config']['bc_loss_on_actor'])
    if exp_cfg['checkpoint'] is not None:
        assert os.path.exists(exp_cfg['checkpoint']), f"Checkpoint file not found: {exp_cfg['checkpoint']}"

    ######################Create vectorized environment################################
    register_vectorized_env(env)

    ######################Wandb logging and saving configs################################
    wandb_cfg = {}
    wandb_cfg['agent_cfg'] = agent_cfg.copy()
    wandb_cfg['env_kwargs'] = env_save_kwargs_copy
    # also save args
    wandb_cfg['clip'] = f"{obj_name}{start}-{end}-{subject_name}-u{use_clip}"
    wandb_cfg['hand'] = exp_cfg['robot']

    global_rank = int(os.environ.get("RANK", "0"))
    if global_rank == 0 or not args.multi_gpu:
        wandb_settings = wandb.Settings(
            start_method="thread",
            disable_git=True,
            save_code=False
        )
        run = wandb.init(
            entity = exp_cfg['wandb_entity'],
            project=exp_cfg['wandb_project'],
            config=wandb_cfg,
            monitor_gym=True,
            save_code=True,
            name=experiment_name,
            settings=wandb_settings,
            reinit=True,
        )
        run_name = run.name
        run_id = run.id
        env_save_kwargs_copy['wandb'] = dict(
            run_name=run_name,
            run_id=run_id,
        )
        dump_yaml(os.path.join(log_root_path, experiment_name, "params", "env.yaml"), env_save_kwargs_copy)
        dump_yaml(os.path.join(log_root_path, experiment_name, "params", "agent.yaml"), agent_cfg)
        pickle.dump(env_kwargs_copy, open(os.path.join(log_root_path, experiment_name, "params", "env.pkl"), "wb"))

    ######################Train the agent################################
    runner = Runner(IsaacAlgoObserver())
    runner.load(agent_cfg)
    runner.reset()
    runner_args = {"train": True, "play": False, "sigma": None} # train the agent
    if exp_cfg['checkpoint'] is not None:
        runner_args["checkpoint"] = os.path.abspath(exp_cfg['checkpoint'])
    
    try:
        runner.run(runner_args)
    except Exception as e:
        print(f"[ERROR] Training failed with exception: {e}", flush=True)
        import traceback
        traceback.print_exc()
    finally:
        if global_rank == 0 or not args.multi_gpu:
            try:
                wandb.finish()
            except Exception:
                pass


def get_all_env_cfg(method_run_cfg, exp_cfg, device):    
    retarget_data, demo_data = dict(), dict()
    obj_name, start, end, _, _ = parse_clip_string(exp_cfg['clip'])
    start, end = (0,  None) if not exp_cfg['splice_data'] else (start, end)
    if exp_cfg['retarget_data']: 
        if type(exp_cfg.get('retarget_data')) == list:
            retarget_data = []
            for retarget in exp_cfg.get('retarget_data'):
                retarget_i = load_genesis_retarget_data(
                    data_fname=retarget,
                    frame_start=start,
                    frame_end=end,
            )
                retarget_data.append(retarget_i)

        else:
            retarget_data = load_genesis_retarget_data(
                data_fname=exp_cfg['retarget_data'],
                frame_start=start,
                frame_end=end,
            )
    scene_kwargs = method_run_cfg['env_cfg']['scene_kwargs']
    env_cfg_default = get_env_cfg(use_visualizer=scene_kwargs['use_visualizer'], show_viewer=scene_kwargs['show_viewer'], show_fps=scene_kwargs['show_fps'])
    robot_cfgs_default = {
        'left': get_default_robot_cfg(name=exp_cfg['robot'], side='left', with_arm=method_run_cfg['robot_cfgs']['left']['with_arm']),
        'right': get_default_robot_cfg(name=exp_cfg['robot'], side='right', with_arm=method_run_cfg['robot_cfgs']['right']['with_arm'])
    }
    object_cfgs_default = {'box': get_arctic_object_cfg(name=obj_name, 
        convexify=method_run_cfg['object_cfgs']['box']['convexify'], 
        texture_mesh=method_run_cfg['object_cfgs']['box']['texture_object'])}

    # Final merged kwargs
    env_cfg = get_final_kwargs(env_cfg_default, method_run_cfg.get('env_cfg'))
    robot_cfgs = {side: get_final_kwargs(robot_cfgs_default[side], method_run_cfg.get('robot_cfgs', {}).get(side, {})) for side in ['left','right']}
    object_cfgs = get_final_kwargs(object_cfgs_default, method_run_cfg.get('object_cfgs'))
    env_kwargs = {
        'env_cfg': env_cfg,
        'robot_cfgs': robot_cfgs,
        'object_cfgs': object_cfgs,
        'reward_cfg': method_run_cfg['reward_cfg'],
        'demo_data': demo_data,
        'retarget_data': retarget_data,
        'device': device,
        'visualize_contact': method_run_cfg['visualize_contact'],
        'rand_cfg': method_run_cfg['rand_cfg'],
        'curriculum_cfg': method_run_cfg['curriculum_cfg'],
        'group_collisions': method_run_cfg['group_collisions'],
        'collision_cfg': method_run_cfg['collision_cfg'] if 'collision_cfg' in method_run_cfg else None,
    }
    return env_kwargs

def get_action_mode(method_run_cfg):
    return [method_run_cfg['robot_cfgs'][k]['action_mode'] for k in method_run_cfg['robot_cfgs'].keys()][0]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to the config file')
    parser.add_argument('--multi_gpu', action='store_true', default=False)

    # parser.add_argument('--exp_cfg', default=os.path.join(os.path.dirname(__file__), 'configs', 'experiment.yaml'), type=str, required=False, help='Path to the exp config file')
    args, overrides = parser.parse_known_args()  # <-- capture extra "key=val" args
    ######################Load yaml configs################################
    main_cfg = OmegaConf.create(load_yaml_cfg(args.config))
    method_run_cfg = OmegaConf.create(main_cfg['curriculum_cfg'])
    exp_cfg = OmegaConf.create(main_cfg['experiment_cfg'])
    
    if overrides:
        cli = OmegaConf.from_dotlist([o.lstrip('+') for o in overrides])  # allow +key=val style too
        method_run_cfg = OmegaConf.merge(method_run_cfg, cli)
        exp_cfg        = OmegaConf.merge(exp_cfg, cli) 
    method_run_cfg = OmegaConf.to_container(method_run_cfg, resolve=True)
    exp_cfg = OmegaConf.to_container(exp_cfg, resolve=True)

    ######################Logging logic################################
    timestamp = int(time.time())
    torch.set_printoptions(sci_mode=False, precision=3)
    np.set_printoptions(suppress=True, precision=3)
    obj_name, start, end, subject_name, use_clip = parse_clip_string(exp_cfg['clip'])
    experiment_name = determine_experiment_name([method_run_cfg, exp_cfg], exp_cfg.get('keys_to_name_the_experiment'), f"_{timestamp}")
    if exp_cfg.get('override_experiment_name', None):
        experiment_name = exp_cfg['override_experiment_name']
    
    if exp_cfg.get("override_log_root_path", None) is not None:
        log_root_path = os.path.join(exp_cfg["override_log_root_path"], "logs", "rl_games", exp_cfg['robot'])
        log_root_path = os.path.abspath(log_root_path)
    else:
        log_root_path = os.path.join("logs", "rl_games", exp_cfg['robot'])
        log_root_path = os.path.abspath(log_root_path)
    # specify directory for logging runs
    # logging directory path: <train_dir>/<full_experiment_name>
    print(f"[INFO] Logging experiment in directory: {log_root_path}")

    ######################Create base simulator environment################################
    env_kwargs = get_all_env_cfg(method_run_cfg, exp_cfg, device=DEVICE)      
    if exp_cfg['override_train_kwargs'] is not None:
        env_kwargs = pickle.load(open(exp_cfg['override_train_kwargs'], "rb"))
        env_kwargs['env_cfg']['num_envs'] = method_run_cfg['env_cfg']['num_envs'] #Overwrite num_envs

    env_kwargs['env_cfg']['backend'] = 'genesis'
    env_save_kwargs = env_kwargs.copy()
    env_save_kwargs.pop('demo_data')
    env_save_kwargs.pop('retarget_data')

    # Single-policy mode: one config -> one policy (no multi-process scale/asset runs)
    if env_kwargs['object_cfgs']['box'].get('asset_paths'):
        raise ValueError(
            "Single-policy mode does not support asset_paths (multiple assets). "
            "Use override_asset_path to point to one asset."
        )

    asset_path = env_kwargs['object_cfgs']['box'].get('override_asset_path')
    scale = env_kwargs['rand_cfg'].get('override_scale', 1)

    run_training(
        experiment_name,
        scale,
        asset_path,
        env_kwargs,
        env_save_kwargs,
        method_run_cfg,
        exp_cfg,
        log_root_path,
        obj_name,
        start,
        end,
        subject_name,
        use_clip,
        args,
    )


if __name__ == "__main__":
    main()

