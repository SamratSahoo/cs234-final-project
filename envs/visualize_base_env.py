import argparse
import os
import sys

# Add project root to path so that `from envs.xxx` works when run as script
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import torch
import imageio.v2 as imageio
from PIL import Image
from envs.utils.env_utils import setup_no_ref_eval_wrapped_env

home = os.path.expanduser("~")

# Set Taichi kernel cache directory to avoid using potentially corrupted cached kernels
# This must be set before Genesis (which uses gstaichi/Taichi) is initialized
import tempfile
if 'TI_OFFLINE_CACHE_FILE_PATH' not in os.environ:
    # Create a fresh cache directory for this run to avoid PTX compilation errors
    # taichi_cache_dir = tempfile.mkdtemp(prefix='taichi_cache_')
    taichi_cache_dir = '/tmp/user/25146/taichi_cache_y0esm4xs'
    os.environ['TI_OFFLINE_CACHE_FILE_PATH'] = taichi_cache_dir
    os.environ['TI_OFFLINE_CACHE'] = '1'  # Enable offline cache
    print(f"Setting Taichi cache directory to: {taichi_cache_dir}")

# Optionally set Genesis cache directory as well
if 'GS_CACHE_FILE_PATH' not in os.environ:
    # genesis_cache_dir = tempfile.mkdtemp(prefix='genesis_cache_')
    genesis_cache_dir = '/tmp/user/25146/genesis_cache_lgki_aml'
    os.environ['GS_CACHE_FILE_PATH'] = genesis_cache_dir
    print(f"Setting Genesis cache directory to: {genesis_cache_dir}")



INIT_QPOS_RIGHT = [-0.3, 0, 0.1, -2.3, -1.7, 1.7, 0.7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
INIT_QPOS_LEFT = [0.3, 0.3, 0.4, -1.8, 2, 2.2, -0.7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

script_path = os.path.abspath(sys.argv[0])
parent_dir = os.path.dirname(os.path.dirname(script_path))

parser = argparse.ArgumentParser()
parser.add_argument(
    "--env_yaml",
    type=str,
    default=os.path.join(parent_dir, "config", "objects", "waffleiron", "eval_tesollo_absolute.yaml"),
)
parser.add_argument("--episode_length", type=int, default=118, help="Episode length for visualization.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of envs (use 1 for visualization).")
args = parser.parse_args()


def get_env():
    """Create a no-reference eval wrapped env via env_utils."""
    env_wrapped = setup_no_ref_eval_wrapped_env(
        env_yaml=args.env_yaml,
        init_gs=True,
        episode_length=args.episode_length,
        num_envs=args.num_envs,
        n_rendered_envs=1,
    )
    return env_wrapped


def _get_rgb_frame(env):
    """Get RGB from floating camera if present, else first available camera."""
    obs = env.get_current_visual_obs()
    if "floating" in obs:
        return obs["floating"]["rgb"]
    return next(iter(obs.values()))["rgb"]


def generate_image(image_path="env_visualization.jpg"):
    env_wrapped = get_env()
    env = env_wrapped.unwrapped
    env_wrapped.reset()
    rgb = _get_rgb_frame(env)
    im = Image.fromarray(rgb)
    im.save(image_path)
    env_wrapped.close()


def generate_video(video_path=""):
    env_wrapped = get_env()
    env = env_wrapped.unwrapped
    env_wrapped.reset()

    zero_action = torch.tensor(
        np.concatenate([INIT_QPOS_LEFT, INIT_QPOS_RIGHT])[None, :],
        dtype=torch.float32,
        device=env.device,
    )
    frames = [_get_rgb_frame(env)]
    for _ in range(env.max_episode_length - 1):
        obs, _, _, _,  = env_wrapped.step(zero_action)
        frames.append(_get_rgb_frame(env))

    frames = [
        np.uint8(np.clip(frame * 255, 0, 255)) if frame.dtype != np.uint8 else frame
        for frame in frames
    ]
    imageio.mimwrite(video_path, frames, fps=30, quality=8)
    print(f"✅ Video saved to {video_path}")
    env_wrapped.close()

if __name__ == "__main__":
    generate_video("env_video.mp4")