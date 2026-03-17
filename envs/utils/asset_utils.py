import os
from pathlib import Path
try:
    # Python 3.9+
    from importlib.resources import files
except ImportError:
    # Python < 3.9
    from importlib_resources import files

def _get_repo_assets_dir():
    """Assets dir in this repo (PROGRESS), relative to this file: envs/utils/asset_utils.py -> ../../assets."""
    this_dir = Path(__file__).resolve().parent
    repo_root = this_dir.parent.parent
    return repo_root / "assets"

def get_asset_path(asset_name):
    """
    Get the full path to an asset file.
    
    Args:
        asset_name (str): Relative path from the assets directory
                         e.g., 'inspire_hand/left.urdf'
    
    Returns:
        Path: Full path to the asset file
    """
    # Prefer local repo assets (works when porting/refactoring without dexmachina)
    local_assets = _get_repo_assets_dir()
    local_path = local_assets / asset_name
    if local_path.exists():
        return local_path
    try:
        # Fallback: dexmachina package
        assets_dir = files('dexmachina') / 'assets'
        return assets_dir / asset_name
    except Exception:
        import pkg_resources
        return Path(pkg_resources.resource_filename('dexmachina', f'assets/{asset_name}'))

def get_urdf_path(urdf_name):
    """Convenience function specifically for URDF files."""
    return get_asset_path(urdf_name)

def get_rl_config_path(cfg_name):
    # e.g. 'dexmachina/rl/configs/rl_games_ppo_cfg.yaml'
    try:
        # Modern approach (Python 3.9+)
        assets_dir = files('dexmachina') / 'rl' / 'configs'
        asset_name = f'{cfg_name}.yaml'
        return assets_dir / asset_name
    except:
        # Fallback for older Python or if importlib.resources fails
        import pkg_resources
        return Path(pkg_resources.resource_filename('dexmachina', f'rl/configs/{cfg_name}.yaml'))