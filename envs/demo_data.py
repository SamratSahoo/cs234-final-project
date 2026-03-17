import os 
import sys 
import torch  
import numpy as np 
from envs.utils.asset_utils import get_asset_path
from envs.constants import EnvConstants


def get_first_obj_pos_from_reference(data_fname: str):
    """Extract the first object position from a reference/demo file.
    
    Used to set base_init_pos from demonstration data so training uses the same
    object placement as the reference trajectory. Returns None if the file
    cannot be loaded or does not contain obj_pos.
    
    Returns:
        tuple[float, float, float] | None: (x, y, z) or None
    """
    try:
        loaded = np.load(data_fname, allow_pickle=True).item()
        demo = loaded.get("demo_data") or loaded
        demo = demo.get("demo_data") if isinstance(demo, dict) and "demo_data" in demo else demo
        obj_pos = demo.get("obj_pos")
        if obj_pos is None:
            return None
        arr = np.asarray(obj_pos)
        if arr.ndim == 2:
            # (T, 3)
            pos = arr[0]
        elif arr.ndim == 3:
            # (T, N, 3)
            pos = arr[0, 0]
        else:
            return None
        return tuple(float(x) for x in pos[:3])
    except Exception:
        return None


def get_demo_data(
    data_fname, 
    frame_start=10, 
    frame_end=30,
    loading_arctic_processed=False,
    use_frame_start=False,
    obj_default_pos=None,
    x_offset=0,
    override_offsets=None
):  
    obj_default_pos = obj_default_pos if obj_default_pos is not None else EnvConstants.OBJ_DEFAULT_POS
    # obj_default_pos = EnvConstants.OBJ_DEFAULT_POS
    loaded_data = np.load(data_fname, allow_pickle=True).item()
    if loading_arctic_processed:
        #TODO remove file name as arg, just pass the file for cleanup
        loaded_data['world_coord'].update(loaded_data['params'])
        loaded_data = loaded_data['world_coord']
        loaded_data['obj_pos'] = loaded_data['obj_trans']
    else:
        loaded_data = loaded_data['demo_data'] if 'demo_data' in loaded_data else loaded_data
    loaded_data = loaded_data['demo_data'] if 'demo_data' in loaded_data else loaded_data
    
    # Calculate z-offset to adjust obj_pos z values
    if use_frame_start:
        if override_offsets is None:
            z_offset = obj_default_pos[2] - loaded_data["obj_pos"][frame_start][2]
            y_offset = obj_default_pos[1] - loaded_data["obj_pos"][frame_start][1]
            x_offset += obj_default_pos[0] - loaded_data["obj_pos"][frame_start][0]
        else:
            z_offset = override_offsets[2]
            y_offset = override_offsets[1]
            x_offset = override_offsets[0]
        
        obj_pos = loaded_data["obj_pos"][frame_start:frame_end].copy()
        obj_pos[:, 2] += z_offset
        obj_pos[:, 1] += y_offset
        obj_pos[:, 0] += x_offset
    else:
        if override_offsets is None:
            z_offset = obj_default_pos[2] - loaded_data["obj_pos"][0][0][2]
            y_offset = obj_default_pos[1] - loaded_data["obj_pos"][0][0][1]
            x_offset += obj_default_pos[0] - loaded_data["obj_pos"][0][0][0]
        else:
            z_offset = override_offsets[2]
            y_offset = override_offsets[1]
            x_offset = override_offsets[0]
            
        obj_pos = loaded_data["obj_pos"][frame_start:frame_end].copy()
        obj_pos[:, :, 2] += z_offset
        obj_pos[:, :, 1] += y_offset
        obj_pos[:, :, 0] += x_offset
    
    # print(z_offset)
    # exit()
    demo_data = {
        "obj_pos": obj_pos, 
        "obj_quat": loaded_data["obj_quat"][frame_start:frame_end],
        "obj_arti": loaded_data["obj_arti"][frame_start:frame_end], 
    }
    # If raw contacts are present, elevate them by the same z-offset
    if use_frame_start:
        for side in ['left', 'right']:
            key_contacts = f"contacts.{side}"
            key_valids = f"valid_contacts.{side}"
            if key_contacts in loaded_data:
                contacts = loaded_data[key_contacts][frame_start:frame_end].copy()
                contacts[:, :, 2] += z_offset
                contacts[:, :, 1] += y_offset
                contacts[:, :, 0] += x_offset
                demo_data[key_contacts] = contacts
            if key_valids in loaded_data:
                demo_data[key_valids] = loaded_data[key_valids][frame_start:frame_end]
    if any("contact_links" in k for k in loaded_data.keys()):
        demo_data.update({
            "contact_links_left": loaded_data["contact_links_left"][frame_start:frame_end],
            "contact_links_right": loaded_data["contact_links_right"][frame_start:frame_end],
        })
    if any("contact_links_valid" in k for k in loaded_data.keys()):
        demo_data.update({
            "contact_links_valid_left": loaded_data["contact_links_valid_left"][frame_start:frame_end],
            "contact_links_valid_right": loaded_data["contact_links_valid_right"][frame_start:frame_end],
        })
    if any("collision_link_names" in k for k in loaded_data.keys()):
        for side in ['left', 'right']:
            demo_data.update({side: {key: loaded_data[side][key] for key in ["collision_link_names", "collision_link_local_idxs"]}})
    return demo_data
    
def get_joint_init_limits(joint_pos_dict):
    limits = dict()
    default_qpos = dict()
    default_margin = 0.15
    for k, v in joint_pos_dict.items():        
        margin = default_margin
        if 'tx' in k or 'ty' in k or 'tz' in k:
            margin = 0.2 # 20 cm
        if 'roll' in k or 'pitch' in k or 'yaw' in k:
            # print(f"Using 30 degrees margin for {k}")
            margin = 0.5 # 30 degrees
        limits[k] = (min(v) - margin, max(v) + margin)
        default_qpos[k] = v[0] 
    return limits, default_qpos
 
def load_genesis_retarget_data(
    data_fname,
    frame_start=0,
    frame_end=100
):
    """ data saved from new retargeting code """
    if data_fname.endswith(".npy"):
        data = np.load(data_fname, allow_pickle=True).item()
    else:
        data = torch.load(data_fname)

    retarget_loaded = data["retarget_data"] 
    retarget_data = dict()
    for side in ['left', 'right']:
        loaded = retarget_loaded[side]
        residual_qpos = loaded["joint_qpos"]
        sliced_qpos = {k: v[frame_start:frame_end] for k, v in residual_qpos.items()}
        
        qpos_targets = None 
        if 'joint_targets' in loaded:
            print("Using joint_targets")
            qpos_targets = loaded["joint_targets"]
            qpos_targets = {k: v[frame_start:frame_end] for k, v in qpos_targets.items()}
        limits, init_pos = get_joint_init_limits(sliced_qpos) # this is a dict 
        kpt_pos = loaded["kpt_pos"]
        kpt_info = dict(
            kpt_pos=kpt_pos[frame_start:frame_end],
            kpt_names=loaded["kpt_names"],
        )
        wrist_pose = loaded[f"wrist_pose"]
        wrist_pose = wrist_pose[frame_start:frame_end]
        num_frames = wrist_pose.shape[0]
        retarget_data[side] = dict(
            init_qpos=init_pos, 
            limits=limits, 
            residual_qpos=sliced_qpos,
            qpos_targets=qpos_targets,
            num_frames=num_frames,
            kpts_data=kpt_info,
            wrist_pose=wrist_pose, # need this for contact frame reward
            ) 
    return retarget_data 
