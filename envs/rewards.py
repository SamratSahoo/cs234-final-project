import torch 
import numpy as np
from envs.utils.reward_utils import position_distance, rotation_distance, transform_contact

class RewardModule:
    def __init__(self, reward_cfg, reference_data, device, num_envs):
        self.cfg = reward_cfg 
        self.imi_rew_weight = reward_cfg["imi_rew_weight"]        
        self.imi_wrist_weight = reward_cfg.get("imi_wrist_weight", 0.0)
        self.task_rew_weight = reward_cfg["task_rew_weight"] 
        self.bc_rew_weight = reward_cfg.get("bc_rew_weight", 0.0)
        self.bc_wrist_weight = reward_cfg.get("bc_wrist_weight", 0.0)  
        self.bc_finger_rew_weight = reward_cfg.get("bc_finger_rew_weight", 0.0)
        self.obj_pos_beta = reward_cfg["obj_pos_beta"]
        self.obj_rot_beta = reward_cfg["obj_rot_beta"]
        self.obj_arti_beta = reward_cfg["obj_arti_beta"]
        if reward_cfg.get("objdex_baseline", False):
            print("Using the lambdas from ObjDex baseline")
            self.obj_pos_beta = 1.0
            self.obj_rot_beta = 20.0
            self.obj_arti_beta = 5.0
            self.imi_rew_weight = 0.0
            self.bc_rew_weight = 0.0
            self.task_rew_weight = 1.0
            self.contact_rew_weight = 0.0
        
        self.wrist_frame_contact = reward_cfg.get("wrist_frame_contact", False)
        self.use_retarget_contact = reward_cfg.get("use_retarget_contact", False) # if True, the loaded contact is from retargeted hands
        self.retarget_objframe = reward_cfg.get("retarget_objframe", True) # if True, the contact is in the object frame, otherwise in the wrist frame
        self.contact_rew_weight = reward_cfg.get("contact_rew_weight", 0.0)
        self.contact_beta = reward_cfg.get("contact_beta", 10.0)
        self.contact_a = reward_cfg.get("contact_a", 100.0)
        self.contact_b = reward_cfg.get("contact_b", 5.0)
        self.sigmoid_offset = torch.tensor(-1 / (1.0 + np.exp(-self.contact_b)), device=device) + 1.0
        self.contact_phase_penalty = reward_cfg.get("contact_phase_penalty", 0.0)
        self.multiply_frame_contact = reward_cfg.get("multiply_frame_contact", True) 
        self.mask_zero_contact = reward_cfg.get("mask_zero_contact", True)
        self.contact_rew_function = reward_cfg.get("contact_rew_function", "exp")
                        
        self.reference_data = reference_data
        self.num_envs = num_envs
    
    def post_init(self, n_contact_links, max_control_episode_length):
        self.previous_contact_normals_left = torch.zeros((self.num_envs, max_control_episode_length, n_contact_links, 3))
        self.previous_contact_normals_right = torch.zeros((self.num_envs, max_control_episode_length, n_contact_links, 3))

        self.current_contact_normals_left = torch.zeros((self.num_envs, max_control_episode_length, n_contact_links, 3))
        self.current_contact_normals_right = torch.zeros((self.num_envs, max_control_episode_length, n_contact_links, 3))

    def get_demo_length(self):  
        return self.reference_data.get_demo_length()
    
    def compute_task_reward(self, obj_pos, obj_quat, obj_arti, demo_pos, demo_quat, episode_length_buf):
        if obj_pos is None or obj_quat is None or obj_arti is None or self.task_rew_weight == 0.0:
            # dummy reward
            task_rew = torch.zeros(episode_length_buf.shape, device=episode_length_buf.device)
            return task_rew, dict(task_rew=task_rew)
        
        demo_arti = self.reference_data.match_demo_state("obj_arti", episode_length_buf)
        pos_dist = position_distance(obj_pos, demo_pos)
        rot_dist = rotation_distance(obj_quat, demo_quat)
        if len(obj_arti.shape) > 1:
            obj_arti = obj_arti.flatten(start_dim=0)
            
        arti_dist = (obj_arti - demo_arti)**2 / 2.0
        
        # these should all be shape (num_envs, )!!
        obj_pos_rew = torch.exp(-self.obj_pos_beta * pos_dist)  
        obj_rot_rew = torch.exp(-self.obj_rot_beta * rot_dist)
        obj_arti_rew = torch.exp(-self.obj_arti_beta * arti_dist)
        assert obj_pos_rew.shape == obj_rot_rew.shape == obj_arti_rew.shape, f"Shape mismatch: {obj_pos_rew.shape} vs {obj_rot_rew.shape} vs {obj_arti_rew.shape}"
        # if joint is closed, don't compute arti reward 
        task_rew = obj_pos_rew * obj_rot_rew * obj_arti_rew # scale is stil [0,1]
        rew_dict = dict(
            pos_dist=pos_dist,
            rot_dist=rot_dist,
            arti_dist=arti_dist,
            obj_pos_rew=obj_pos_rew,
            obj_rot_rew=obj_rot_rew,
            obj_arti_rew=obj_arti_rew,
        )
        return task_rew, rew_dict

    def compute_keypoint_dist(self, keypoint_pos, episode_length_buf, left_hand=True):
        demo_key = "kpts_left" if left_hand else "kpts_right"
        demo_kpts = self.reference_data.match_demo_state(demo_key, episode_length_buf) 
        return position_distance(keypoint_pos, demo_kpts)
    
    def compute_wrist_reward(self, wrist_pose, episode_length_buf, side='left'):
        demo_wrist = self.reference_data.match_demo_state(f"wrist_pose_{side}", episode_length_buf)
        wrist_rot_dist = rotation_distance(wrist_pose[:, 3:], demo_wrist[:, 3:])
        wrist_pos_dist = position_distance(wrist_pose[:, :3], demo_wrist[:, :3])
        rot_beta = self.cfg["imi_wrist_rot_beta"]
        pos_beta = self.cfg["imi_wrist_pos_beta"]
        wrist_rew = (torch.exp(-rot_beta * wrist_rot_dist) + torch.exp(-pos_beta * wrist_pos_dist)) / 2.0 
        return wrist_rew, wrist_pos_dist, wrist_rot_dist

    def compute_imitation_reward(
        self,
        wrist_pose_left,
        wrist_pose_right,
        kpts_left: torch.Tensor,
        kpts_right: torch.Tensor,
        episode_length_buf: torch.Tensor,
    ): 
        fingertip_dist_left = self.compute_keypoint_dist(kpts_left, episode_length_buf, left_hand=True)
        fingertip_dist_right = self.compute_keypoint_dist(kpts_right, episode_length_buf, left_hand=False)
        fingertip_dist = torch.mean( (fingertip_dist_left + fingertip_dist_right) / 2.0 , dim=-1) # (B, num_links) -> (B,)
        beta = self.cfg["imi_fingertip_beta"]
        fingertip_rew_left = torch.exp(- beta * fingertip_dist_left)
        fingertip_rew_right = torch.exp(- beta * fingertip_dist_right)
        fingertip_rew = torch.mean( (fingertip_rew_left + fingertip_rew_right) / 2.0 , dim=-1) # (B, num_links) -> (B,)
        # do a rotation + position distance for wrist pose
        wrist_rew_left, pos_dist_left, rot_dist_left = self.compute_wrist_reward(wrist_pose_left, episode_length_buf, side='left')
        wrist_rew_right, pos_dist_right, rot_dist_right = self.compute_wrist_reward(wrist_pose_right, episode_length_buf, side='right')
        wrist_rew = (wrist_rew_left + wrist_rew_right) / 2.0
        imi_rew = self.imi_wrist_weight * wrist_rew + (1.0 - self.imi_wrist_weight) * fingertip_rew
        wrist_dist = (pos_dist_left + pos_dist_right) / 2.0 # (B, num_links) -> (B,)
        keypoint_dist = self.imi_wrist_weight * wrist_dist + (1.0 - self.imi_wrist_weight) * fingertip_dist

        rew_dict = dict(
            kpts_dist_left=fingertip_dist_left,
            kpts_dist_right=fingertip_dist_right,  
            imi_rew=imi_rew, 
            keypoint_dist=keypoint_dist,
            wrist_pos_dist=wrist_dist,
            wrist_pdist_left = pos_dist_left,
            wrist_pdist_right = pos_dist_right,
            wrist_rdist_left = rot_dist_left,
            wrist_rdist_right = rot_dist_right,
            wrist_rew_left = wrist_rew_left,
            wrist_rew_right = wrist_rew_right,
            fingertip_rew = fingertip_rew,
            fingertip_dist = fingertip_dist,
        )            
        return imi_rew, rew_dict 

    def contact_dist_to_rew(self, dist, function='exp'):
        if function == 'exp':
            return torch.exp(-self.contact_beta * dist)
        else:
            raise ValueError(f"Unknown contact reward function: {function}")

    def compute_matched_contact_per_hand(
        self,
        contact_link_pos, # shape (N, num_obj_links, num_hand_links, 4)
        contact_link_valid, # shape (N, num_obj_links, num_hand_links, 1)
        episode_length_buf,
        # wrist_pose, # shape (N, 7)
        obj_pose, # shape (N, 7) 
        demo_obj_pose,
        side='left',
        max_distance=1.0,
    ):
        """ 
        Instead of computing point cloud reward, here we assume demo contacts and policy contacts
        are from the same set of dex hand links and hence each contact point has a matched target position in the demo 
        """ 
        demo_contacts = self.reference_data.match_demo_state(f"contact_links_{side}", episode_length_buf)
        # NOTE the retargeted contacts are of shape (N, num_obj_parts=2, num_links, 4), first row is 'top' and second row is 'bottom'!
        # need to flip the order since policy contact has object link bottom first 
        demo_contacts = demo_contacts.clone()[:, [1, 0], :, :] # (N, num_obj_links, num_hand_links, 4)
        assert demo_contacts.shape[1] == contact_link_pos.shape[1], f"Shape mismatch: {demo_contacts.shape} vs {contact_link_pos.shape}"
        assert demo_contacts.shape[2] == contact_link_pos.shape[2], f"Shape mismatch: {contact_link_pos.shape} vs {demo_contacts.shape}"
        demo_valids = demo_contacts[:, :, :, -1] > 0.0 # (part id is <= 0 if no contact)
        # need to reshape this to (N, num_obj_links * num_hand_links, 3) to do the transformation first
        if self.retarget_objframe:
            bsize, nparts, nlinks = demo_contacts.shape[:3]
            demo_pos_global = demo_contacts[:,:,:,:3].reshape(
                bsize, nparts * nlinks, 3
            ) # (N, num_obj_links * num_hand_links, 3)
            demo_pos = transform_contact(demo_pos_global, demo_obj_pose)
            demo_pos = demo_pos.reshape(bsize, nparts, nlinks, 3)  

            policy_pos_global = contact_link_pos[:, :, :, :3].reshape(
                bsize, nparts * nlinks, 3
            ) # (N, num_obj_links, num_hand_links, 3)
            policy_pos = transform_contact(policy_pos_global, obj_pose)
            # then reshape it back!
            policy_pos = policy_pos.reshape(bsize, nparts, nlinks, 3)
        else:
            demo_pos = demo_contacts[:, :, :, :3]
            policy_pos = contact_link_pos[:, :, :, :3]
        
        
        both_invalid_mask = torch.logical_not(demo_valids) & torch.logical_not(contact_link_valid)
        # only one valid 
        one_valid_mask = torch.logical_xor(demo_valids, contact_link_valid)
        # compute distance between demo and policy contact points
        dist = position_distance(demo_pos, policy_pos)
        # if both invalid, set distance to 0
        dist = torch.where(both_invalid_mask, torch.ones_like(dist) * max_distance, dist)
        # if one valid, set distance to a large value
        dist = torch.where(one_valid_mask, torch.ones_like(dist) * max_distance, dist) # (B, 2, nlinks)
        
        # different ways to compute the distance: 
        # if take mean, encourages all contacts to be close to the targets 
        # if take min, encourages only one contact to be close to the target
        # part_dist = torch.mean(dist, dim=-1) # (N, num_obj_links=2)  
        return dist 

    def compute_reward(
        self, 
        actions,
        bc_dist, # (num_envs, left+right hand num of joints) 
        obj_pos,
        obj_quat,
        obj_arti,
        kpts_left, #only hand
        kpts_right, #only hand
        contact_link_pos_left, 
        contact_link_valid_left,  # shape (N, num_obj_links, num_hand_links)
        contact_link_pos_right,
        contact_link_valid_right,
        wrist_pose_left,
        wrist_pose_right,
        contact_forces, # shape (N, num_obj_links, num_hand_links, 3)
        episode_length_buf,
        bc_dist_finger=None, # (num_envs, num_finger_joints)
        joint_vel_arm_left=None,
        joint_vel_arm_right=None,
        joint_vel_finger_left=None,
        joint_vel_finger_right=None,
        joint_forces_left=None,  # (num_envs, num_finger_dofs) - finger joint forces
        joint_forces_right=None,  # (num_envs, num_finger_dofs) - finger joint forces
    ):  
        demo_pos = self.reference_data.match_demo_state("obj_pos", episode_length_buf)
        demo_quat = self.reference_data.match_demo_state("obj_quat", episode_length_buf) 

        # Task reward -> [0, 1]
        rew, rew_dict = self.compute_task_reward(
            obj_pos, obj_quat, obj_arti, 
            demo_pos, demo_quat,
            episode_length_buf
        )
        rew_dict["task_unweighted_rew"] = rew.clone()
        unweighted_rew = rew.clone()  # get unweighted task reward

        # BC reward -> [0, 1]
        if self.bc_rew_weight > 0.0:
            bc_rew = torch.exp(-self.cfg["bc_beta"] * bc_dist.clone())
            unweighted_rew += torch.mean(bc_rew, dim=-1)
            bc_rew = bc_rew * self.bc_rew_weight
            bc_rew = torch.mean(bc_rew, dim=-1)
            rew_dict["bc_rew"] = bc_rew
        rew_dict["bc_dist"] = bc_dist.mean(dim=-1)

        # BC finger reward -> [0, 1]
        if self.bc_finger_rew_weight > 0.0:
            finger_bc_rew = torch.exp(-self.cfg["bc_beta"] * bc_dist_finger.clone())
            unweighted_rew += torch.mean(finger_bc_rew, dim=-1)
            finger_bc_rew = finger_bc_rew * self.bc_finger_rew_weight
            finger_bc_rew = torch.mean(finger_bc_rew, dim=-1)
            rew_dict["finger_bc_rew"] = finger_bc_rew
        rew_dict["finger_bc_dist"] = bc_dist_finger.mean(dim=-1)

        # Imitation reward -> [0, 1]
        if self.imi_rew_weight > 0.0: 
            imi_rew, imi_rew_dict = self.compute_imitation_reward(
                wrist_pose_left, wrist_pose_right,
                kpts_left, kpts_right, episode_length_buf
            )
            rew_dict["imi_unweighted_rew"] = imi_rew.clone()
            unweighted_rew += imi_rew
            rew_dict.update(imi_rew_dict)

        ########################## Reweighting for task and imitation reward ##########################
        task_weight = torch.ones_like(rew) * self.task_rew_weight
        imi_weight = torch.ones_like(rew) * self.imi_rew_weight
        if self.cfg.get("task_freespace_weight", 0.0) > 0.0 and self.cfg.get("imi_freespace_weight", 0.0) > 0.0:
            assert contact_link_pos_left is not None and contact_link_pos_right is not None, "Contact link pos is required"
            if "contact_links_left" in self.reference_data._demo_tensors and "contact_links_right" in self.reference_data._demo_tensors:
                demo_left  = self.reference_data.match_demo_state("contact_links_left", episode_length_buf)
                demo_right = self.reference_data.match_demo_state("contact_links_right", episode_length_buf)
                left_valid  = (demo_left[..., -1]  > 1e-3) # 1e-3 to avoid numerical issues
                right_valid = (demo_right[..., -1] > 1e-3)
                demo_has_contact_with_obj = (left_valid.any(dim=(1,2)) | right_valid.any(dim=(1,2)))  # (N,) bool
                task_weight[~demo_has_contact_with_obj] = self.cfg.get("task_freespace_weight")
                imi_weight[~demo_has_contact_with_obj] = self.cfg.get("imi_freespace_weight")

        ########################### Unweighted reward ##########################
        rew_dict["unweighted_rew"] = unweighted_rew

        ########################### Weighted reward ##########################
        rew = rew * task_weight
        rew_dict["task_rew"] = rew.clone()
        if self.imi_rew_weight > 0.0:
            weighted_imi_rew = imi_rew * imi_weight
            rew_dict["imi_rew"] = weighted_imi_rew
            rew += weighted_imi_rew
        if self.contact_rew_weight > 0.0:
            weighted_contact_rew = contact_rew * self.contact_rew_weight
            rew_dict["con_rew"] = weighted_contact_rew
            rew += weighted_contact_rew
        if self.bc_rew_weight > 0.0:
            rew += bc_rew # already weighted
        if self.bc_finger_rew_weight > 0.0:
            rew += finger_bc_rew # already weighted

        ########################## Penalties ##########################
        if self.cfg["force_penalty"] > 0.0 and contact_forces is not None: # shape (B, 2, num_links*2, 3)
            force_norm = torch.norm(contact_forces, dim=-1).flatten(start_dim=1) # shape (B, 2*num_links*2) -> this goes to up to 5k
            high_force = torch.where(force_norm > self.cfg.get('force_penalty_threshold', 500), force_norm - self.cfg.get('force_penalty_threshold', 500), torch.zeros_like(force_norm))
            high_force = torch.mean(high_force, dim=-1) # shape (B, )
            force_penalty = self.cfg["force_penalty"] * high_force 
            rew -= force_penalty
            rew_dict["force_penalty"] = force_penalty

        if self.cfg["action_penalty"] > 0.0:
            action_penalty = torch.mean(actions**2, dim=-1) * self.cfg["action_penalty"]
            rew -= action_penalty
            rew_dict["action_penalty"] = action_penalty  
        
        # velocity penalty for arm smoothness (uses both robots if available)
        if self.cfg.get("vel_arm_penalty", 0.0) > 0.0 and joint_vel_arm_left is not None and joint_vel_arm_right is not None:
            vcat = torch.cat([joint_vel_arm_left, joint_vel_arm_right], dim=-1)  # (N, total_dofs)
            vel_penalty = torch.mean(vcat * vcat, dim=-1) * self.cfg["vel_arm_penalty"]
            rew -= vel_penalty
            rew_dict["vel_arm_penalty"] = vel_penalty
            rew_dict["vel_arm_left"] = joint_vel_arm_left.mean(dim=-1)
            rew_dict["vel_arm_right"] = joint_vel_arm_right.mean(dim=-1)
        # velocity penalty for finger smoothness (uses both robots' finger joints)
        if self.cfg.get("vel_finger_penalty", 0.0) > 0.0 and joint_vel_finger_left is not None and joint_vel_finger_right is not None:
            vcat = torch.cat([joint_vel_finger_left, joint_vel_finger_right], dim=-1)  # (N, total_dofs)
            vel_penalty = torch.mean(vcat * vcat, dim=-1) * self.cfg["vel_finger_penalty"]
            rew -= vel_penalty
            rew_dict["vel_finger_penalty"] = vel_penalty
            rew_dict["vel_finger_left"] = joint_vel_finger_left.mean(dim=-1)
            rew_dict["vel_finger_right"] = joint_vel_finger_right.mean(dim=-1)
        return rew, rew_dict
 
    def get_reward_keys(self):
        keys = []
        if self.task_rew_weight > 0:
            keys.append('task')
        if self.imi_rew_weight > 0:
            keys.append('imi')
        if self.contact_rew_weight > 0:
            keys.append('con')
        if self.bc_rew_weight > 0:
            keys.append('bc')
        return keys 