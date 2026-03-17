from collections import deque
import torch

SCHEDULE_OPTIONS=["linear", "quadratic"] 

class SpatialAugmentCurriculum:
    """
    Curriculum to expand spatial augmentation ranges over training epochs.
    Controls:
    - rand_cfg.min_rot_rad (kept as center, typically 0)
    - rand_cfg.max_rot_rad (rotation amplitude around center)
    - rand_cfg.trans_x, rand_cfg.trans_y (translation amplitudes)

    Scheduling:
    - linear: num_stages discrete jumps to i/num_stages up to 1.0 (steady rate)
    - quadratic: num_stages discrete jumps to (i/num_stages)^2 up to 1.0 (accelerating)
    """
    def __init__(
            self, 
            curr_cfg, 
            rand_cfg,
            reward_cfg,
            reward_keys, 
            num_envs, 
            achieved_length, 
            max_episode_length,
            device=torch.device('cuda'),
            ):
        self.curr_cfg = curr_cfg
        self.rand_cfg = rand_cfg
        self.reward_cfg = reward_cfg
        self.num_envs = num_envs
        self.device = device

        # Read schedule configuration
        self.schedule = curr_cfg.get('schedule', 'linear')
        assert self.schedule in SCHEDULE_OPTIONS, f"Invalid schedule: {self.schedule}"
        self.num_stages = max(1, int(curr_cfg.get('num_stages', 3)))
        self.epochs_first_stage = int(curr_cfg.get('epochs_first_stage', 500))
        self.every_n_epochs_next_stage = int(curr_cfg.get('every_n_epochs_next_stage', 500))

        # BC reward annealing configuration
        self.turn_off_bc_reward_decay = bool(curr_cfg.get('turn_off_bc_reward_decay', False))
        self.epochs_until_normal = int(curr_cfg.get('epochs_until_normal', -1))
        self.bc_start = float(curr_cfg.get('bc_start', reward_cfg.get('bc_rew_weight', 0.0)))
        self.bc_finger_start = float(curr_cfg.get('bc_finger_start', reward_cfg.get('bc_finger_rew_weight', 0.0)))
        self.turn_off_bc_reward_epoch = int(curr_cfg.get('turn_off_bc_reward_epoch', -1))
        self.original_bc_weight = float(reward_cfg.get('bc_rew_weight', 0.0))
        self.original_bc_finger_weight = float(reward_cfg.get('bc_finger_rew_weight', 0.0))

        # Final targets (taken from rand_cfg)
        self.final_min_rot = float(rand_cfg.get('min_rot_rad', 0.0))  # min of sampling range
        self.final_max_rot = float(rand_cfg.get('max_rot_rad', 0.0))  # max of sampling range
        self.final_trans_x = float(rand_cfg.get('max_trans_x', 0.0))
        self.final_trans_y = float(rand_cfg.get('max_trans_y', 0.0))

        # Current values start at zero (no augmentation until first jump): range [0, 0]
        self.curr_vals = dict(
            min_rot=0.0,
            max_rot=0.0,
            max_trans_x=0.0,
            max_trans_y=0.0,
        )

        self.use_action_residual_curriculum = bool(curr_cfg.get('use_action_residual_curriculum', False))
        self.action_residual_clip_arm_max = float(curr_cfg.get('action_residual_clip_arm_max', 7.0))
        self.action_residual_finger_clip_constant = float(curr_cfg.get('action_residual_finger_clip_constant', 2.0))
        self.action_residual_dist_range = float(curr_cfg.get('action_residual_clip_distribution_range', 0.2))
        self.action_residual_first_update_epoch = int(curr_cfg.get('action_residual_first_update_epoch', 200))
        self.action_residual_update_freq = int(curr_cfg.get('action_residual_update_freq', 100))
        self.action_residual_update_amount = float(curr_cfg.get('action_residual_update_amount', 0.2))

        self.use_action_scale_curriculum = bool(curr_cfg.get('use_action_scale_curriculum', False))
        self.action_scale_curriculum_max_arm_scale = float(curr_cfg.get('action_scale_curriculum_max_arm_scale', 0.0))
        self.action_scale_curriculum_max_finger_scale = float(curr_cfg.get('action_scale_curriculum_max_finger_scale', 0.0))
        self.action_scale_first_update_epoch = int(curr_cfg.get('action_scale_first_update_epoch', 0))
        self.action_scale_update_freq = int(curr_cfg.get('action_scale_update_freq', 100))
        self.action_scale_update_amount = float(curr_cfg.get('action_scale_update_amount', 0.0))
        self.action_scale_curriculum_curr_arm_max = 0.0
        self.action_scale_curriculum_curr_finger_max = 0.0
        self.action_scale_arm = torch.zeros(num_envs, device=device)
        self.action_scale_finger = torch.zeros(num_envs, device=device)

        self.action_residual_dist_low = 0.0
        self.action_residual_dist_high = self.action_residual_dist_range

        self.action_clip_extra = torch.zeros(num_envs, device=device)

        self.deque_appends = 0
        self.deque_append_freq = curr_cfg.get('deque_freq', 1)
        self.rew_deques = {k: deque(maxlen=curr_cfg.get('deque_len', 30)) for k in reward_keys}
        self.ep_lens = deque(maxlen=curr_cfg.get('deque_len', 30))
        self.epoch_num = 0

    def post_scene_build_setup(self, env):
        if getattr(env, "is_eval", False):
            self.curr_vals["min_rot"] = float(self.rand_cfg.get("min_rot_rad", 0.0))
            self.curr_vals["max_rot"] = float(self.rand_cfg.get("max_rot_rad", 0.0))
            self.curr_vals["max_trans_x"] = float(self.rand_cfg.get("max_trans_x", 0.0))
            self.curr_vals["max_trans_y"] = float(self.rand_cfg.get("max_trans_y", 0.0))
            if self.use_action_scale_curriculum:
                self.action_scale_curriculum_curr_arm_max = self.action_scale_curriculum_max_arm_scale
                self.action_scale_curriculum_curr_finger_max = self.action_scale_curriculum_max_finger_scale
                self.action_scale_arm.fill_(self.action_scale_curriculum_curr_arm_max)
                self.action_scale_finger.fill_(self.action_scale_curriculum_curr_finger_max)
        self._apply_curr_vals()
        return
    
    def get_reward_grads(self):
        return dict()
    
    def decay_reward_weights(self, reward_module):
        rew_weights_decayed = False
        if not (self.turn_off_bc_reward_decay or self.epochs_until_normal < 0):
            if self.epoch_num < self.epochs_until_normal:
                frac = min(self.epoch_num / float(max(1, self.epochs_until_normal)), 1.0)
                bc_weight = (1.0 - frac) * self.bc_start + frac * self.original_bc_weight
                bc_finger_weight = (1.0 - frac) * self.bc_finger_start + frac * self.original_bc_finger_weight
                
                if hasattr(reward_module, 'bc_rew_weight'):
                    reward_module.bc_rew_weight = bc_weight
                if hasattr(reward_module, 'bc_finger_rew_weight'):
                    reward_module.bc_finger_rew_weight = bc_finger_weight
                rew_weights_decayed = True
            else:
                # At or after epochs_until_normal, set to original values
                if self.epoch_num == self.epochs_until_normal:
                    if hasattr(reward_module, 'bc_rew_weight'):
                        reward_module.bc_rew_weight = self.original_bc_weight
                    if hasattr(reward_module, 'bc_finger_rew_weight'):
                        reward_module.bc_finger_rew_weight = self.original_bc_finger_weight
                
                # Optionally turn off BC reward after configured epoch
                if self.turn_off_bc_reward_epoch >= 0 and self.epoch_num >= self.turn_off_bc_reward_epoch:
                    if hasattr(reward_module, 'bc_rew_weight'):
                        reward_module.bc_rew_weight = 0.0

        
        return rew_weights_decayed

    
    def get_current_gains(self):
        gains = dict(
            min_rot_rad=self.curr_vals['min_rot'],
            max_rot_rad=self.curr_vals['max_rot'],
            max_trans_x=self.curr_vals['max_trans_x'],
            max_trans_y=self.curr_vals['max_trans_y'],
        )
        if self.use_action_residual_curriculum:
            gains['action_residual_dist_low'] = self.action_residual_dist_low
            gains['action_residual_dist_high'] = self.action_residual_dist_high
            gains['action_clip_extra_mean'] = self.action_clip_extra.mean().item()
        if self.use_action_scale_curriculum:
            gains['action_scale_arm_max'] = self.action_scale_curriculum_curr_arm_max
            gains['action_scale_finger_max'] = self.action_scale_curriculum_curr_finger_max
            gains['action_scale_arm_mean'] = self.action_scale_arm.mean().item()
            gains['action_scale_finger_mean'] = self.action_scale_finger.mean().item()
        return gains
    
    def update_progress(self, rewards, achieved_length):
        self.deque_appends += 1
        if self.deque_appends % self.deque_append_freq == 0:
            for k, val in rewards.items():
                if k in self.rew_deques:
                    self.rew_deques[k].append(val)
            self.deque_appends = 0 
        self.ep_lens.append(achieved_length) 

    def set_curriculum(self, epoch_num):
        self.epoch_num = epoch_num
        
        if epoch_num < self.epochs_first_stage:
            n_jumps = 0
        else:
            n_jumps = 1 + (epoch_num - self.epochs_first_stage) // max(1, self.every_n_epochs_next_stage)

        if self.schedule == 'linear':
            stage = min(self.num_stages, max(0, int(n_jumps)))
            denom = float(self.num_stages)
            frac_rot = stage / denom
            frac_t = frac_rot
        elif self.schedule == 'quadratic':
            stage = min(self.num_stages, max(0, int(n_jumps)))
            denom = float(self.num_stages)
            frac_rot = (stage / denom) ** 2
            frac_t = frac_rot
        else:
            raise ValueError("Unknown schedule")

        new_vals = dict(
            min_rot=self.final_min_rot * frac_rot,
            max_rot=self.final_max_rot * frac_rot,
            max_trans_x=self.final_trans_x * frac_t,
            max_trans_y=self.final_trans_y * frac_t,
        )

        changed = any(abs(new_vals[k] - self.curr_vals[k]) > 1e-8 for k in self.curr_vals)
        if changed:
            self.curr_vals.update(new_vals)
            self._apply_curr_vals()

        if self.use_action_residual_curriculum and epoch_num >= self.action_residual_first_update_epoch:
            num_shifts = (epoch_num - self.action_residual_first_update_epoch) // max(1, self.action_residual_update_freq)
            new_low = self.action_residual_update_amount * num_shifts
            max_low = self.action_residual_clip_arm_max - self.action_residual_dist_range
            new_low = min(new_low, max_low)
            new_low = max(0.0, new_low)
            new_high = new_low + self.action_residual_dist_range
            self.action_residual_dist_low = new_low
            self.action_residual_dist_high = new_high

        if self.use_action_scale_curriculum:
            if epoch_num < self.action_scale_first_update_epoch or self.action_scale_update_amount <= 0.0:
                arm_max = 0.0
                finger_max = 0.0
            else:
                num_updates = (epoch_num - self.action_scale_first_update_epoch) // max(1, self.action_scale_update_freq)
                arm_max = min(
                    self.action_scale_curriculum_max_arm_scale,
                    self.action_scale_update_amount * num_updates,
                )
                finger_max = min(
                    self.action_scale_curriculum_max_finger_scale,
                    self.action_scale_update_amount * num_updates,
                )
            self.action_scale_curriculum_curr_arm_max = arm_max
            self.action_scale_curriculum_curr_finger_max = finger_max

        final_reached = (frac_rot >= 1.0 and frac_t >= 1.0)
        reason = f"Epoch {epoch_num}: spatial_augment {self.schedule} frac_rot={frac_rot:.3f} frac_t={frac_t:.3f}"
        return final_reached, changed, reason, False

    def sample_action_clip_extra(self, env_idxs):
        if not self.use_action_residual_curriculum:
            return
        if self.epoch_num < self.action_residual_first_update_epoch:
            self.action_clip_extra[env_idxs] = 0.0
            return
        n = len(env_idxs)
        dist_width = self.action_residual_dist_high - self.action_residual_dist_low
        samples = torch.rand(n, device=self.device) * dist_width + self.action_residual_dist_low
        self.action_clip_extra[env_idxs] = samples

    def sample_action_scale(self, env_idxs):
        if not self.use_action_scale_curriculum:
            return
        n = len(env_idxs)
        if self.action_scale_curriculum_curr_arm_max <= 0.0:
            self.action_scale_arm[env_idxs] = 0.0
        else:
            self.action_scale_arm[env_idxs] = torch.rand(n, device=self.device) * self.action_scale_curriculum_curr_arm_max
        if self.action_scale_curriculum_curr_finger_max <= 0.0:
            self.action_scale_finger[env_idxs] = 0.0
        else:
            self.action_scale_finger[env_idxs] = torch.rand(n, device=self.device) * self.action_scale_curriculum_curr_finger_max

    def set_action_scale_to_max(self, env_idxs):
        if not self.use_action_scale_curriculum:
            return
        self.action_scale_arm[env_idxs] = self.action_scale_curriculum_max_arm_scale
        self.action_scale_finger[env_idxs] = self.action_scale_curriculum_max_finger_scale

    def _apply_curr_vals(self):
        self.rand_cfg['min_rot_rad'] = float(self.curr_vals['min_rot'])
        self.rand_cfg['max_rot_rad'] = float(self.curr_vals['max_rot'])
        self.rand_cfg['max_trans_x'] = float(self.curr_vals['max_trans_x'])
        self.rand_cfg['max_trans_y'] = float(self.curr_vals['max_trans_y'])