import torch
from envs.utils.math_utils import quat_mul, matrix_to_quaternion

@torch.jit.script
def create_transformation_matrix(rotation_angle: torch.Tensor, center: torch.Tensor, device: torch.device) -> torch.Tensor:
    rotation_angle = rotation_angle.to(device)
    if rotation_angle.dim() == 2:
        rotation_angle = rotation_angle.squeeze(-1)  # (N, 1) -> (N,)
    batch_size = rotation_angle.shape[0]
    cos_angles = torch.cos(rotation_angle)  # (N,)
    sin_angles = torch.sin(rotation_angle)  # (N,)
    # Create batched rotation matrices around z-axis
    rotation_matrices = torch.zeros(batch_size, 3, 3, device=device)
    rotation_matrices[:, 0, 0] = cos_angles
    rotation_matrices[:, 0, 1] = -sin_angles
    rotation_matrices[:, 1, 0] = sin_angles
    rotation_matrices[:, 1, 1] = cos_angles
    rotation_matrices[:, 2, 2] = 1.0
    # Create batched transformation matrices
    identity = torch.eye(3, device=device).unsqueeze(0).expand(batch_size, -1, -1)  # (N, 3, 3)
    center_expanded = center.unsqueeze(0).expand(batch_size, -1)  # (N, 3)
    translation = torch.bmm(identity - rotation_matrices, center_expanded.unsqueeze(-1)).squeeze(-1)  # (N, 3)
    # Build 4x4 transformation matrices
    transformations = torch.zeros(batch_size, 4, 4, device=device)
    transformations[:, :3, :3] = rotation_matrices
    transformations[:, :3, 3] = translation
    transformations[:, 3, 3] = 1.0
    return transformations

# Helpers: simple batched transforms
@torch.jit.script
def transform_poses_TN7(poses: torch.Tensor, R_b: torch.Tensor, t_b: torch.Tensor) -> torch.Tensor:
    # poses: [T,N,7] (pos, quat wxyz); R_b: [1|T,N,3,3]; t_b: [1|T,N,3]; dq_b: [1|T,N,4]
    # Enforce dtype and device
    dtype = poses.dtype
    device = poses.device
    R_b = R_b.to(dtype=dtype, device=device)
    t_b = t_b.to(dtype=dtype, device=device)

    pos = poses[:, :, :3]
    quat = poses[:, :, 3:7]
    # Broadcast time dimension if needed
    dq_b = matrix_to_quaternion(R_b.reshape(R_b.shape[0] * R_b.shape[1], 3, 3)).reshape(R_b.shape[0], R_b.shape[1], 4)
    if R_b.shape[0] == 1:
        Rb = R_b.expand(pos.shape[0], -1, -1, -1)
        tb = t_b.expand(pos.shape[0], -1, -1)
        dq = dq_b.expand(pos.shape[0], -1, -1)
    else:
        Rb, tb, dq = R_b, t_b, dq_b
    pos_rot = torch.einsum("tnij,tnj->tni", Rb, pos)
    pos_out = pos_rot + tb
    quat_out = quat_mul(dq, quat)
    out = torch.cat([pos_out, quat_out], dim=-1)
    return out

@torch.jit.script
def transform_points_TND3(points: torch.Tensor, R_b: torch.Tensor, t_b: torch.Tensor) -> torch.Tensor:
    # points: [T,N,D,3]; R_b: [1|T,N,3,3]; t_b: [1|T,N,3]
    if points is None:
        return None
    if R_b.shape[0] == 1:
        Rb = R_b.expand(points.shape[0], -1, -1, -1)
        tb = t_b.expand(points.shape[0], -1, -1)
    else:
        Rb, tb = R_b, t_b
    rot = torch.einsum("tnij,tndj->tndi", Rb, points)
    trans = rot + tb.unsqueeze(2)
    return trans

@torch.jit.script
def linspace_batch(start: torch.Tensor, end: torch.Tensor, steps: int) -> torch.Tensor:
    # start/end: [N, D] -> [steps, N, D]
    tau = torch.linspace(0.0, 1.0, steps, device=start.device, dtype=start.dtype).view(steps, 1, 1)
    return (1.0 - tau) * start.unsqueeze(0) + tau * end.unsqueeze(0)

@torch.jit.script
def slerp_batch(q0: torch.Tensor, q1: torch.Tensor, steps: int) -> torch.Tensor:
    # q0,q1: [N,4] wxyz; returns [steps,N,4]
    # Ensure same hemisphere
    dot = torch.sum(q0 * q1, dim=-1, keepdim=True)
    q1a = torch.where(dot < 0, -q1, q1)
    dot = torch.sum(q0 * q1a, dim=-1, keepdim=True).clamp(-1.0, 1.0)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)
    t = torch.linspace(0.0, 1.0, steps, device=q0.device, dtype=q0.dtype).view(steps, 1, 1)
    s0 = torch.sin((1.0 - t) * omega) / (sin_omega + 1e-8)
    s1 = torch.sin(t * omega) / (sin_omega + 1e-8)
    out = s0 * q0.unsqueeze(0) + s1 * q1a.unsqueeze(0)
    out = out / (torch.norm(out, dim=-1, keepdim=True) + 1e-8)
    return out

@torch.jit.script
def smooth_arm_joints(arr: torch.Tensor) -> torch.Tensor:
    horizon_to_smooth_first_timestep = 5
    Tmax = 25
    # arr: (T, N, D); operate on first 7 dims of D
    out = arr.clone()
    T, N, D = out.shape
    if T == 0 or N == 0 or D < 7:
        return out

    arm = out[:, :, :7]  # (T, N, 7)
    # ---- 1) stabilize first value (batched) ----
    K = min(horizon_to_smooth_first_timestep, T)
    vmin = torch.min(arm[:K], dim=0).values               # (N,7)
    vmax = torch.max(arm[:K], dim=0).values               # (N,7)
    if T > 1:
        rest_med = torch.median(arm[1:], dim=0).values    # (N,7)
    else:
        rest_med = arm[0]                             # (N,7)
    use_min = torch.abs(vmin - rest_med) <= torch.abs(vmax - rest_med)
    v0 = torch.where(use_min, vmin, vmax)                # (N,7)qq
    arm[0] = v0

    # ---- 2) search ramp horizon that maximizes smoothness ----
    if Tmax >= 1:
        base = arm.clone()
        costs = torch.zeros((Tmax, N, 7), device=arm.device, dtype=arm.dtype)

        # Pre-allocate buffers to reduce allocations in the loop
        for t in range(1, Tmax + 1):
            y = base.clone()
            # linear ramp from v0 to value at t over frames [0..t]
            w = torch.linspace(0.0, 1.0, t + 1, device=arm.device, dtype=arm.dtype)[:, None, None]
            y[:t + 1] = (1.0 - w) * v0[None, :, :] + w * base[t:t + 1]         # broadcast to (t+1,N,7)

            # smoothness = mean squared second diff over time (zero-phase surrogate)
            if T >= 3:
                d1 = torch.diff(y, dim=0)            # (T-1,N,7)
                d2 = torch.diff(d1, dim=0)           # (T-2,N,7)
                s = torch.mean(d2 * d2, dim=0)       # (N,7)
            else:
                s = torch.zeros((N, 7), device=arm.device, dtype=arm.dtype)

            # strong penalty on the step right after the ramp to avoid a cliff at t+1
            if t + 1 < T:
                step_after = y[t + 1] - y[t]      # (N,7)
                s += 10.0 * (step_after * step_after)

            costs[t - 1] = s

        # pick per-(N,7) best t*
        t_idx = torch.argmin(costs, dim=0)     # (N,7)
        t_star = (t_idx + 1).long()            # (N,7)

        # ---- 3) apply the chosen ramp per joint/env ----
        for n in range(N):
            for j in range(7):
                t = int(t_star[n, j])
                if t <= 0:
                    continue
                start = v0[n, j].item()
                end = arm[t, n, j].item()
                ramp = torch.linspace(start, end, t + 1, device=arm.device, dtype=arm.dtype)
                arm[:t + 1, n, j] = ramp

    out[:, :, :7] = arm
    assert out.shape == arr.shape
    return out
