import torch

@torch.jit.script
def unscale(x, lower, upper): 
    return (2.0 * x - upper - lower) / (upper - lower + 1e-5)

@torch.jit.script
def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    """Computes the conjugate of a quaternion.

    Args:
        q: The quaternion orientation in (w, x, y, z). Shape is (..., 4).

    Returns:
        The conjugate quaternion in (w, x, y, z). Shape is (..., 4).
    """
    shape = q.shape
    q = q.reshape(-1, 4)
    return torch.cat((q[:, 0:1], -q[:, 1:]), dim=-1).view(shape)
    
    
@torch.jit.script
def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Multiply two quaternions together.

    Args:
        q1: The first quaternion in (w, x, y, z). Shape is (..., 4).
        q2: The second quaternion in (w, x, y, z). Shape is (..., 4).

    Returns:
        The product of the two quaternions in (w, x, y, z). Shape is (..., 4).

    Raises:
        ValueError: Input shapes of ``q1`` and ``q2`` are not matching.
    """
    # check input is correct
    if q1.shape != q2.shape:
        msg = f"Expected input quaternion shape mismatch: {q1.shape} != {q2.shape}."
        raise ValueError(msg)
    # reshape to (N, 4) for multiplication
    shape = q1.shape
    q1 = q1.reshape(-1, 4)
    q2 = q2.reshape(-1, 4)
    # extract components from quaternions
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    # perform multiplication
    ww = (z1 + x1) * (x2 + y2)
    yy = (w1 - y1) * (w2 + z2)
    zz = (w1 + y1) * (w2 - z2)
    xx = ww + yy + zz
    qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))
    w = qq - ww + (z1 - y1) * (y2 - z2)
    x = qq - xx + (x1 + w1) * (x2 + w2)
    y = qq - yy + (w1 - x1) * (y2 + z2)
    z = qq - zz + (z1 + y1) * (w2 - x2)

    return torch.stack([w, x, y, z], dim=-1).view(shape)

@torch.jit.script
def matrix_from_quat(quaternions: torch.Tensor) -> torch.Tensor:
    """Convert rotations given as quaternions to rotation matrices.

    Args:
        quaternions: The quaternion orientation in (w, x, y, z). Shape is (..., 4).

    Returns:
        Rotation matrices. The shape is (..., 3, 3).

    Reference:
        https://github.com/facebookresearch/pytorch3d/blob/main/pytorch3d/transforms/rotation_conversions.py#L41-L70
    """
    r, i, j, k = torch.unbind(quaternions, -1)
    # pyre-fixme[58]: `/` is not supported for operand types `float` and `Tensor`.
    two_s = 2.0 / (quaternions * quaternions).sum(-1)

    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))

@torch.jit.script
def rotation_error_matrix(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """
    Returns a skew-symmetric rotation error matrix E ≈ [ω]x (shape (...,3,3))
    for the relative rotation that maps q2's frame into q1's frame.
    q1, q2 are (...,4) in (w,x,y,z) order.
    """
    # Relative quaternion: q_err = q1 * conj(q2)
    q_err = quat_mul(q1, quat_conjugate(q2))
    # Hemisphere fix (optional but stabilizes small-angle conversions)
    q_err = torch.where(q_err[..., :1] < 0, -q_err, q_err)

    # Relative rotation matrix
    R_err = matrix_from_quat(q_err)

    # Use the skew-symmetric part as the matrix "error": E = 0.5*(R - R^T) ≈ [ω]x
    E = 0.5 * (R_err - R_err.transpose(-1, -2))
    return E  # (...,3,3)

@torch.jit.script
def rotation_error_vector(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """
    Optional helper: returns the SO(3) log map (rotation vector) ω in radians, shape (...,3).
    """
    q_err = quat_mul(q1, quat_conjugate(q2))
    q_err = torch.where(q_err[..., :1] < 0, -q_err, q_err)

    R = matrix_from_quat(q_err)

    # log(R): robust near 0
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_th = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0)
    th = torch.acos(cos_th)
    sin_th = torch.sin(th)
    skew = R - R.transpose(-1, -2)

    # k = θ / (2 sin θ); series near 0: 1/2 + θ^2/12
    small = th.abs() < 1e-4
    eps = 1e-7
    k_num = th
    k_den = 2.0 * (sin_th + eps)
    k = k_num / k_den
    k = torch.where(small, 0.5 + (th * th) / 12.0, k)

    # vee(skew) = [E32, E13, E21]
    v1 = skew[..., 2, 1]
    v2 = skew[..., 0, 2]
    v3 = skew[..., 1, 0]
    vec = torch.stack((v1, v2, v3), dim=-1) * k.unsqueeze(-1)
    return vec  # (...,3)


@torch.jit.script
def _angle_from_tan(
    axis: str, other_axis: str, data, horizontal: bool, tait_bryan: bool
) -> torch.Tensor:
    """
    Extract the first or third Euler angle from the two members of
    the matrix which are positive constant times its sine and cosine.

    Args:
        axis: Axis label "X" or "Y or "Z" for the angle we are finding.
        other_axis: Axis label "X" or "Y or "Z" for the middle axis in the
            convention.
        data: Rotation matrices as tensor of shape (..., 3, 3).
        horizontal: Whether we are looking for the angle for the third axis,
            which means the relevant entries are in the same row of the
            rotation matrix. If not, they are in the same column.
        tait_bryan: Whether the first and third axes in the convention differ.

    Returns:
        Euler Angles in radians for each matrix in data as a tensor
        of shape (...).
    """

    i1, i2 = {"X": (2, 1), "Y": (0, 2), "Z": (1, 0)}[axis]
    if horizontal:
        i2, i1 = i1, i2
    even = (axis + other_axis) in ["XY", "YZ", "ZX"]
    if horizontal == even:
        return torch.atan2(data[..., i1], data[..., i2])
    if tait_bryan:
        return torch.atan2(-data[..., i2], data[..., i1])
    return torch.atan2(data[..., i2], -data[..., i1])

@torch.jit.script
def standardize_quaternion(quaternions: torch.Tensor) -> torch.Tensor:
    """
    Convert a unit quaternion to a standard form: one in which the real
    part is non negative.

    Args:
        quaternions: Quaternions with real part first,
            as tensor of shape (..., 4).

    Returns:
        Standardized quaternions as tensor of shape (..., 4).
    """
    return torch.where(quaternions[..., 0:1] < 0, -quaternions, quaternions)

@torch.jit.script
def _sqrt_positive_part(x: torch.Tensor) -> torch.Tensor:
    """
    Returns torch.sqrt(torch.max(0, x))
    but with a zero subgradient where x is 0.
    """
    ret = torch.zeros_like(x)
    positive_mask = x > 0
    if torch.is_grad_enabled():
        ret[positive_mask] = torch.sqrt(x[positive_mask])
    else:
        ret = torch.where(positive_mask, torch.sqrt(x), ret)
    return ret


@torch.jit.script
def matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    """
    Convert rotations given as rotation matrices to quaternions.

    Args:
        matrix: Rotation matrices as tensor of shape (..., 3, 3).

    Returns:
        quaternions with real part first, as tensor of shape (..., 4) (w, x, y, z).
    Reference:
        https://github.com/facebookresearch/pytorch3d/blob/main/pytorch3d/transforms/rotation_conversions.py#L100-L130
    """
    if matrix.size(-1) != 3 or matrix.size(-2) != 3:
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")

    batch_dim = matrix.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(
        matrix.reshape(batch_dim + (9,)), dim=-1
    )

    q_abs = _sqrt_positive_part(
        torch.stack(
            [
                1.0 + m00 + m11 + m22,
                1.0 + m00 - m11 - m22,
                1.0 - m00 + m11 - m22,
                1.0 - m00 - m11 + m22,
            ],
            dim=-1,
        )
    )

    # we produce the desired quaternion multiplied by each of r, i, j, k
    quat_by_rijk = torch.stack(
        [
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor` and
            #  `int`.
            torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1),
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor` and
            #  `int`.
            torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1),
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor` and
            #  `int`.
            torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1),
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor` and
            #  `int`.
            torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1),
        ],
        dim=-2,
    )

    # We floor here at 0.1 but the exact level is not important; if q_abs is small,
    # the candidate won't be picked.
    flr = torch.tensor(0.1).to(dtype=q_abs.dtype, device=q_abs.device)
    quat_candidates = quat_by_rijk / (2.0 * q_abs[..., None].max(flr))

    # if not for numerical problems, quat_candidates[i] should be same (up to a sign),
    # forall i; we pick the best-conditioned one (with the largest denominator)
    indices = q_abs.argmax(dim=-1, keepdim=True)
    expand_dims = list(batch_dim) + [1, 4]
    gather_indices = indices.unsqueeze(-1).expand(expand_dims)
    out = torch.gather(quat_candidates, -2, gather_indices).squeeze(-2)
    return standardize_quaternion(out)


@torch.jit.script
def _index_from_letter(letter: str) -> int:
    if letter == "X":
        return 0
    if letter == "Y":
        return 1
    if letter == "Z":
        return 2
    raise ValueError("letter must be either X, Y or Z.")

@torch.jit.script
def _axis_angle_rotation(axis: str, angle: torch.Tensor) -> torch.Tensor:
    """
    Return the rotation matrices for one of the rotations about an axis
    of which Euler angles describe, for each value of the angle given.

    Args:
        axis: Axis label "X" or "Y or "Z".
        angle: any shape tensor of Euler angles in radians

    Returns:
        Rotation matrices as tensor of shape (..., 3, 3).
    """

    cos = torch.cos(angle)
    sin = torch.sin(angle)
    one = torch.ones_like(angle)
    zero = torch.zeros_like(angle)

    if axis == "X":
        R_flat = (one, zero, zero, zero, cos, -sin, zero, sin, cos)
    elif axis == "Y":
        R_flat = (cos, zero, sin, zero, one, zero, -sin, zero, cos)
    elif axis == "Z":
        R_flat = (cos, -sin, zero, sin, cos, zero, zero, zero, one)
    else:
        raise ValueError("letter must be either X, Y or Z.")

    return torch.stack(R_flat, -1).reshape(angle.shape + (3, 3))

@torch.jit.script
def euler_angles_to_matrix(euler_angles: torch.Tensor, convention: str) -> torch.Tensor:
    """
    Convert rotations given as Euler angles in radians to rotation matrices.

    Args:
        euler_angles: Euler angles in radians as tensor of shape (..., 3).
        convention: Convention string of three uppercase letters from
            {"X", "Y", and "Z"}.

    Returns:
        Rotation matrices as tensor of shape (..., 3, 3).
    """
    if euler_angles.dim() == 0 or euler_angles.shape[-1] != 3:
        raise ValueError("Invalid input euler angles.")
    if len(convention) != 3:
        raise ValueError("Convention must have 3 letters.")
    if convention[1] in (convention[0], convention[2]):
        raise ValueError(f"Invalid convention {convention}.")
    for letter in convention:
        if letter not in ("X", "Y", "Z"):
            raise ValueError(f"Invalid letter {letter} in convention string.")
    matrices = [
        _axis_angle_rotation(c, e)
        for c, e in zip(convention, torch.unbind(euler_angles, -1))
    ]
    # return functools.reduce(torch.matmul, matrices)
    return torch.matmul(torch.matmul(matrices[0], matrices[1]), matrices[2])

@torch.jit.script
def matrix_to_euler_angles(matrix: torch.Tensor, convention: str) -> torch.Tensor:
    """
    Convert rotations given as rotation matrices to Euler angles in radians.

    Args:
        matrix: Rotation matrices as tensor of shape (..., 3, 3).
        convention: Convention string of three uppercase letters.

    Returns:
        Euler angles in radians as tensor of shape (..., 3).
    """
    if len(convention) != 3:
        raise ValueError("Convention must have 3 letters.")
    if convention[1] in (convention[0], convention[2]):
        raise ValueError(f"Invalid convention {convention}.")
    for letter in convention:
        if letter not in ("X", "Y", "Z"):
            raise ValueError(f"Invalid letter {letter} in convention string.")
    if matrix.size(-1) != 3 or matrix.size(-2) != 3:
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")
    i0 = _index_from_letter(convention[0])
    i2 = _index_from_letter(convention[2])
    tait_bryan = i0 != i2
    if tait_bryan:
        central_angle = torch.asin(
            torch.clamp(matrix[..., i0, i2], -1.0, 1.0)
            * (-1.0 if i0 - i2 in [-1, 2] else 1.0)
        )
    else:
        central_angle = torch.acos(torch.clamp(matrix[..., i0, i0], -1.0, 1.0))

    o = (
        _angle_from_tan(
            convention[0], convention[1], matrix[..., i2], False, tait_bryan
        ),
        central_angle,
        _angle_from_tan(
            convention[2], convention[1], matrix[..., i0, :], True, tait_bryan
        ),
    )
    return torch.stack(o, -1)

@torch.jit.script
def wrap_angle_mod(x):
    two_pi = 2 * torch.pi
    return torch.remainder(x + torch.pi, two_pi) - torch.pi

@torch.jit.script
def closest_zxy_negy(orig: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """
    orig: (N,3) continuous Z-X-Y (with neg-y sign) angles
    R:    (N,3,3)   rotation matrices in ZXY convention
    returns: the branch-closest Z-X-Y-negY angles for each row
    """
    _PI  = torch.pi
    _2PI = 2.0 * _PI

    # 1) principal-domain raw ∈ [–π,π]
    raw = matrix_to_euler_angles(R, "ZXY")   # (N,3)
    raw[:, 2] = -raw[:, 2]                   # apply negative-y sign

    # 2) DIRECT candidate: shift raw *minimally* to orig’s branch
    delta1 = wrap_angle_mod(raw - orig)          # shortest arc in [–π,π]
    cand1  = orig + delta1                   # stays near orig

    # 3) ALTERNATIVE branch candidate
    alt      = raw.clone()
    alt[:, 0] = wrap_angle_mod(alt[:, 0] + _PI)  # z + π
    alt[:, 1] = wrap_angle_mod(_PI - alt[:, 1])  # π − x
    alt[:, 2] = wrap_angle_mod(alt[:, 2] + _PI)  # y + π

    delta2 = wrap_angle_mod(alt - orig)
    cand2  = orig + delta2

    # 4) pick the one with smaller squared‐angle distance
    d1 = (delta1 * delta1).sum(dim=1)        # (N,)
    d2 = (delta2 * delta2).sum(dim=1)

    # mask[i] = True if alternative is closer
    mask = (d2 < d1).unsqueeze(1)             # (N,1)

    # torch.where broadcasts mask to choose per‐row
    return torch.where(mask, cand2, cand1)    # (N,3)

@torch.jit.script
def quat_to_6d(quaternions: torch.Tensor) -> torch.Tensor:
    """
    Convert quaternions to 6D rotation representation.
    
    The 6D representation consists of the first two columns of the rotation matrix,
    which provides a continuous representation suitable for neural networks.
    
    Args:
        quaternions: Quaternions with real part first (w, x, y, z), shape (..., 4).
    
    Returns:
        6D rotation representation as tensor of shape (..., 6).
        The first 3 elements are the first column of the rotation matrix,
        and the last 3 elements are the second column.
    
    Reference:
        Zhou et al., "On the Continuity of Rotation Representations in Neural Networks"
        https://arxiv.org/abs/1812.07035
    """
    # Convert quaternion to rotation matrix (..., 3, 3)
    rotation_matrix = matrix_from_quat(quaternions)
    
    # Extract first two columns and flatten to (..., 6)
    col1 = rotation_matrix[..., :, 0]  # (..., 3)
    col2 = rotation_matrix[..., :, 1]  # (..., 3)
    
    # Concatenate to get 6D representation
    rot_6d = torch.cat([col1, col2], dim=-1)  # (..., 6)
    
    return rot_6d