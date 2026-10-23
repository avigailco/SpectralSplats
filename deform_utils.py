# Adapted from GSGD (https://github.com/GSGD-MotionTransfer/GSGD), Apache-2.0.
# Modified for SpectralSplats deformation regularization.
import numpy as np
import torch
import math

from SC4D.deform_utils import (
    arap_deformation_loss,
    cal_connectivity_from_points,
    cal_connectivity_from_points_v2,
    estimate_rotation,
    produce_edge_matrix_nfmt,
)


def cal_arap_error(
    nodes_sequence, ii, jj, nn, K=10, weight=None, sample_num=512, reference_pose=None
):
    # input: nodes_sequence: [Nt, Nv, 3]; ii, jj, nn: [Ne,], weight: [Nv, K]
    # output: arap error: float
    Nt, Nv, _ = nodes_sequence.shape
    # laplacian_mat = cal_laplacian(Nv, ii, jj, nn)  # [Nv, Nv]
    # laplacian_mat_inv = invert_matrix(laplacian_mat)
    arap_error = 0
    if weight is None:
        weight = torch.zeros(Nv, K).cuda()
        weight[ii, nn] = 1
    reference_pose = reference_pose if reference_pose is not None else nodes_sequence[0]
    source_edge_mat = produce_edge_matrix_nfmt(
        reference_pose, (Nv, K, 3), ii, jj, nn
    )  # [Nv, K, 3]
    sample_idx = torch.arange(Nv).cuda()
    if Nv > sample_num:
        sample_idx = torch.from_numpy(np.random.choice(Nv, sample_num)).long().cuda()
    else:
        source_edge_mat = source_edge_mat[sample_idx]
    weight = weight[sample_idx]
    for idx in range(1, Nt):
        # t1 = time.time()
        with torch.no_grad():
            rotation = estimate_rotation(
                reference_pose,
                nodes_sequence[idx],
                ii,
                jj,
                nn,
                K=K,
                weight=weight,
                sample_idx=sample_idx,
            )  # [Nv, 3, 3]
        # Compute energy
        target_edge_mat = produce_edge_matrix_nfmt(
            nodes_sequence[idx], (Nv, K, 3), ii, jj, nn
        )  # [Nv, K, 3]
        target_edge_mat = target_edge_mat[sample_idx]
        rot_rigid = torch.bmm(
            rotation, source_edge_mat[sample_idx].permute(0, 2, 1)
        ).permute(
            0, 2, 1
        )  # [Nv, K, 3]
        stretch_vec = target_edge_mat - rot_rigid  # stretch vector
        stretch_norm = torch.norm(stretch_vec, dim=2) ** 2  # norm over (x,y,z) space
        arap_error += (weight * stretch_norm).sum()
    return arap_error


# new added
# ---- Quaternion + rotation helpers (PyTorch, CUDA-safe) ----

def _quat_normalize(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    # q: (..., 4)
    return q / (q.norm(dim=-1, keepdim=True) + eps)

def _quat_from_axis_angle(axis: torch.Tensor, angle_rad: torch.Tensor) -> torch.Tensor:
    """
    axis: (3,) on same device/dtype
    angle_rad: scalar tensor on same device/dtype
    returns quaternion q = [x, y, z, w] (vector part first, scalar last)
    """
    axis = axis / (axis.norm() + 1e-8)
    half = 0.5 * angle_rad
    s = torch.sin(half)
    c = torch.cos(half)
    q_xyz = axis * s
    q_w = c
    return torch.cat([q_xyz, q_w.view(1)], dim=0)

def _quat_mul_xyzw(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """
    Hamilton product for quaternions stored as [x,y,z,w].
    q1, q2: (..., 4)
    returns q = q1 ⊗ q2
    """
    x1, y1, z1, w1 = q1.unbind(-1)
    x2, y2, z2, w2 = q2.unbind(-1)

    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2

    return torch.stack([x, y, z, w], dim=-1)

def _rotmat_x(angle_rad: torch.Tensor, device, dtype) -> torch.Tensor:
    c = torch.cos(angle_rad).to(device=device, dtype=dtype)
    s = torch.sin(angle_rad).to(device=device, dtype=dtype)
    R = torch.tensor(
        [[1.0, 0.0, 0.0],
         [0.0, c.item(), -s.item()],
         [0.0, s.item(),  c.item()]],
        device=device, dtype=dtype
    )
    return R

# ---- Main API: rotate your splats (self.renderer.gaussians) ----

@torch.no_grad()
def rotate_gaussians_about_x(renderer, degrees: float, rotate_control_points: bool = True,
                             quat_left_multiply: bool = True):
    """
    Rigidly rotates the Gaussian splats in-place around the +X axis by `degrees`.

    What it updates:
      - gaussians._xyz (always)
      - gaussians._rotation (always; composed with the X-rotation)
      - gaussians._c_xyz (optional, if you use stage 's2' canonical control points)

    Args:
      renderer: your Renderer instance (so gaussians = renderer.gaussians)
      degrees: rotation angle in degrees
      rotate_control_points: also rotate gaussians._c_xyz if present/non-empty
      quat_left_multiply:
         If True:  new_rot = qx ⊗ old_rot
         If False: new_rot = old_rot ⊗ qx

         Which one is “correct” depends on your repo’s quaternion convention and
         whether rotations are world- or local-applied. If the result spins the
         wrong way / axis, flip this boolean.
    """
    g = renderer.gaussians
    assert g._xyz is not None and g._xyz.numel() > 0, "gaussians._xyz is empty"

    device = g._xyz.device
    dtype = g._xyz.dtype

    angle = torch.tensor(degrees * math.pi / 180.0, device=device, dtype=dtype)

    # 1) Rotate positions: x stays, y/z rotate
    R = _rotmat_x(angle, device=device, dtype=dtype)  # (3,3)
    g._xyz = (g._xyz @ R.T)

    # Optionally rotate canonical control points (used in your stage 's2')
    if rotate_control_points and hasattr(g, "_c_xyz") and g._c_xyz is not None and g._c_xyz.numel() > 0:
        g._c_xyz = (g._c_xyz @ R.T)

    # 2) Rotate orientations (quaternion composition)
    # Build X-axis quaternion qx
    axis = torch.tensor([1.0, 0.0, 0.0], device=device, dtype=dtype)
    qx = _quat_from_axis_angle(axis, angle)  # (4,) [x,y,z,w]
    qx = _quat_normalize(qx).view(1, 4).expand_as(g._rotation)

    # Normalize existing rotations first (safe even if already normalized)
    old_q = _quat_normalize(g._rotation)

    if quat_left_multiply:
        new_q = _quat_mul_xyzw(qx, old_q)
    else:
        new_q = _quat_mul_xyzw(old_q, qx)

    g._rotation = _quat_normalize(new_q)

    return g  # convenient chaining


def kabsch_rigid_residual(c0: torch.Tensor, ct: torch.Tensor, detach_rt: bool = True):
    """
    c0: (N,3) canonical control points (fixed)
    ct: (N,3) current control points at frame t (optimized)
    Returns:
      residual_mse: scalar, mean squared residual after best-fit rigid alignment
    """
    assert c0.shape == ct.shape and c0.shape[-1] == 3

    # center
    c0_mean = c0.mean(dim=0, keepdim=True)
    ct_mean = ct.mean(dim=0, keepdim=True)
    X = c0 - c0_mean
    Y = ct - ct_mean

    # cross-covariance
    H = X.t() @ Y  # (3,3)

    # SVD
    U, S, Vh = torch.linalg.svd(H, full_matrices=False)
    R = Vh.t() @ U.t()

    # reflection fix
    if torch.det(R) < 0:
        Vh = Vh.clone()
        Vh[-1, :] *= -1
        R = Vh.t() @ U.t()

    t = ct_mean.squeeze(0) - (R @ c0_mean.squeeze(0))

    if detach_rt:
        R = R.detach()
        t = t.detach()

    c0_aligned = (c0 @ R.t()) + t[None, :]
    residual = (c0_aligned - ct).pow(2).mean()
    return residual
