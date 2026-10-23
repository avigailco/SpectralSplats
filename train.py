# Adapted from GSGD (https://github.com/GSGD-MotionTransfer/GSGD), Apache-2.0.
# Modified for SpectralSplats: supervised spectral-moment training and cleanup.
from torchmetrics.image import StructuralSimilarityIndexMeasure
import torch.nn as nn
import torch.nn.functional as F
import ast
from pycocotools import mask as masktool
import math
import datetime
import json
import os
import shutil
import sys

import cv2
import matplotlib.pyplot as plt
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "SC4D"))

import argparse
import glob
import time
from collections import namedtuple
from pathlib import Path

import imageio
import numpy as np
import rembg
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import tqdm
import yaml
from knn_cuda import KNN
from omegaconf import OmegaConf
from PIL import Image
from torchmetrics.image import PeakSignalNoiseRatio
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from torchvision.utils import save_image

import pytorch3d.ops as ops
import wandb
from chamferdist import ChamferDistance
from saving import (
    get_reconstruction_output_paths,
    load_reconstruction_images,
    load_and_preprocess_input,
    save_visualization_video,
    save_mask,
    extract_names_from_path,
)
from deform_utils import cal_connectivity_from_points
from gs_renderer import (
    MiniCam,
    Renderer,
    initialize_weights,
    initialize_weights_one,
    initialize_weights_zero,
    matrix_to_quaternion,
)
from SC4D.cam_utils import OrbitCamera, orbit_camera
from visual_helpers import save_concatenated_images


ViewPose = namedtuple("ViewPose", ["view_angle", "pose"])


def optimizer_step_and_log_grads(mlp, optimizer):
    """
    NOTE: IT RUNS OPTIMIZER.STEP() INSIDE!
    """
    # Choose params to log:
    mlp_params = {
        name: param for name, param in mlp.named_parameters() if param.requires_grad
    }
    # Add the optimizer params that contain only 1 param (to add stuff like opacity, r, f_dc... in addition to the timenet. And the timenet we took directly from the timenet to still have the namings of their layers)
    optim_additional_params = {
        param_group["name"]: param_group["params"][0]
        for param_group in optimizer.param_groups
        if len(param_group["params"]) == 1
    }
    for param_group in optimizer.param_groups:
        # Assert we log all og the gradients, everything the optimizer optimizes over, including the deform that we log separately
        assert (
            param_group["name"] in ["deform", "deform_rot"]
            or len(param_group["params"]) == 1
        ), "We didnt support logging grads for param {} since it didnt exist in the past. You should add its logging as well.".format(
            param_group["name"]
        )
    params_to_log = {**mlp_params, **optim_additional_params}

    # Store the parameters values before the step
    before_step_data = {
        name: param.data.clone().detach() for name, param in params_to_log.items()
    }
    before_step_grad = {
        name: (param.grad.clone().detach() if param.grad is not None else None)
        for name, param in params_to_log.items()
    }

    # PERFORM THE OPTIMIZER STEP
    optimizer.step()
    log_dicts = []

    # Iterate over parameters to log information
    for name, param in params_to_log.items():
        # Skip biases (you can refine this logic if needed)
        if "bias" in name:
            continue

        cur_data = before_step_data[name]
        cur_grad = before_step_grad[name]
        # Get the update applied to the parameter
        update = param.data - cur_data

        if cur_grad is None:
            print(f"Warning: Grad is None for parameter '{name}'")
            cur_grad = torch.full_like(cur_data, torch.nan)

        # Log dictionary
        log_dicts.append(
            {
                "param_name": name,
                # Weights themselves:
                # User param_beofore_step (instead of param.data) as the update was done against it, and not against the new value..
                "data_median": torch.median(cur_data).item(),
                "data_mean": torch.mean(cur_data).item(),
                "data_std": torch.std(cur_data).item(),
                # Grads:
                "grad_median": torch.median(cur_grad).item(),
                "grad_mean": torch.mean(cur_grad).item(),
                "grad_std": torch.std(cur_grad).item(),
                # Update of weights:
                "update_median": torch.median(update).item(),
                "update_mean": torch.mean(update).item(),
                "update_std": torch.std(update).item(),
                # Update vs Weights:
                "update_vs_data_median": (torch.median(update) / torch.median(cur_data))
                .log10()
                .item(),
                "update_vs_data_mean": (torch.mean(update) / torch.mean(cur_data))
                .log10()
                .item(),
                "update_vs_data_std": (torch.std(update) / torch.std(cur_data))
                .log10()
                .item(),
            }
        )

    # To avoid later "optimizer.step()" mistakenly doing double steps:
    optimizer.zero_grad()

    return log_dicts

# --- Gaussians Optimization: Image Loss Functions ---

def loss_fn_pog(pred, target, num_of_gaussians=5):
    B, C, H, W = pred.shape
    N = num_of_gaussians
    device = pred.device
    
    # 1. Setup Sigmas and Kernel Sizes
    max_sigma = (min(H, W) / 4)
    sigmas = torch.linspace(0, max_sigma, N).to(device)
    max_k = int(2 * torch.ceil(2 * sigmas[-1]) + 1)
    
    # 2. Create the Grid for Kernels [N, max_k]
    # We create all N Gaussian 1D kernels at once
    coords = torch.arange(max_k).to(device) - (max_k - 1) / 2.
    # [N, max_k]
    grid = coords.view(1, -1).expand(N, -1) 
    sigmas_v = sigmas.view(N, 1)
    
    # Handle sigma=0 to avoid division by zero (set to very small epsilon)
    safe_sigmas = torch.where(sigmas_v == 0, torch.tensor(1e-5).to(device), sigmas_v)
    
    # Generate N Gaussian kernels
    kernels = torch.exp(-(grid**2) / (2 * safe_sigmas**2))
    # Normalize each kernel independently
    kernels = kernels / kernels.sum(dim=1, keepdim=True)
    # Force the first kernel (sigma=0) to be a perfect Dirac delta (identity)
    kernels[0, :] = 0
    kernels[0, max_k // 2] = 1

    # 3. Prepare Kernels for Grouped Conv
    # Weight shape: [Out_Channels, In_Channels/Groups, K, 1]
    # We want N * 3 channels, with groups = N * 3
    kernel_x = kernels.view(N, 1, 1, max_k).repeat(1, 3, 1, 1).view(N*3, 1, 1, max_k)
    kernel_y = kernels.view(N, 1, max_k, 1).repeat(1, 3, 1, 1).view(N*3, 1, max_k, 1)

    # 4. Prepare Inputs [B, N*3, H, W]
    # We stack the images N times to process them all at once
    inp_pred = pred.unsqueeze(1).expand(-1, N, -1, -1, -1).reshape(B, N*C, H, W)
    inp_target = target.unsqueeze(1).expand(-1, N, -1, -1, -1).reshape(B, N*C, H, W)

    # 5. Apply Convolutions (Single Pass)
    pad = max_k // 2
    
    def apply_blur(x):
        x = F.conv2d(x, kernel_x, groups=N*C, padding=(0, pad))
        x = F.conv2d(x, kernel_y, groups=N*C, padding=(pad, 0))
        return x

    pyr_pred = apply_blur(inp_pred)
    pyr_target = apply_blur(inp_target)

    return F.mse_loss(pyr_pred, pyr_target)


def loss_fn_dt_mask(pred_alpha, gt_mask, dt_fg, dt_bg):
    """Distance-transform weighted mask loss (SoftRas-style).

    Provides gradient even without spatial overlap by weighting the mask
    supervision by precomputed Euclidean distance transforms of the target.

    Args:
        pred_alpha: [1,1,H,W] predicted soft mask in [0,1]
        gt_mask:    [1,1,H,W] binary target mask
        dt_fg:      [1,1,H,W] normalized DT to nearest fg pixel (0 on fg pixels)
        dt_bg:      [1,1,H,W] normalized DT to nearest bg pixel (0 on bg pixels)
    """
    term_bg = dt_fg * pred_alpha * (1.0 - gt_mask)   # false foreground penalty
    term_fg = dt_bg * (1.0 - pred_alpha) * gt_mask    # missed foreground penalty
    return (term_bg + term_fg).mean()


def barf_w(alpha: torch.Tensor, k_idx: torch.Tensor) -> torch.Tensor:
    """
    Eq(14) from BARF, vectorized.
    alpha: scalar tensor
    k_idx: [M] float tensor (0..L-1)
    returns w: [M] in [0,1]
    """
    # t = alpha - k
    t = alpha - k_idx
    w = torch.zeros_like(t)

    # region 1: t < 0 -> 0 (already)
    # region 2: 0 <= t < 1 -> (1 - cos(pi t))/2
    mid = (t >= 0) & (t < 1)
    w[mid] = (1.0 - torch.cos(math.pi * t[mid])) * 0.5

    # region 3: t >= 1 -> 1
    w[t >= 1] = 1.0
    
    return w


def image_to_measure_sparse(img, thresh=1e-4, max_points=20000):
    B, C, H, W = img.shape
    mass2d = img.mean(dim=1)  # (B,H,W)

    # normalize per batch over all pixels (still dense)
    mass_flat = mass2d.view(B, -1).float().clamp_min(1e-12)
    mass_flat = mass_flat / mass_flat.sum(dim=1, keepdim=True)

    # coords (HW,2)
    y, x = torch.meshgrid(
        torch.linspace(0, 1, H, device=img.device),
        torch.linspace(0, 1, W, device=img.device),
        indexing="ij"
    )
    coords_hw = torch.stack([y.reshape(-1), x.reshape(-1)], dim=1)  # (HW,2)

    # pick pixels with mass > thresh
    pos_list, w_list = [], []
    for b in range(B):
        keep = mass_flat[b] > thresh
        idx = torch.nonzero(keep, as_tuple=False).squeeze(1)

        # cap points to avoid worst cases
        if idx.numel() > max_points:
            # sample proportional to mass
            probs = mass_flat[b, idx]
            probs = probs / probs.sum()
            idx = idx[torch.multinomial(probs, max_points, replacement=False)]

        pos_list.append(coords_hw[idx])
        w = mass_flat[b, idx]
        w = w / w.sum()
        w_list.append(w)

    # pad to same length for batching (GeomLoss expects consistent K)
    K = max(p.shape[0] for p in pos_list)
    pos = torch.zeros((B, K, 2), device=img.device)
    w   = torch.zeros((B, K), device=img.device)
    for b in range(B):
        k = pos_list[b].shape[0]
        pos[b, :k] = pos_list[b]
        w[b, :k] = w_list[b]
        # avoid exact zeros in padding weights (optional)
        w[b] = w[b].clamp_min(1e-12)
        w[b] = w[b] / w[b].sum()

    return pos.contiguous(), w.contiguous()


def image_to_measure(img):
    B, C, H, W = img.shape
    mass = img.reshape(B, C, -1).mean(dim=1).float()  # (B, HW)

    # If mass sums to ~0, fall back to uniform (or a tiny constant)
    s = mass.sum(dim=1, keepdim=True)
    empty = (s <= 1e-12)

    # normal case
    mass = mass.clamp_min(1e-12)
    mass = mass / mass.sum(dim=1, keepdim=True)

    # fallback: uniform over all pixels
    if empty.any():
        HW = H * W
        mass[empty.squeeze(1)] = 1.0 / HW

    y, x = torch.meshgrid(
        torch.linspace(0, 1, H, device=img.device),
        torch.linspace(0, 1, W, device=img.device),
        indexing="ij"
    )
    coords = torch.stack([y.reshape(-1), x.reshape(-1)], dim=1)      # (HW,2)
    coords = coords.unsqueeze(0).expand(B, -1, -1).contiguous()      # (B,HW,2)
    return coords, mass


class GUI:
    def __init__(self, supervision_path, target_path, final_output_path, checkpoints_path, args):
        self.args = args  # shared with the trainer's args to support in-place modification of rendering parameters.
        self.target_path = target_path
        self.final_output_path = final_output_path
        self.checkpoints_path = checkpoints_path
        self.W = args.W
        self.H = args.H
        self.cam = OrbitCamera(args.W, args.H, r=args.radius, fovy=args.fovy)

        self.seed = 0
        self.seed_everything()

        # models
        self.device = torch.device("cuda")
        self.bg_remover = None

        # Supervision Images
        n_views = getattr(args, 'n_views', None)
        image_list, selected_views = load_reconstruction_images(supervision_path, args.num_frames, n_views=n_views)
        self.selected_views = selected_views
        mask_list = None
        self.white_background = True
        
        if "Dynamic3DGaussians" in self.args.target_path: # change in gs_rendered (TODO)
            import glob
            import cv2
            # path to dataset root (you may adjust this)
            dataset_root = self.args.target_path  # or manually set
            # if target_path is .ply, go up to dataset
            if dataset_root.endswith(".ply"):
                dataset_root = os.path.dirname(dataset_root)

            # adjust if needed
            view_a = "0.0"
            self.selected_views = [view_a]
            img_dir = os.path.join(dataset_root, f"img/{view_a}")
            mask_dir = os.path.join(dataset_root, f"mask/{view_a}")

            img_paths = sorted(glob.glob(os.path.join(img_dir, "*")))
            mask_paths = sorted(glob.glob(os.path.join(mask_dir, "*")))

            assert len(img_paths) == len(mask_paths), "Mismatch images/masks"

            image_list = [img_paths]
            mask_list = [[]]
            for mpath in mask_paths:
                mask = cv2.imread(mpath, cv2.IMREAD_GRAYSCALE).astype(np.float32)
                if mask.max() > 1.0:
                    mask = mask / 255.0
                mask = (mask > 0.5).astype(np.float32)
                mask_list[0].append(mask)

            self.white_background = False

        self.num_frames = len(image_list[0])
        self.source_poses = []
        self.source_images = []
        self.source_masks = []
        self.source_dt_fg = []
        self.source_dt_bg = []
        self.source_time = []
        self.load_views(
            self.selected_views, mask_list, image_list,
            self.source_poses, self.source_images, self.source_masks, self.source_time,
            dt_fg_list=self.source_dt_fg, dt_bg_list=self.source_dt_bg,
        ) # Source

        # renderer
        self.renderer = Renderer(
            sh_degree=self.args.sh_degree,
            override_deformation_rotation=args.override_deformation_rotation,
            white_background=self.white_background
        )
        self.test_renderer = Renderer(
            sh_degree=self.args.sh_degree,
            override_deformation_rotation=args.override_deformation_rotation
        )

        # training stuff
        self.argsimizer = None
        self.step = 0
        self.train_steps = 1  # steps per rendering loop
        self.stage = "s1"

        if self.args.train_dynamic:
            # override if provide a checkpoint
            if self.args.load_stage == "s1":
                save_path = os.path.join(
                    self.final_output_path, "s1/point_cloud.ply"
                )
                g = self.renderer.gaussians
                g.load_ply(save_path)
                self.renderer.initialize(
                    num_pts=g._xyz.shape[0], num_cpts=g._xyz.shape[0]
                )
            else:
                # initialize gaussians to a blob
                self.renderer.initialize(
                    num_pts=self.args.num_cpts, num_cpts=self.args.num_cpts
                )

        self.chamferDist = ChamferDistance()
        self.cpts_s1 = []

        self.lpips = LearnedPerceptualImagePatchSimilarity(normalize=True).to(
            self.device
        )
        self.low_pass_filter = T.GaussianBlur(
            kernel_size=args.low_pass_kernel, sigma=args.low_pass_sigma
        ).to(self.device)

        self.num_bands = self.args.num_bands
        self.full_freqs = self.build_full_grid(K=self.num_bands, device="cuda")  # create once
        self.band_long, self.k_idx, self.inv_sqrt_count, self.L = self.precompute_radial_bands()

        self.full_freqs = self.full_freqs.to(self.device)
        self.k_idx = self.k_idx.to(self.device)
        self.inv_sqrt_count = self.inv_sqrt_count.to(self.device)

        ys = torch.linspace(-1, 1, self.args.ref_size, device=self.device)
        xs = torch.linspace(-1, 1, self.args.ref_size, device=self.device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
        coords = torch.stack([grid_x, grid_y], dim=-1).float().view(-1,2)           # [HW,2]
        self.coords = coords.unsqueeze(0).expand(1, -1, -1)  

    def build_full_grid(self, K=12, device="cpu"):
        freqs = []
        # vals = list(range(-K, K+1, 1))
        vals = list(range(K+1))
        for kx in vals:
            for ky in vals:
                if kx==0 and ky==0: continue
                if self.args.basis_func == 0:
                    freqs.append((kx, ky))
                else:
                    freqs.append((2**kx, 2**ky))
        return torch.tensor(freqs, dtype=torch.float32, device=device)   # [M,2]

    @torch.no_grad()
    def precompute_radial_bands(self):
        """
        Precompute band index and per-band counts for radial banding.
        full_freqs: [M,2] float or long on CPU/GPU
        returns:
        band_long: [M] int64 in 1..max_band
        k_idx: [M] float32 in 0..L-1
        inv_sqrt_count: [M] float32 = 1/sqrt(N_band) for per-band norm
        L: int (number of bands)
        """
        if self.args.num_band_c == 0:
            r = torch.sqrt((self.full_freqs.float() ** 2).sum(dim=1))
        else:
            r = torch.max(self.full_freqs.float(), dim=1)[0]

        band_long = torch.floor(r).clamp(min=1).to(torch.long)  # 1..max_band
        max_band = int(band_long.max().item())
        L = max_band
        k_idx = (band_long - 1).to(torch.float32)               # 0..L-1
        counts = torch.bincount(band_long, minlength=max_band + 1).float().to(self.device)
        inv_sqrt_count = 1.0 / torch.sqrt(counts[band_long].clamp_min(1.0))
        return band_long, k_idx, inv_sqrt_count, L

    def get_active_freq_basis_barf(self, step: int,
                                   total_steps: int,
                                   device: str = "cuda",
                                   schedule: str = "two_phase",
                                   split: float = 0.6,
                                   p_hi: float = 3.0,
                                   per_band_norm: bool = True):
        """
        Returns:
        basis: [M,2] (full grid)
        weights: [M] (BARF weights * optional per-band norm)
        """
        basis = self.full_freqs#.to(device)
        k_idx_local = self.k_idx#.to(device)
        inv_local = self.inv_sqrt_count#.to(device)

        # Warmup: Hold alpha=0 for 20% of steps to ensure coarse alignment
        warmup_steps = int(total_steps * self.args.warmup)

        
        start_alpha = 1 if warmup_steps else 0.0  # can be ower than 1
        if step < warmup_steps: # Phase 1: Gradually fade in frequencies up to maxv
            ratio = step / max(1, warmup_steps)
            alpha_val = ratio * start_alpha
        else: # Phase 2: Interpolate from maxv to the total number of bands (L)
            eff_step = step - warmup_steps
            eff_total = max(1, total_steps - warmup_steps)
            t = (eff_step / eff_total)           
            alpha_val = start_alpha + t * (float(self.L) - start_alpha)

        alpha = torch.tensor(alpha_val, device=device, dtype=torch.float32)
        w = barf_w(alpha, k_idx_local)  # [M]
        
        if per_band_norm:
            w = w * inv_local
        return basis, w

    def seed_everything(self):
        try:
            seed = int(self.seed)
        except:
            print("Seed is not a number, generating a random one")
            seed = np.random.randint(0, 1000000)

        os.environ["PYTHONHASHSEED"] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        # torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.benchmark = False
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        # torch.use_deterministic_algorithms(True) # RuntimeError: reflection_pad2d_backward_cuda does not have a deterministic implementation

        self.last_seed = seed

    def load_views(self,
                selected_views, mask_list, image_list,
                poses_list, images_list, masks_list, time_list,
                dt_fg_list=None, dt_bg_list=None,
                ):
        for i, v_angle_str in enumerate(selected_views):
            v_angle = float(v_angle_str)
            v_pose = orbit_camera(0, v_angle, self.args.radius)
            cur_images = []
            cur_masks = []
            cur_dt_fg = []
            cur_dt_bg = []
            cur_time = []

            for j in range(self.num_frames):
                mask, image = load_and_preprocess_input(image_list[i][j], self.args.W, self.args.H, self.args.ref_size)
                # mask, image = load_and_preprocess_input(image_list[i][j], self.args.W, self.args.H, self.img_w, self.img_h)
                image = image.to(self.device)

                if mask_list is not None:
                    # mask = torch.tensor(mask_list[i][j], device=self.device, dtype=mask.dtype).unsqueeze(0).unsqueeze(0)                    
                    mask_np = mask_list[i][j]
                    mask = torch.tensor(
                        mask_np,
                        device=self.device,
                        dtype=torch.float32
                    ).unsqueeze(0).unsqueeze(0)

                    # match the already-preprocessed image size: [1, 3, ref_size, ref_size]
                    mask = F.interpolate(
                        mask,
                        size=image.shape[-2:],
                        mode="nearest",
                    )                    
                    if self.white_background:
                        image = image * mask + (1 - mask)
                    else:
                        image = image * mask
                else:
                    mask = mask.to(self.device)

                if dt_fg_list is not None:
                    # Threshold to binary: sc4d masks come from bilinear-interpolated alpha so
                    # they may have intermediate float values; gart masks are already 0/1.
                    mask_np = (mask[0, 0].cpu().numpy() > 0.5).astype(np.float32)
                    if mask_np.max() > 0 and mask_np.min() < 1:
                        dt_fg_np = distance_transform_edt(1.0 - mask_np).astype(np.float32)
                        dt_bg_np = distance_transform_edt(mask_np).astype(np.float32)
                    else:
                        dt_fg_np = np.zeros_like(mask_np)
                        dt_bg_np = np.zeros_like(mask_np)
                    dt_fg_np /= (dt_fg_np.max() + 1e-6)
                    dt_bg_np /= (dt_bg_np.max() + 1e-6)
                    cur_dt_fg.append(torch.from_numpy(dt_fg_np).unsqueeze(0).unsqueeze(0).to(self.device))
                    cur_dt_bg.append(torch.from_numpy(dt_bg_np).unsqueeze(0).unsqueeze(0).to(self.device))
                cur_images.append(image)
                cur_masks.append(mask)
                cur_time.append(j / self.num_frames)

            poses_list.append(ViewPose(v_angle, v_pose))
            images_list.append(cur_images)
            masks_list.append(cur_masks)
            time_list.append(cur_time)
            if dt_fg_list is not None and cur_dt_fg:
                dt_fg_list.append(cur_dt_fg)
                dt_bg_list.append(cur_dt_bg)


    def prepare_train_s1(self):
        self.step = 0
        self.stage = "s1"
        # setup training
        self.renderer.gaussians.training_setup(self.args)
        # do not do progressive sh-level
        self.renderer.gaussians.active_sh_degree = self.renderer.gaussians.max_sh_degree
        self.optimizer = self.renderer.gaussians.optimizer
        self.init_control_points_and_optimizer()

        # Do not optimize over the canonical control points (TODO remove from the optimizers instead of this patch here. But for now we keep it in case we will want to optimize over c_xyz later)
        if self.stage == "s1":
            for param_group in self.optimizer.param_groups:
                if param_group["name"] in [
                    "c_xyz",
                    "xyz",
                ]:  # probably can change 'in ["c_xyz", "xyz"]' to '="xyz"'
                    param_group["lr"] = 0.0

    def init_global_from_gart_npz_frame0(self, npz_path, device="cuda"):
        pred = dict(np.load(npz_path, allow_pickle=True))

        # --- GART root pose (object -> camera) ---
        t_root = pred["pred_trans"][0].astype(np.float32)      # (3,)
        R_root = pred["pred_pose"][0, 0].astype(np.float32)    # (3,3)

        # --- Load Gaussian centroid (canonical space) ---
        from plyfile import PlyData
        ply = PlyData.read(self.target_path)
        v = ply["vertex"]
        xyz = np.vstack([v["x"], v["y"], v["z"]]).T.astype(np.float32)
        gauss_center = xyz.mean(axis=0)                         # (3,)

        # --- Convert to torch ---
        R_root_t = torch.from_numpy(R_root).to(device)          # (3,3)
        gauss_center_t = torch.from_numpy(gauss_center).to(device)
        t_root_t = torch.from_numpy(t_root).to(device)

        # --- IMPORTANT: center Gaussians before applying translation ---
        t_corrected = t_root_t - R_root_t @ gauss_center_t

        # --- Convert rotation to quaternion ---
        q_root = matrix_to_quaternion(R_root_t[None])[0]        # (4,)

        # --- Apply as global rigid transform ---
        with torch.no_grad():
            self.renderer.gaussians._global_q.copy_(q_root)
            self.renderer.gaussians._global_t.copy_(t_corrected)

        print("Initialized global transform from GART frame0:")
        print("  q =", q_root.detach().cpu().numpy())
        print("  t =", t_corrected.detach().cpu().numpy())

        return q_root.detach().cpu().numpy(), t_corrected.detach().cpu().numpy()


    def init_control_points_and_optimizer(self):
        g = self.renderer.gaussians
        g.load_ply(self.target_path)
        g.max_radii2D = torch.zeros(
            (g.get_xyz.shape[0]), device="cuda"
        )  # fill since it isn't filled by default and is kept with the GUI.init() initialization
        # Optimizer initialization:
        g.training_setup(self.args)
        self.optimizer = self.renderer.gaussians.optimizer
        # Now FPS
        self.FPS(num_pts=self.args.num_cpts)

    def init_object(self, g):
        num_cp = g._xyz.shape[0]
        pretrained_object = self.pretrained_renderer.gaussians
        pretrained_object.load_ply(self.target_path)
        random_idx = torch.randperm(pretrained_object._xyz.shape[0])[:num_cp]
        new_cp = pretrained_object._xyz[random_idx]

        with torch.no_grad():
            g._c_xyz.copy_(new_cp)
            g._scaling.copy_(g._r.expand_as(g._xyz))
            g._c_radius.copy_(g._r.expand_as(g._c_radius))

        return g

    def init_object_around_cpts(self):
        g_cpts_only = self.renderer.gaussians
        with torch.no_grad():
            g_cpts_only._c_xyz.copy_(g_cpts_only._xyz)
            g_cpts_only._c_radius.copy_(g_cpts_only._r)

        g_cpts_only.load_ply(self.target_path)
        g_intialized_around_cpts = g_cpts_only
        return g_intialized_around_cpts

    def prepare_train_s2(self):
        self.stage = "s2"
        self.step = 0
        g = self.init_object_around_cpts()

        # Apply spatial shift if specified
        if hasattr(self.args, 'init_spatial_shift') and self.args.init_spatial_shift is not None:
            shift_cfg  = self.args.init_spatial_shift
            shift_tensor = torch.tensor(list(shift_cfg), device=g._xyz.device, dtype=g._xyz.dtype)
            # Handle different input formats (list, tuple, or OmegaConf ListConfig)
            
            # --- Backward compatible: if user passes a plain 3-vector, treat as absolute ---
            if not self.args.shift_bb_p:
                # if isinstance(shift_cfg, (list, tuple)) or (hasattr(shift_cfg, "__len__") and len(shift_cfg) == 3):                
                with torch.no_grad():
                    g._xyz += shift_tensor
                    g._c_xyz += shift_tensor
            else: # --- New: BB-proportional shift ---
                # Parse config
                # scale = 0.4   # fraction of bbox size
                dir_t = shift_tensor
                dir_t = dir_t / (dir_t.norm() + 1e-12)
                # Compute bbox size from current points (canonical object space)
                xyz = g._xyz
                xyz_min = xyz.min(dim=0).values
                xyz_max = xyz.max(dim=0).values
                extent = (xyz_max - xyz_min).clamp_min(1e-12)  # (3,)
                # bb_size = extent.norm()          # diagonal length
                bb_size = extent.max()           # longest side
                # bb_size = extent.mean()          # average side
                # shift_tensor_bb = (scale * bb_size) * dir_t
                shift_tensor_bb = (bb_size * 0.5) * dir_t
                with torch.no_grad():
                    g._xyz += shift_tensor_bb
                    g._c_xyz += shift_tensor_bb

        # update training
        self.renderer.gaussians.training_setup(self.args)
        self.renderer.gaussians.active_sh_degree = self.renderer.gaussians.max_sh_degree

        # Like in scgs, arap_deform.py: 48
        trajectory = self.renderer.gaussians._c_xyz[:, None].repeat(
            1, 16, 1
        )  # mimic trajectory from scgs when no time deformation is applied. Do it only to stay as close as possible to scgs, I think it is relevant because of the radius.
        node_radius = torch.full((self.renderer.gaussians._c_xyz.shape[0],), 0.1205)
        self.renderer.gaussians.c_nn_K = 16
        ii_c, jj_c, nn_c, weight_c = cal_connectivity_from_points(
            self.renderer.gaussians._c_xyz,
            0.1715,
            self.renderer.gaussians.c_nn_K,
            trajectory=trajectory,
            node_radius=node_radius,
        )
        self.renderer.gaussians.ii_c = ii_c
        self.renderer.gaussians.jj_c = jj_c
        self.renderer.gaussians.nn_c = nn_c
        self.renderer.gaussians.weight_c = weight_c

        self.optimizer = self.renderer.gaussians.optimizer

        g._r = torch.tensor([], device="cuda")
        for i in reversed(range(len(self.optimizer.param_groups))):
            param_group = self.optimizer.param_groups[i]
            if param_group["name"] not in ["deform", "deform_rot"]:
                self.optimizer.param_groups.pop(i)

        # self.test_cpts(test_stage=self.stage, render_type="fixed")

    def get_global_step(self):
        return self.step + (0 if self.stage == "s1" else self.args.iters_s1)

    def train_step(self, i):
        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)
        starter.record()

        # if self.stage == "s1" and self.step == self.args.FPS_iter:
        #     self.FPS(num_pts=self.args.num_cpts)

        if self.stage == "s2" and self.step == 0:
            c_means3D = self.renderer.gaussians._c_xyz

            # Here we assume all the different views are with the same frames number
            for t in self.source_time[0]:
                means3D_deform, _ = self.renderer.gaussians._timenet(c_means3D, t)
                self.cpts_s1.append(c_means3D + means3D_deform)

        for _ in range(self.train_steps):

            self.step += 1
            log_dict = {}

            if self.stage == "s1":
                iters = self.args.iters_s1
            elif self.stage == "s2":
                iters = self.args.iters_s2
            else:
                assert ValueError(
                    "Video-to-4D generation of SC4D only contain two stages!!!"
                )
            step_ratio = self.step / iters

            self.renderer.gaussians.update_learning_rate(self.step, self.stage)

            # find knn
            if self.stage >= "s2":
                # Currently we re-run it every step and it isn't necessary. If we will optimize over the gaussians themselves (and not only the timenet) during s2 then this line can be significant
                self.find_knn(g=self.renderer.gaussians, k=self.args.knn_k)

            loss = 0

            # random reference view and frame index
            v_idx = np.random.randint(0, len(self.source_poses))
            v_angle = self.selected_views[v_idx] #  self.source_poses[v_idx]
            max_f_idx = int(
                len(self.source_images[v_idx])
                * min(self.get_global_step() / float(self.args.all_frames_steps), 1)
            )  # gradually advance in frames over the training in case of onyl stage 2 training.
            
            f_idx = np.random.randint(0, max_f_idx) if max_f_idx > 0 else 0

            self.cur_pose = self.source_poses[v_idx].pose
            self.cur_pose_angle = self.source_poses[v_idx].view_angle

            self.input_img_torch = self.source_images[v_idx][f_idx]
            self.input_mask_torch = self.source_masks[v_idx][f_idx]

            if self.source_dt_fg:
                self.input_dt_fg_torch = self.source_dt_fg[v_idx][f_idx]
                self.input_dt_bg_torch = self.source_dt_bg[v_idx][f_idx]

            self.timestamp = self.source_time[v_idx][f_idx]

            if self.stage == "s2":
                # used later for the "gaussian alignment" loss
                self.cpts_ori = self.cpts_s1[f_idx]

            if "Dynamic3DGaussians" in self.args.target_path:
                # img_w, img_h = 640, 360
                img_w, img_h = 512, 512
                fovy = 0.637
                fovx = 1.062
                cur_cam = MiniCam(
                    self.cur_pose,
                    img_w,
                    img_h,
                    fovy,
                    fovx,
                    0.01,
                    100.0,
                )
            else:
                img_w, img_h = 512, 512
                ### known view
                cur_cam = MiniCam(
                    self.cur_pose,
                    img_w,
                    img_h,
                    self.cam.fovy,
                    self.cam.fovx,
                    self.cam.near,
                    self.cam.far,
                )
            # ---------------------------------------------------------------------------
            out = self.renderer.render(
                cur_cam, time=self.timestamp, stage=self.stage
            )
            # image loss
            image = out["image"].unsqueeze(0)  # [1, 3, H, W] in [0, 1]
            input_img_torch = F.interpolate(
                self.input_img_torch,
                (img_w, img_h),
                mode="bilinear",
                align_corners=False,
            )

            gt = input_img_torch.clamp(0,1)
            pred = image.clamp(0,1)
            gt_mask = self.input_mask_torch
            pred_alpha = out["alpha"].unsqueeze(1)

            if self.args.image_loss_type == 'pixel':
                if self.args.lpips_phase == 1:
                    image_loss = self.args.lpips_phase_lambda * self.get_lpips_loss(pred, gt)
                    log_dict["loss/lpips"] = image_loss.item() 
                else:
                    image_loss = self.get_pixel_loss(pred_alpha, gt_mask, pred, gt)
                    log_dict["loss/pixel"] = image_loss.item() 
            
            elif self.args.image_loss_type == 'pog': # Pyramid Of Gaussians
                #print(image.shape, input_img_torch.shape) [1, 3, 512, 512]
                num_of_gaussians = 5 # Todo: move to config
                image_loss = loss_fn_pog(image, input_img_torch, num_of_gaussians=num_of_gaussians)
                log_dict["loss/pog"] = image_loss.item()

            elif self.args.image_loss_type == 'dt_mask': # Distance-Transform Weighted Mask Loss
                image_loss = self.get_dt_mask_loss(pred_alpha, gt_mask, pred, gt)
                log_dict["loss/dt_mask"] = image_loss.item()

            elif self.args.image_loss_type == 'spectral':
                if self.step < self.args.add_pixel_loss:
                    loss_spectral = self.get_spectral_loss(pred_alpha, gt_mask, pred, gt)
                    image_loss = loss_spectral
                    log_dict["loss/spectral"] = loss_spectral.item()
                else:
                    if self.args.lpips_phase == 1:
                        image_loss = self.args.lpips_phase_lambda * self.get_lpips_loss(pred, gt)
                        log_dict["loss/lpips"] = image_loss.item() 
                    else:
                        loss_pixel = self.get_pixel_loss(pred_alpha, gt_mask, pred, gt)
                        # image_loss += loss_pixel
                        image_loss = loss_pixel
                        log_dict["loss/pixel"] = loss_pixel.item() 

            image_loss = self.args.lambda_image * image_loss
            loss = loss + image_loss
            log_dict["loss/image"] = image_loss.item()

            # mask loss
            mask = out["alpha"].unsqueeze(0)  # [1, 1, H, W] in [0, 1]
            input_mask_torch = F.interpolate(
                self.input_mask_torch,
                (img_w, img_h),
                mode="bilinear",
                align_corners=False,
            )

            mask_loss = self.args.lambda_mask * F.mse_loss(mask, input_mask_torch)
            loss = loss + mask_loss
            log_dict["loss/mask"] = mask_loss.item()

            # lpips loss
            if self.args.lambda_lpips > 0:
                lpips_loss = self.args.lambda_lpips * self.lpips(image, input_img_torch)
            else:
                lpips_loss = torch.tensor(0.0, device=image.device)
            loss = loss + lpips_loss
            log_dict["loss/lpips"] = lpips_loss.item()

            # low_freq_motion loss
            low_pass_filtered_pred = self.low_pass_filter(image)
            low_pass_filtered_gt = self.low_pass_filter(input_img_torch)
            if self.args.lambda_low_freq_motion > 0:
                diff_func = (
                    self.lpips
                    if self.args.diff_func_low_freq_motion == "lpips"
                    else F.mse_loss
                )                
                low_freq_motion_loss = self.args.lambda_low_freq_motion * diff_func(
                    low_pass_filtered_pred, low_pass_filtered_gt
                )
            else:
                low_freq_motion_loss = torch.tensor(0.0, device=image.device)
            loss += low_freq_motion_loss
            log_dict["loss/low_freq_motion"] = low_freq_motion_loss.item()

            if self.args.use_arap and self.stage == "s2":  # and self.step < 2000:
                loss_arap, conns = self.renderer.arap_loss_v2(stage=self.stage)
                arap_loss_weighted = self.args.lambda_arap * loss_arap
                loss += arap_loss_weighted
                log_dict["loss/arap"] = arap_loss_weighted.item()

            with torch.no_grad():
                if (
                    self.args.do_inference
                    and self.step % self.args.check_inter == 0
                ):
                    self.test_quick(render_type=self.args.render_type, v_angle=int(float(v_angle)))

            # optimize step
            loss.backward()
            # torch.nn.utils.clip_grad_norm_(self.renderer.gaussians._timenet.parameters(), 1.0)

            log_dict["f_idx"] = f_idx
            log_dict["pose"] = self.source_poses[v_idx].view_angle
            log_dict["loss/total"] = loss.item()

            # Logs:
            if self.args.report_to_wandb:
                # Loss
                wandb.log(log_dict, step=self.get_global_step())

            # Log things that are quick to log
            if self.step == 1 or (((self.step - 1) % self.args.log_quick_iters == 0) or (self.step == iters)):
                # Gradients
                grads_log_dicts = optimizer_step_and_log_grads(
                    self.renderer.gaussians._timenet, self.optimizer
                )
                if self.args.report_to_wandb:
                    grad_table = None
                    dict_cols = sorted(list(grads_log_dicts[0].keys()))
                    if grad_table is None:
                        grad_table = wandb.Table(columns=["step"] + dict_cols)
                    for grads_dict in grads_log_dicts:
                        grad_table.add_data(
                            *(
                                [self.get_global_step()]
                                + [grads_dict.get(k, None) for k in dict_cols]
                            )
                        )
                    wandb.log({"grad_table": grad_table}, step=self.get_global_step())

                if self.args.only_quick_final_test:
                    print("Skipping gt_vs_pred visualiztion because --only_quick_final_test is set.")
                
                if self.step == 1 or (not self.args.only_quick_final_test):
                # else:
                    if self.step == 1: # save init pose
                        init_pred_output_path = os.path.join(self.final_output_path, "init_pose_pred.png")
                        save_img = image * mask + (1-mask)
                        img_uint8 = (save_img.squeeze(0).permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)
                        imageio.imwrite(init_pred_output_path, img_uint8)

                    # Supervision Vs Predicted Visually
                    savename = "gt_vs_pred"
                    gt_vs_pred_output_path = os.path.join(
                        self.final_output_path,
                        "{}_step_{}.png".format(savename, self.get_global_step()),
                    )
                    save_concatenated_images(
                        [
                            input_img_torch,
                            image,
                            input_mask_torch,
                            mask,
                            low_pass_filtered_gt,
                            low_pass_filtered_pred,
                        ],
                        output_path=gt_vs_pred_output_path,
                    )
                    if self.args.report_to_wandb:
                        wandb.log(
                            {savename: wandb.Image(gt_vs_pred_output_path)},
                            step=self.get_global_step(),
                        )
                    print("Saved {}".format(gt_vs_pred_output_path))

            self.optimizer.step()  # if ran "optimizer_step_and_log_grads" before, won't make an effect
            self.optimizer.zero_grad()

            if (
                self.step % self.args.save_inter == 0
                or
                # next step we will FPS the point cloud
                self.stage == "s1"
                and self.step == self.args.FPS_iter - 1
            ):
                save_path = os.path.join(
                    self.final_output_path, "checkpoints", self.stage
                )
                path2 = (
                    os.path.join(save_path, "point_cloud_c_{}.ply".format(self.step))
                    if self.stage >= "s2"
                    else None
                )
        ender.record()
        torch.cuda.synchronize()
        t = starter.elapsed_time(ender)

    def get_lpips_loss(self, pred, gt):
        return self.lpips(pred, gt)
    
    def get_pixel_loss(self, pred_alpha, gt_mask, pred, gt):
        bce = F.binary_cross_entropy(pred_alpha, gt_mask)
        L_alpha = self.args.lambda_bce * bce
        L_pix = nn.MSELoss()(pred, gt)

        if self.args.pixel_ablation == 0: # only MSE
            loss_pixel = L_pix
        elif self.args.pixel_ablation == 1: # MSE + masked MSE
            L_pix += nn.MSELoss()(pred*pred_alpha.detach(), gt*gt_mask)
            loss_pixel = L_pix
        elif self.args.pixel_ablation == 2: # MSE + bce
            loss_pixel = L_pix + L_alpha
        elif self.args.pixel_ablation == 3: # full (MSE + masked MSE + bce)
            L_pix += nn.MSELoss()(pred*pred_alpha.detach(), gt*gt_mask)
            loss_pixel = L_pix + L_alpha
        
        return loss_pixel    

    def get_dt_mask_loss(self, pred_alpha, gt_mask, pred, gt):
        h, w = pred_alpha.shape[-2:]
        dt_fg = F.interpolate(self.input_dt_fg_torch, (h, w), mode='bilinear', align_corners=False)
        dt_bg = F.interpolate(self.input_dt_bg_torch, (h, w), mode='bilinear', align_corners=False)
        gt_mask_r = F.interpolate(gt_mask, (h, w), mode='bilinear', align_corners=False)
        L_dt = loss_fn_dt_mask(pred_alpha, gt_mask_r, dt_fg, dt_bg)
        L_pix = nn.MSELoss()(pred, gt)
        return L_dt + L_pix

    def get_spectral_loss(self, pred_alpha, gt_mask, pred, gt):
        basis, weights = self.get_active_freq_basis_barf(self.step,
                                                         self.args.add_pixel_loss,
                                                         schedule="linear",
                                                         per_band_norm=self.args.per_band_norm)
 
        target_spec = self.compute_spectral_coeff(gt_mask, basis, weights).detach()
        pred_spec = self.compute_spectral_coeff(pred_alpha, basis, weights)
        # spectral_mask = nn.MSELoss()(pred_spec, target_spec)
        spectral_mask = torch.mean(torch.abs(pred_spec - target_spec))
        
        if not self.args.rgb_spec:
            target_spec_r = self.compute_spectral_coeff(gt, basis, weights).detach()
            pred_spec_r = self.compute_spectral_coeff(pred, basis, weights)
            # spectral_rgb = nn.MSELoss()(pred_spec_r, target_spec_r)
            spectral_rgb = torch.mean(torch.abs(pred_spec_r - target_spec_r))
        else:
            def compute_rgb_spectral(image, basis, weights, detach=0):
                spec_r = self.compute_spectral_coeff(image[:,0:1], basis, weights)
                spec_g = self.compute_spectral_coeff(image[:,1:2], basis, weights)
                spec_b = self.compute_spectral_coeff(image[:,2:3], basis, weights)
                if detach == 1:
                    return spec_r.detach(), spec_g.detach(), spec_b.detach()
                else:
                    return spec_r, spec_g, spec_b
            def compute_diff_spectral(a, b):
                return nn.L1Loss()(a[0], b[0]) + nn.L1Loss()(a[1], b[1]) + nn.L1Loss()(a[2], b[2])

            target_spec_r = compute_rgb_spectral(gt, basis, weights, detach=1)
            pred_spec_r = compute_rgb_spectral(pred, basis, weights)
            spectral_rgb = compute_diff_spectral(pred_spec_r, target_spec_r)

        spectral_loss = self.args.lambda_spec_mask * spectral_mask + spectral_rgb
        # --------------------------------------------------------------------
        return spectral_loss

    def compute_spectral_coeff(self, image, freq_basis_local, freq_weights=None):
        B, _, h, w = image.shape
        # mass = image
        mass = (image.mean(dim=1).clamp(0,1))
        mass = mass / (h*w) #(s + 1e-6)
        mass_flat = mass.reshape(B, -1, 1)                                  # [B,HW,1]

        args = self.coords @ freq_basis_local.T                                  # [B,HW,M]
        cos_m = (mass_flat * torch.cos(self.args.coeff_factor*torch.pi*args)).sum(dim=1)         # [B,M]
        sin_m = (mass_flat * torch.sin(self.args.coeff_factor*torch.pi*args)).sum(dim=1)         # [B,M]

        spec = torch.cat([cos_m, sin_m], dim=1)                              # [B,2M]
        if freq_weights is not None:
            w = torch.cat([freq_weights, freq_weights], dim=0)[None, :]
            spec = spec * w
        return spec

    def find_knn(self, g, k=4):
        control_pts = g._c_xyz.detach()
        gaussian_pts = g._xyz.detach()
        knn = KNN(k=k, transpose_mode=True)
        dist, indx = knn(
            control_pts.unsqueeze(0), gaussian_pts.unsqueeze(0)
        )  # 32 x 50 x 10
        dist, indx = dist[0], indx[0]
        g.neighbor_dists = dist
        g.neighbor_indices = indx

    def FPS(self, num_pts):
        g = self.renderer.gaussians
        _, idxs = ops.sample_farthest_points(points=g._xyz.unsqueeze(0), K=num_pts)
        idxs = idxs[0]
        mask_to_prune = torch.ones_like(g._xyz, dtype=torch.bool)[:, 0]
        mask_to_prune[idxs] = False
        g.prune_points(mask_to_prune)

    def load_model(self, g):
        load_stage = self.args.load_stage or self.args.test_stage
        path1 = os.path.join(self.checkpoints_path, "point_cloud.ply")
        path2 = os.path.join(self.checkpoints_path, "point_cloud_c.ply")

        model_dir = self.checkpoints_path
        if self.args.test_step:
            path1 = path1.split(".")[0] + "_{}".format(self.args.test_step) + ".ply"
            if test_stage > "s1":
                path2 = path2.split(".")[0] + "_{}".format(self.args.test_step) + ".ply"
        if load_stage < "s2":
            path2 = None
        g.load_ply(path1, path2)
        g.load_model(model_dir, self.args.test_step)

    def test_quick(self, test_cpts=False, render_type="fixed", v_angle=0):
        video_save_dir = self.args.output_path
        if not os.path.exists(video_save_dir):
            os.makedirs(video_save_dir)
        frames_0 = []
        frames_0_subsampled = []
        frames_90 = []
        init_ver = 0
        if test_cpts:
            self.test_cpts(test_stage=self.stage, render_type=render_type)
        for i in range(self.num_frames):
            pose = orbit_camera(0, init_ver, self.args.radius)
            cur_cam = MiniCam(
                pose,
                self.W,
                self.H,
                self.cam.fovy,
                self.cam.fovx,
                self.cam.near,
                self.cam.far,
            )
            out = self.renderer.render(cur_cam, time=i / self.num_frames, stage=self.stage)
            img = out["image"].detach().cpu().permute(1, 2, 0).numpy() * 255
            img = img.astype("uint8")
            frames_0.append(img)
        # compose video

        save_visualization_video(frames_0, self.final_output_path, "render", self.get_global_step(), fps=self.args.fps_save, report_to_wandb=self.args.report_to_wandb)

        # Now for 90 degrees, for animals mainly
        for i in range(self.num_frames):
            pose = orbit_camera(0, 90, self.args.radius)
            cur_cam = MiniCam(
                pose,
                self.W,
                self.H,
                self.cam.fovy,
                self.cam.fovx,
                self.cam.near,
                self.cam.far,
            )
            out = self.renderer.render(cur_cam, time=i / self.num_frames, stage=self.stage)
            img = out["image"].detach().cpu().permute(1, 2, 0).numpy() * 255
            img = img.astype("uint8")
            frames_90.append(img)
        # compose video
        save_visualization_video(frames_90, self.final_output_path, "render_90", self.get_global_step(), fps=self.args.fps_save, report_to_wandb=self.args.report_to_wandb)
        
    def test_cpts(self, test_stage="s1", render_type="fixed", sh_degree=0):
        if self.args.only_quick_final_test:
            print("Skipping test cpts because --only_quick_final_test is set.")
            return
        renderer = Renderer(sh_degree=sh_degree)
        if test_stage > "s1":
            renderer.initialize(num_pts=self.renderer.gaussians._c_xyz.shape[0])
            renderer.gaussians._xyz = self.renderer.gaussians._c_xyz
        else:
            renderer.initialize(num_pts=self.renderer.gaussians._xyz.shape[0])
            renderer.gaussians._xyz = self.renderer.gaussians._xyz
        renderer.gaussians._r = (
            torch.ones((1), device="cuda", requires_grad=True) * -5.0
        )
        renderer.gaussians._timenet = self.renderer.gaussians._timenet
        num_pts = renderer.gaussians._xyz.shape[0]
        device = renderer.gaussians._xyz.device
        renderer.gaussians._scaling = (
            torch.ones((num_pts, 3), device=device, requires_grad=True) * -5.0
        )
        renderer.gaussians._opacity = (
            torch.ones((num_pts, 1), device=device, requires_grad=True) * 2.0
        )
        color = torch.ones((num_pts, 3), device=device) * 0.1
        frames_0, frames_90 = [], []
        init_ver = 0
        ###
        cpts_tra = 0
        for i in range(32):
            pose_0 = orbit_camera(0, 0, self.args.radius)
            pose_90 = orbit_camera(0, 90, self.args.radius)
            cam_0 = MiniCam(
                pose_0,
                self.W,
                self.H,
                self.cam.fovy,
                self.cam.fovx,
                self.cam.near,
                self.cam.far,
            )
            cam_90 = MiniCam(
                pose_90,
                self.W,
                self.H,
                self.cam.fovy,
                self.cam.fovx,
                self.cam.near,
                self.cam.far,
            )
            out_0 = renderer.render(
                cam_0, override_color=color, time=i / 32, stage="s1"
            )
            out_90 = renderer.render(
                cam_90, override_color=color, time=i / 32, stage="s1"
            )
            img_0 = out_0["image"].detach().cpu().permute(1, 2, 0).numpy() * 255
            img_0 = img_0.astype("uint8")
            frames_0.append(img_0)
            img_90 = out_90["image"].detach().cpu().permute(1, 2, 0).numpy() * 255
            img_90 = img_90.astype("uint8")
            frames_90.append(img_90)

            ###
            if i == 0:
                cpts_tmp = out_0["cpts_t"]
            cpts_t = out_0["cpts_t"]
            cpts_tra += torch.dist(cpts_t, cpts_tmp, p=2)
            cpts_tmp = cpts_t
        print("cpts average moving length: ", cpts_tra.item())
        if self.args.report_to_wandb:
            wandb.log(
                {"cpts_average_moving_length": cpts_tra.item()},
                step=self.get_global_step(),
            )
        ###

        save_visualization_video(frames_0, self.final_output_path, "cpts_fixed", self.get_global_step(), fps=self.args.fps_save, report_to_wandb=self.args.report_to_wandb)
        save_visualization_video(frames_90, self.final_output_path, "cpts_fixed_90", self.get_global_step(), fps=self.args.fps_save, report_to_wandb=self.args.report_to_wandb)


    def test(self, test_cpts=True, render_type="fixed", save_ply_path=None):
        video_save_dir = self.args.output_path
        test_stage = self.args.test_stage
        if not os.path.exists(video_save_dir):
            os.makedirs(video_save_dir)
        fixed_frames = []
        g = self.renderer.gaussians
        self.load_model(g=g)
        if test_stage >= "s2":
            self.find_knn(g, k=self.args.knn_k)
        if test_cpts:
            self.test_cpts(test_stage=self.args.test_stage, render_type=render_type)
        for i in range(32):
            fixed_azi = self.args.test_azi
            circle_azi = 360 / 32 * i
            fixed_pose = orbit_camera(0, fixed_azi, self.args.radius)
            circle_pose = orbit_camera(0, circle_azi, self.args.radius)
            fixed_cur_cam = MiniCam(
                fixed_pose,
                self.W,
                self.H,
                self.cam.fovy,
                self.cam.fovx,
                self.cam.near,
                self.cam.far,
            )
            circle_cur_cam = MiniCam(
                circle_pose,
                self.W,
                self.H,
                self.cam.fovy,
                self.cam.fovx,
                self.cam.near,
                self.cam.far,
            )

            fixed_out = self.renderer.render(
                fixed_cur_cam,
                time=i / 32,
                stage=test_stage,
                save_ply_path=(
                    os.path.join(save_ply_path, f"fixed_{i}.ply")
                    if save_ply_path is not None
                    else None
                ),
            )
            fixed_img = fixed_out["image"].detach().cpu().permute(1, 2, 0).numpy() * 255
            fixed_img = fixed_img.astype("uint8")
            fixed_frames.append(fixed_img)
            circle_frames = []
            for j in range(2, 32, 32 // 14)[:-1]:
                circle_out = self.renderer.render(
                    circle_cur_cam, time=j / 32, stage=test_stage
                )
                circle_img = (
                    circle_out["image"].detach().cpu().permute(1, 2, 0).numpy() * 255
                )
                circle_img = circle_img.astype("uint8")
                circle_frames.append(circle_img)
                # save the mask only if first frame
                if j == 2:
                    mask = (
                        circle_out["alpha"].detach().cpu().permute(1, 2, 0).numpy()
                        * 255
                    ).astype("uint8")
                    save_mask(mask, self.final_output_path, "final_output", circle_azi)

            save_visualization_video(circle_frames, self.final_output_path, "final_output", circle_azi, fps=self.args.fps_save, save_mp4=True, report_to_wandb=False)
        # self.dal.vis_figure("final_fixed_render", fixed_frames, self.get_global_step())

    def train_dynamic(self, iters_s1=1500, iters_s2=5000, load_stage=""):
        g = self.renderer.gaussians

        if self.args.report_to_wandb:
            wandb.watch(self.renderer.gaussians._timenet, log="all")

        ### Stage 1: coarse stage of video-to-4D generation
        self.prepare_train_s1()
        self.renderer.gaussians.lr_setup(self.args)

        if iters_s1 > 0:
            for i in tqdm.trange(iters_s1):
                self.train_step(i)
            print("Num of cpts after s1: ", self.renderer.gaussians._c_xyz.shape[0])
            # save s1
            save_path = os.path.join(self.final_output_path, "checkpoints/s1")
            # g.save_ply(os.path.join(save_path, "point_cloud.ply"))
            # g.save_model(save_path)

        ### Stage 2: fine stage of video-to-4D generation
        self.prepare_train_s2()
        self.renderer.gaussians.lr_setup(self.args)
        # self.evaluation_graphs(0)
        if iters_s2 > 0:
            for i in tqdm.trange(iters_s2):
                self.train_step(i)
            # save s2
            g.save_ply(
                os.path.join(self.checkpoints_path, "point_cloud.ply"),
                os.path.join(self.checkpoints_path, "point_cloud_c.ply"),
            )
            g.save_model(self.checkpoints_path)

        # save video frames from training view and 2 novel views (-90, +180)
        self.save_comparison_views()

    def save_comparison_views(self, render_type="fixed"):
        v_angle = self.selected_views[0] 
        v_angle = float(v_angle)
        video_save_dir = f"{self.final_output_path}/comparison"
        os.makedirs(video_save_dir, exist_ok=True)            

        # --- Initialize Metric Functions (from your working script) ---
        psnr_func = PeakSignalNoiseRatio(data_range=1.0).to(self.device)
        ssim_func = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)
        lpips_func = LearnedPerceptualImagePatchSimilarity(normalize=True).to(self.device)
        lpips_func.eval()

        def save_frames(images_lst, folder_name):
            save_dir = os.path.join(video_save_dir, folder_name)
            os.makedirs(save_dir, exist_ok=True)
            for idx, img in enumerate(images_lst):
                save_path = os.path.join(save_dir, f"{idx:03d}.png")
                imageio.imwrite(save_path, img) 

        frame_metrics = {"psnr": [], "ssim": [], "lpips": []}
        frames_training = []
        white_bg = True
        if white_bg:
            bg_color = torch.tensor([1, 1, 1], dtype=torch.float32, device="cuda")
        else:
            bg_color = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")

        self.renderer.gaussians._timenet.eval()

        if self.stage >= "s2":
            self.find_knn(g=self.renderer.gaussians, k=self.args.knn_k)

        with torch.no_grad():
            for i in range(self.num_frames):
                # 1. Render
                pose = orbit_camera(0, v_angle, self.args.radius)
                cur_cam = MiniCam(pose, self.W, self.H, self.cam.fovy, self.cam.fovx, self.cam.near, self.cam.far)
                out = self.renderer.render(cur_cam, bg_color=bg_color, time=i / self.num_frames, stage=self.stage)
                
                # 2. Process Prediction (to [1, 3, H, W] float 0-1)
                pred_img_torch = out["image"].unsqueeze(0).clamp(0, 1)
                
                # 3. Process Ground Truth (Matches your get_gt_frames logic)
                # self.source_images[0][i] is [1, 3, H, W]
                gt_img_torch = self.source_images[0][i].clamp(0, 1)
                if white_bg:
                    gt_mask_torch = self.source_masks[0][i].clamp(0, 1)
                    gt_img_torch = gt_img_torch * gt_mask_torch + (1 - gt_mask_torch)
                
                if gt_img_torch.shape[2:] != pred_img_torch.shape[2:]:
                    gt_img_torch = F.interpolate(gt_img_torch, size=(self.H, self.W), mode="bilinear", align_corners=False)

                # 4. Compute Metrics
                frame_metrics["psnr"].append(psnr_func(pred_img_torch, gt_img_torch).item())
                frame_metrics["ssim"].append(ssim_func(pred_img_torch, gt_img_torch).item())
                frame_metrics["lpips"].append(lpips_func(pred_img_torch, gt_img_torch).item())

                # 5. Save uint8 image for visual inspection
                img_uint8 = (pred_img_torch.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                frames_training.append(img_uint8)

            # Save the train_view frames
            train_view_dir = os.path.join(video_save_dir, "train_view")
            os.makedirs(train_view_dir, exist_ok=True)
            for idx, img in enumerate(frames_training):
                imageio.imwrite(os.path.join(train_view_dir, f"{idx:03d}.png"), img)

            # 6. Export Mean Metrics to JSON
            final_summary = {k: float(np.mean(v)) for k, v in frame_metrics.items()}
            metrics_path = os.path.join(self.final_output_path, "final_metrics.json")
            with open(metrics_path, "w") as f:
                json.dump(final_summary, f, indent=4)
            
            print(f"--- Metrics Saved: PSNR: {final_summary['psnr']:.2f} ---")

    def evaluation_graphs(self, step):
        # save evlutation graph (x: frame, y: loss. in title show total mse)
        frame_loss_rgb, frame_loss_mask = [], []
        n_frames = len(self.source_images[0])

        # Use first supervision view for evaluation (same one used in training examples above)
        v_idx = 0
        img_w, img_h = 512, 512

        # Switch networks to eval mode (rendering doesn't really need dropout/bn, but safe)
        self.renderer.gaussians._timenet.eval()
        # If evaluating in stage s2, we must have knn buffers
        if self.stage >= "s2":
            self.find_knn(g=self.renderer.gaussians, k=self.args.knn_k)

        with torch.no_grad():
            for f_idx in range(n_frames):
                input_img_torch = self.source_images[v_idx][f_idx]   # [1,3,H,W] (likely)
                input_mask_torch = self.source_masks[v_idx][f_idx]   # [1,1,H,W] (likely)
                timestamp = self.source_time[v_idx][f_idx]
                pose = self.source_poses[v_idx].pose

                # Camera (match training eval render path)
                cur_cam = MiniCam(
                    pose,
                    img_w,
                    img_h,
                    self.cam.fovy,
                    self.cam.fovx,
                    self.cam.near,
                    self.cam.far,
                )

                out = self.renderer.render(cur_cam, time=timestamp, stage=self.stage)

                # --- Pred tensors ---
                pred_img = out["image"]
                # pred_img expected [3,H,W] -> [1,3,H,W]
                if pred_img.ndim == 3:
                    pred_img = pred_img.unsqueeze(0)

                pred_alpha = out["alpha"]
                # pred_alpha could be [H,W] or [1,H,W] -> make [1,1,H,W]
                if pred_alpha.ndim == 2:
                    pred_alpha = pred_alpha.unsqueeze(0).unsqueeze(0)
                elif pred_alpha.ndim == 3:
                    # could be [1,H,W]
                    pred_alpha = pred_alpha.unsqueeze(0) if pred_alpha.shape[0] == 1 else pred_alpha.unsqueeze(1)
                elif pred_alpha.ndim == 4:
                    pass
                else:
                    raise ValueError(f"Unexpected pred_alpha shape: {pred_alpha.shape}")

                # --- GT tensors resized to render resolution ---
                gt_img = F.interpolate(
                    input_img_torch,
                    (img_h, img_w),
                    mode="bilinear",
                    align_corners=False,
                )
                gt_mask = F.interpolate(
                    input_mask_torch,
                    (img_h, img_w),
                    mode="bilinear",
                    align_corners=False,
                )

                # --- Compute losses (match your masked training loss behavior) ---
                # RGB: compare masked composites (pred*alpha vs gt*mask)
                # rgb_mse = F.mse_loss(pred_img * pred_alpha, gt_img * gt_mask).item()
                rgb_mse = F.mse_loss(pred_img, gt_img).item()
                # Mask: alpha vs gt mask
                mask_mse = F.mse_loss(pred_alpha, gt_mask).item()

                frame_loss_rgb.append(rgb_mse)
                frame_loss_mask.append(mask_mse)

        # --- Save CSV ---
        eval_dir = os.path.join(self.final_output_path, "evaluation")
        os.makedirs(eval_dir, exist_ok=True)

        df = pd.DataFrame({
            "frame": np.arange(n_frames),
            "rgb_mse": np.array(frame_loss_rgb),
            "mask_mse": np.array(frame_loss_mask),
        })
        csv_path = os.path.join(eval_dir, f"mse_per_frame_step_{step}.csv")
        df.to_csv(csv_path, index=False)

        # --- Plot ---
        total_rgb_mse = float(np.mean(frame_loss_rgb)) if len(frame_loss_rgb) else float("nan")
        total_mask_mse = float(np.mean(frame_loss_mask)) if len(frame_loss_mask) else float("nan")

        plt.figure(figsize=(12, 7))

        ax1 = plt.subplot(2, 1, 1)
        ax1.plot(np.arange(n_frames), frame_loss_rgb)
        ax1.set_xlabel("Frame index")
        ax1.set_ylabel("RGB MSE")
        ax1.grid(True)

        ax2 = plt.subplot(2, 1, 2)
        ax2.plot(np.arange(n_frames), frame_loss_mask)
        ax2.set_xlabel("Frame index")
        ax2.set_ylabel("Mask MSE")
        ax2.grid(True)

        plt.suptitle(
            f"Evaluation MSE per frame | mean RGB MSE={total_rgb_mse:.6g}, mean Mask MSE={total_mask_mse:.6g}"
        )
        plt.tight_layout(rect=[0, 0, 1, 0.95])

        fig_path = os.path.join(eval_dir, f"mse_per_frame_step_{step}.png")
        plt.savefig(fig_path, dpi=200)
        plt.close()

        print(f"[Eval] Saved CSV: {csv_path}")
        print(f"[Eval] Saved plot: {fig_path}")

        if self.args.report_to_wandb:
            wandb.log(
                {
                    "eval/mse_plot": wandb.Image(fig_path),
                    "eval/mean_rgb_mse": total_rgb_mse,
                    "eval/mean_mask_mse": total_mask_mse,
                },
                step=step,
            )



def log_all(opt):

    config = OmegaConf.to_container(opt, resolve=True)
    # Ensure output path exists
    run_log_path = os.path.join(config["output_path"], "run_log")
    os.makedirs(run_log_path, exist_ok=True)

    # Save code files manually
    code_files = ["train.py", "gs_renderer.py", "saving.py"]
    code_save_path = os.path.join(run_log_path, "code_files")
    os.makedirs(code_save_path, exist_ok=True)

    for file in code_files:
        shutil.copy(file, code_save_path)

    print(f"Saved code files to {code_save_path}")

    # Save command-line arguments
    args_file_path = os.path.join(run_log_path, "config.json")

    with open(args_file_path, "w") as f:
        json.dump(config, f, indent=4)

    print(f"Saved arguments to {args_file_path}")

    # Save command used for execution
    cmd_args_file = os.path.join(run_log_path, "cmd_args.txt")
    cmd_args = " ".join(os.sys.argv)  # Capture full command used to run the script

    with open(cmd_args_file, "w") as f:
        f.write(cmd_args + "\n")

    print(f"Saved command arguments to {cmd_args_file}")


def init_wandb(args):
    config_dict = OmegaConf.to_container(args, resolve=True)
    json_friendly_config = {
        k: v
        for k, v in config_dict.items()
        if isinstance(v, (str, int, float, list, dict, bool, type(None)))
    }
    entity = "spectral_splats"  # using this one since I dont have premium and I have this one as a team
    project = "spectral_splats"
    wandb.init(
        entity=entity,
        project=project,
        config=json_friendly_config,
        group=args.get("run_group", None)
    )

    artifact = wandb.Artifact("code_files", type="code")
    artifact.add_file("./train.py")
    artifact.add_file("./gs_renderer.py")
    artifact.add_file("./saving.py")
    wandb.log_artifact(artifact)


def log_video_wandb(vid_desc, vid_path, frames, step):
    vid_suff = vid_path.split(".")[-1]
    vid_file_no_suff = ".".join(vid_path.split(".")[:-1])
    downsampled_out_file = vid_file_no_suff + "downsampled_" + "." + vid_suff

    # resize to save space in wandb
    orig_h, orig_w = frames[0].shape[-3:-1]
    downscale_by = 0.6
    new_size = (int(downscale_by * orig_w), int(downscale_by * orig_h))
    resized_video = np.array(
        [
            cv2.resize(frame, dsize=new_size, interpolation=cv2.INTER_CUBIC)
            for frame in frames
        ]
    )

    imageio.mimwrite(
        downsampled_out_file,
        resized_video,
        fps=10,
        quality=8,
        macro_block_size=1,
        loop=0,
    )
    wandb.log(
        {vid_desc: wandb.Video(downsampled_out_file, fps=8)},
        step=step,
    )


def add_timestamp_suff(dirname):
    now = datetime.datetime.now()
    return dirname + "_" + now.strftime("%Y-%m-%d_%H-%M-%S")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/specsplats_optimize.yaml",
        required=False,
        help="Path to config file",
    )
    parser.add_argument(
        "--target_path",
        required=True,
        help="Path to pretrained gaussians",
    )
    parser.add_argument(
        "--specify_supervision",
        required=True,
        help="Path to generated supervision videos",
    )
    parser.add_argument(
        "--output_base",
        default="./Outputs",
        required=False,
        help="Output save folder",
    )
    args, extras = parser.parse_known_args(argv)

    # Load YAML configuration
    with open(args.config, "r") as file:
        config = yaml.safe_load(file)
    
    # Use a simple output path based on target name
    target_name = os.path.basename(args.target_path).replace(".ply", "")
    # output_path = os.path.join("./Outputs", "Oracle", target_name, f"{target_name}_{datetime.datetime.now():%Y%m%d_%H%M%S}")
    output_path = os.path.join(args.output_base, "Oracle", target_name, f"{target_name}_{datetime.datetime.now():%Y%m%d_%H%M%S}")
    
    final_output_path = os.path.join(output_path, "Final_Output")
    checkpoints_path = os.path.join(final_output_path, "Checkpoints")
    os.makedirs(final_output_path, exist_ok=True)
    os.makedirs(checkpoints_path, exist_ok=True)

    # Merge config
    config["config"] = args.config
    config["output_path"] = output_path
    config["target_path"] = args.target_path
    config["specify_supervision"] = args.specify_supervision
    config["stage"] = 4

    opt = OmegaConf.merge(config, vars(args))
    opt = OmegaConf.merge(opt, OmegaConf.from_cli(extras))

    # Set default init_spatial_shift to [0, 0, 0] (no shift) if not specified
    if "init_spatial_shift" not in opt:
        opt.init_spatial_shift = [0, 0, 0]

    gui = GUI(args.specify_supervision, opt.target_path, final_output_path, checkpoints_path, opt)
    
    log_all(opt)

    if opt.report_to_wandb:
        import wandb

        init_wandb(opt)

    if opt.train_dynamic:
        gui.train_dynamic(opt.iters_s1, opt.iters_s2, opt.load_stage)
    if opt.only_quick_final_test:
        gui.test_quick(
            test_cpts=False, render_type=opt.render_type,
            v_angle=int(float(gui.selected_views[0]))
        )
    else:
        gui.test(
            render_type=opt.render_type,
            save_ply_path=os.path.join(final_output_path, "plys") if opt.save_plys else None,
        )

    if opt.report_to_wandb:
        wandb.finish()


if __name__ == "__main__":
    # Oracle experiment: Use multiview consistent supervision videos from oracle
    import sys
    main()
