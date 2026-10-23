# Adapted from GSGD (https://github.com/GSGD-MotionTransfer/GSGD), Apache-2.0.
# Modified for SpectralSplats supervision loading and output generation.
"""
Saving and loading utilities for MotionTransfer3D pipeline.
Replaces DAL class with pure functions.
"""
import os
import glob
from typing import Optional
from PIL import Image
import imageio
import numpy as np
import torch
import cv2
import tqdm


def get_available_views(directory_path: str, exclude_dirs: Optional[list[str]] = None, try_gifs=False) -> list[str]:
    """
    Extract available viewing angles from a directory with angle-named subdirectories.
    
    Args:
        directory_path: Path to directory with angle-named subdirectories (e.g., source_path or motion_embedding_path)
        exclude_dirs: List of directory names to exclude (e.g., ["masks"])
    
    Returns:
        List of sorted angle strings (e.g., ["0.0", "22.5", "-112.5", ...])
    
    Raises:
        ValueError: If directory_path is not a valid directory or no angles are found
    """
    if exclude_dirs is None:
        exclude_dirs = ["masks"]
    
    if not os.path.isdir(directory_path):
        raise ValueError(f"Directory path does not exist or is not a directory: {directory_path}")
    if try_gifs:
        angles = [
            name.split("_")[-1].replace(".gif", "")
            for name in os.listdir(directory_path)
            if name.endswith("gif")
        ]
    if not try_gifs or not angles:
        angles = []
        for entry in os.listdir(directory_path):
            full = os.path.join(directory_path, entry)
            if os.path.isdir(full) and entry not in exclude_dirs:
                try:
                    float(entry)  # Verify it's a numeric angle
                    angles.append(entry)
                except ValueError:
                    continue
    
    if not angles:
        raise ValueError(
            f"No valid angle directories found in {directory_path}. "
            f"Expected subdirectories with numeric names (e.g., '0.0', '22.5', '-112.5')."
        )
    
    return sorted(angles, key=lambda x: float(x))


def infer_source_name(path: str) -> str:
    """
    Infer source_name from a path (source motion directory or motion embedding directory).
    
    Args:
        path: Path to source motion directory or motion embedding directory
    
    Returns:
        Source name extracted from the basename of the provided path
    """
    return os.path.basename(path.rstrip("/"))


def _extract_source_and_target_names(source_path=None, target_path=None):
    """
    Extract source_name and target_name from paths.
    
    Args:
        source_path: Path to source motion directory
        target_path: Path to target .ply file
    
    Returns:
        Tuple of (source_name, target_name)
    """
    source_name = None
    target_name = None
    
    if source_path:
        source_name = os.path.basename(source_path.rstrip('/'))
    if target_path:
        target_name = os.path.basename(target_path).replace('.ply', '')
    
    return source_name, target_name


def get_base_output_path(source_path, target_path, output_path):
    """
    Construct base output path.
    
    Args:
        source_path: Path to source motion directory
        target_path: Path to target .ply file
        output_path: Base output path (may be base name or full path)
    
    Returns:
        Path: ./Outputs/{source_name}/{target_name}/{output_path}/
    """
    source_name, target_name = _extract_source_and_target_names(source_path, target_path)
    
    if not source_name or not target_name:
        raise ValueError(f"Could not extract source_name and target_name from source_path={source_path}, target_path={target_path}")
    
    return os.path.join("./Outputs", source_name, target_name, output_path)


def get_motion_embeddings_output_path(output_path: str) -> str:
    """
    Construct path for motion embeddings output.
    
    Args:
        output_path: Base output path (e.g., "example_run_20250101_120000")
    
    Returns:
        Path: ./Outputs/MotionEmbeddings/{output_path}/
    """
    return os.path.join("./Outputs", "MotionEmbeddings", output_path)


def get_first_frames_output_path(source_path: str, target_path: str, output_path: str) -> str:
    """
    Construct path for first frames output.
    
    Args:
        source_path: Path to source motion directory
        target_path: Path to target .ply file
        output_path: Base output path
    
    Returns:
        Path: ./Outputs/{source_name}/{target_name}/{output_path}/FirstFrames/
    """
    base_path = get_base_output_path(source_path, target_path, output_path)
    return os.path.join(base_path, "FirstFrames")


def get_supervision_output_path(source_path: str, target_path: str, output_path: str) -> str:
    """
    Construct path for supervision videos output.
    
    Args:
        source_path: Path to source motion directory
        target_path: Path to target .ply file
        output_path: Base output path
    
    Returns:
        Path: ./Outputs/{source_name}/{target_name}/{output_path}/Supervision/
    """
    base_path = get_base_output_path(source_path, target_path, output_path)
    return os.path.join(base_path, "Supervision")


def extract_names_from_path(path: str) -> tuple[str, str]:
    """
    Extract source_name and target_name from output path.
    
    Args:
        path: Path like ./Outputs/{source_name}/{target_name}/...
    
    Returns:
        Tuple of (source_name, target_name)
    """
    # Remove ./ prefix if present
    if path.startswith("./"):
        path = path[2:]
    
    # Split by /
    parts = path.split("/")
    
    # Find "Outputs" and extract next two components
    if "Outputs" in parts:
        idx = parts.index("Outputs")
        if idx + 2 < len(parts):
            source_name = parts[idx + 1]
            target_name = parts[idx + 2]
            return source_name, target_name
    
    raise ValueError(f"Could not extract source_name and target_name from path: {path}")


def load_motion_embedding(motion_embedding_path: str, angle: Optional[str] = None, step: int | str = -1) -> tuple[str, torch.Tensor]:
    """
    Load motion embedding checkpoint.
    
    Args:
        motion_embedding_path: Path to embedding directory or file
        angle: Angle string if per-angle embeddings (optional)
        step: Checkpoint step (-1 for latest) (can be int or string)
    
    Returns:
        Tuple of (embedding_path, embedding_tensor)
    """
    # Convert step to int if string
    if isinstance(step, str):
        if step == "-1":
            step = -1
        else:
            try:
                step = int(step)
            except ValueError:
                # If step is not a number (e.g., "initial"), use it as-is
                pass
    
    # Handle file path (global embedding)
    if os.path.isfile(motion_embedding_path):
        return motion_embedding_path, torch.load(motion_embedding_path)
    
    # Handle directory path
    motion_embeddings_checkpoints_dir = motion_embedding_path
    if angle is not None:
        motion_embeddings_checkpoints_dir = os.path.join(motion_embeddings_checkpoints_dir, str(angle))
    
    if step == -1 or (isinstance(step, int) and step > 0):
        # Find available checkpoints
        available_files = [
            f for f in os.listdir(motion_embeddings_checkpoints_dir)
            if f.endswith(".pt")
        ]
        
        if not available_files:
            raise ValueError(f"No checkpoint found in {motion_embeddings_checkpoints_dir}")
        
        # Extract step numbers
        embeddings = []
        for f in available_files:
            if "motion_embedding_" in f:
                step_str = f.split("motion_embedding_")[-1].replace(".pt", "")
                if step_str.isdigit():
                    embeddings.append(int(step_str))
                elif step_str in ["initial", "final"]:
                    embeddings.append(step_str)
        
        if not embeddings:
            raise ValueError(f"No valid checkpoint found in {motion_embeddings_checkpoints_dir}")
        
        # If step is specified and exists, use it; otherwise use latest
        if isinstance(step, int) and step > 0:
            if step in embeddings:
                use_step = step
            else:
                # Use latest if specified step doesn't exist
                numeric_steps = [s for s in embeddings if isinstance(s, int)]
                if numeric_steps:
                    use_step = max(numeric_steps)
                    print(f"Warning: Step {step} not found, using latest step {use_step}")
                else:
                    use_step = max(embeddings) if isinstance(max(embeddings), int) else embeddings[-1]
        else:
            # Use latest
            numeric_steps = [s for s in embeddings if isinstance(s, int)]
            if numeric_steps:
                use_step = max(numeric_steps)
            else:
                use_step = embeddings[-1]
        
        step = use_step
    
    motion_embedding_path = os.path.join(
        motion_embeddings_checkpoints_dir, f"motion_embedding_{step}.pt"
    )
    
    if not os.path.exists(motion_embedding_path):
        raise FileNotFoundError(f"Motion embedding not found: {motion_embedding_path}")
    
    return motion_embedding_path, torch.load(motion_embedding_path)


def save_target_image(image_array: np.ndarray, output_dir: str, angle: str) -> None:
    """
    Save rendered target image.
    
    Args:
        image_array: Image as numpy array (BGR format)
        output_dir: Output directory
        angle: Angle string
    """
    _ensure_directory(output_dir)
    target_img_path = os.path.join(output_dir, f"{angle}.png")
    cv2.imwrite(target_img_path, image_array)


def load_multi_angle_source_videos(source_path: str, available_views: list[str]):
    """
    Load multiview videos from source directory.
    
    Args:
        source_path: Path to source directory
        available_views: List of angle strings
    
    Returns:
        Tuple of (videos, available_views) where videos is list of lists of PIL Images
    """
    source_videos_paths = []
    for angle in available_views:
        # Try both {angle}.mp4 and {angle}/*.mp4
        angle_path = os.path.join(source_path, f"{angle}.mp4")
        if os.path.exists(angle_path):
            source_videos_paths.append(angle_path)
        else:
            # Try subdirectory
            angle_dir = os.path.join(source_path, str(angle))
            if os.path.isdir(angle_dir):
                mp4_files = glob.glob(os.path.join(angle_dir, "*.mp4"))
                if mp4_files:
                    source_videos_paths.append(mp4_files[0])
                else:
                    raise FileNotFoundError(f"No .mp4 file found for angle {angle} in {angle_dir}")
            else:
                raise FileNotFoundError(f"Video not found for angle {angle} at {angle_path}")
    
    source_videos = [
        imageio.get_reader(source_video_path)
        for source_video_path in source_videos_paths
    ]
    source_videos = [
        [Image.fromarray(f) for f in reader] for reader in source_videos
    ]
    return source_videos, available_views


def load_multi_angle_first_frames(first_frames_path, available_views):
    """
    Load first frames for validation.
    
    Args:
        first_frames_path: Path to first frames directory
        available_views: List of angle strings
    
    Returns:
        Tuple of (first_frames, available_views, figure_names)
        where first_frames is list of lists (one list per angle, each containing PIL Images)
    """
    first_frames = []
    for angle in available_views:
        frame_path = os.path.join(first_frames_path, f"{angle}.png")
        if os.path.exists(frame_path):
            # Wrap in list to match expected format (list of lists)
            first_frames.append([Image.open(frame_path)])
        else:
            raise FileNotFoundError(f"First frame not found for angle {angle} at {frame_path}")
    
    # Return empty figure_names for now (can be extended if needed)
    return first_frames, available_views, []


def _convert_frames_to_pil(frames):
    """Convert frames to PIL Images."""
    return [
        Image.fromarray(frame) if isinstance(frame, np.ndarray) else frame
        for frame in frames
    ]


def _ensure_directory(path):
    """Create directory if it doesn't exist."""
    os.makedirs(path, exist_ok=True)


def save_video_as_gif(frames, output_path, fps=10, duration_ms=500):
    """
    Save video frames as GIF (low-level function).
    
    Args:
        frames: List of frames (numpy arrays or PIL Images)
        output_path: Output path WITHOUT .gif extension (function adds it)
        fps: Frames per second (for metadata)
        duration_ms: Duration per frame in milliseconds
    """
    pil_frames = _convert_frames_to_pil(frames)
    _ensure_directory(os.path.dirname(output_path) if os.path.dirname(output_path) else ".")
    
    pil_frames[0].save(
        f"{output_path}.gif",
        format="GIF",
        append_images=pil_frames[1:],
        save_all=True,
        duration=duration_ms,
        loop=0,
    )


def save_checkpoint_video(video_frames, output_dir, global_step, figure_name=None, angle=None, fps=10):
    """
    Save checkpoint video during training (high-level function).
    
    Args:
        video_frames: List of video frames
        output_dir: Base output directory
        global_step: Step identifier (str/int)
        figure_name: Figure name (optional)
        angle: Angle string (optional)
        fps: Frames per second
    """
    if angle is not None:
        video_output_path = os.path.join(output_dir, str(angle))
    else:
        video_output_path = output_dir
    
    if figure_name:
        save_path = os.path.join(video_output_path, f"{global_step}_{figure_name}")
    else:
        save_path = os.path.join(video_output_path, str(global_step))
    
    _ensure_directory(video_output_path)
    save_video_as_gif(
        [np.array(img) for img in video_frames],
        save_path,
        fps=fps,
    )


def save_motion_embedding(image_embds_wrap, output_dir, global_step, angle=None):
    """
    Save motion embedding or MLP checkpoint.
    
    Args:
        image_embds_wrap: ImageEmbeddingWrapper object
        output_dir: Output directory
        global_step: Step identifier (str/int)
        angle: Angle string for per-angle embeddings (optional)
    """
    _ensure_directory(output_dir)
    
    # Save MLP if present
    if hasattr(image_embds_wrap, "MLP"):
        mlp_save_path = os.path.join(
            output_dir, f"model_checkpoint_epoch_{global_step}.pth"
        )
        torch.save(image_embds_wrap.MLP.state_dict(), mlp_save_path)
    else:
        # Prepare directory for motion embedding
        embedding_dir = output_dir
        if angle is not None:
            embedding_dir = os.path.join(embedding_dir, str(angle))
            _ensure_directory(embedding_dir)
        
        # Save motion embedding
        save_path = os.path.join(
            embedding_dir, f"motion_embedding_{global_step}.pt"
        )
        torch.save(image_embds_wrap.get_parameters()[0], save_path)
        print(f"Saved motion embedding to {save_path}")


def save_angular_embeddings(embeddings_dict, output_dir, global_step):
    """
    Save multiple angular embeddings.
    
    Args:
        embeddings_dict: Dict mapping angle strings to embedding tensors
        output_dir: Output directory
        global_step: Step identifier (str/int)
    """
    for angle in embeddings_dict:
        embedding = embeddings_dict[angle]
        embedding_dir = os.path.join(output_dir, str(angle))
        _ensure_directory(embedding_dir)
        save_path = os.path.join(
            embedding_dir, f"motion_embedding_{global_step}.pt"
        )
        torch.save(embedding, save_path)


def sample_n_views_evenly(views_list, n_views):
    """
    Sample N views evenly spaced, including 0.0.
    
    Args:
        views_list: List of all available view angles (as strings)
        n_views: Number of views to sample
    
    Returns:
        List of selected view angles (as strings)
    """
    if n_views is None or n_views >= len(views_list):
        return views_list
    
    # Convert to floats for easier manipulation
    views_float = [float(v) for v in views_list]
    
    # Find index of 0.0 (or closest to 0)
    zero_idx = None
    min_dist = float('inf')
    for i, v in enumerate(views_float):
        dist = abs(v)
        if dist < min_dist:
            min_dist = dist
            zero_idx = i
    
    if zero_idx is None:
        # Fallback: use first view
        zero_idx = 0
    
    selected_views = []
    
    # Always include 0.0 (or closest to 0)
    selected_views.append(views_list[zero_idx])
    
    # Calculate spacing: 360/N degrees
    spacing = 360.0 / n_views
    
    # Get N/2 views forward from 0
    n_forward = n_views // 2
    for i in range(1, n_forward + 1):
        target_angle = i * spacing
        # Find closest view to target_angle
        closest_idx = None
        min_dist = float('inf')
        for j, v in enumerate(views_float):
            # Normalize angle difference to [-180, 180]
            diff = ((v - target_angle + 180) % 360) - 180
            dist = abs(diff)
            if dist < min_dist:
                min_dist = dist
                closest_idx = j
        if closest_idx is not None and views_list[closest_idx] not in selected_views:
            selected_views.append(views_list[closest_idx])
    
    # Get (N/2)-1 views backward from 0
    n_backward = (n_views // 2) - 1
    for i in range(1, n_backward + 1):
        target_angle = -i * spacing
        # Find closest view to target_angle
        closest_idx = None
        min_dist = float('inf')
        for j, v in enumerate(views_float):
            # Normalize angle difference to [-180, 180]
            diff = ((v - target_angle + 180) % 360) - 180
            dist = abs(diff)
            if dist < min_dist:
                min_dist = dist
                closest_idx = j
        if closest_idx is not None and views_list[closest_idx] not in selected_views:
            selected_views.append(views_list[closest_idx])
    
    # Sort by angle value
    selected_views = sorted(selected_views, key=float)
    
    return selected_views


def load_reconstruction_images(supervision_path, num_frames, n_views=None):
    """
    Load supervision images for reconstruction.
    Supports both GIF-based format and oracle format (angle-named directories with PNGs).
    
    Args:
        supervision_path: Path to supervision directory
        num_frames: Expected number of frames
        n_views: Optional number of views to sample evenly (None = use all)
    
    Returns:
        Tuple of (image_list, selected_views)
        where image_list is list of lists of image paths, one list per view
    """
    # First, try to find views from GIF files (standard format)
    views_list = [
        name.split("_")[-1].replace(".gif", "")
        for name in os.listdir(supervision_path)
        if name.endswith("gif")
    ]
    
    # If no GIF files found, try oracle format (angle-named directories)
    if not views_list:
        for entry in os.listdir(supervision_path):
            full_path = os.path.join(supervision_path, entry)
            if os.path.isdir(full_path):
                try:
                    # Try to convert to float to verify it's an angle
                    float(entry)
                    views_list.append(entry)
                except ValueError:
                    continue
    
    views_list = sorted(views_list, key=float)
    n_views_in_dir = len(views_list)
    print(f"Found {n_views_in_dir} views: {views_list}")
    
    # Sample N views if specified
    if n_views is not None and n_views < len(views_list):
        selected_views = sample_n_views_evenly(views_list, n_views)
        print(f"Sampled {len(selected_views)} views from {n_views_in_dir} total: {selected_views}")
    else:
        selected_views = views_list
        print(f"Selected {len(selected_views)} views: {str(selected_views)}")
    
    # Extract frames from GIFs if needed (only for GIF-based format)
    from tqdm import tqdm
    for v in tqdm(selected_views):
        angle_dir = os.path.join(supervision_path, v)
        png_files = glob.glob(os.path.join(angle_dir, "*.png"))
        if len(png_files) != num_frames:
            gif_path = os.path.join(supervision_path, f"inference_{v}.gif")
            if os.path.exists(gif_path):
                with Image.open(gif_path) as gif:
                    for frame_number in range(gif.n_frames):
                        _ensure_directory(angle_dir)
                        gif.seek(frame_number)
                        frame = gif.copy()
                        frame = frame.resize((800, 800))
                        frame.save(os.path.join(angle_dir, f"{frame_number:04d}.png"))
    
    image_list = [
        glob.glob(os.path.join(supervision_path, v, "*.png")) for v in selected_views
    ]
    
    # Sort them
    image_list = [
        sorted(image_list[i], key=lambda x: int(os.path.basename(x).split(".")[0]))
        for i in range(len(selected_views))
    ]
    
    return image_list, selected_views


def load_noval_view_images(supervision_path, num_frames, views_list):
     # First, try to find views from GIF files (standard format)
    print(f"Looking for views in {supervision_path}...")
    print(f"os.listdir(supervision_path): {os.listdir(supervision_path)}")
    available_views = get_available_views(supervision_path, exclude_dirs=[], try_gifs=True)

    if len(set(available_views).intersection(set(views_list))) != len(views_list):
        missing = set(views_list) - set(available_views)
        raise ValueError(f"Specified views {missing} not found in available views: {available_views}")

    views_list = sorted(views_list, key=float)
    selected_views = views_list

    # Extract frames from GIFs if needed (only for GIF-based format)
    for v in tqdm(selected_views):
        angle_dir = os.path.join(supervision_path, v)
        png_files = glob.glob(os.path.join(angle_dir, "*.png"))
        assert len(png_files) == num_frames, f"Expected {num_frames} frames in {angle_dir}, got {len(png_files)}"

    image_list = [
        glob.glob(os.path.join(supervision_path, v, "*.png")) for v in selected_views
    ]

    # Sort them
    image_list = [
        sorted(image_list[i], key=lambda x: int(os.path.basename(x).split(".")[0]))
        for i in range(len(selected_views))
    ]

    return image_list, selected_views


import cv2
import numpy as np

def white_screen_mask_bgr(img_bgr: np.ndarray) -> np.ndarray:
    """
    img_bgr: H x W x 3, float32 in [0,1] or uint8 in [0,255]
    returns: H x W mask in [0,1], float32, 1 = foreground, 0 = background
    """
    if img_bgr.dtype != np.uint8:
        img_u8 = (np.clip(img_bgr, 0, 1) * 255).astype(np.uint8)
    else:
        img_u8 = img_bgr

    hsv = cv2.cvtColor(img_u8, cv2.COLOR_BGR2HSV)

    # Rough green range (tune these numbers if needed)
    # OpenCV HSV ranges: H∈[0,179], S∈[0,255], V∈[0,255]
    lower_green = np.array([255, 255, 255], dtype=np.uint8)
    upper_green = np.array([255, 255, 255], dtype=np.uint8)

    bg_mask_u8 = cv2.inRange(hsv, lower_green, upper_green)  # 255 where green
    fg_mask = 1.0 - (bg_mask_u8.astype(np.float32) / 255.0)  # 1 = foreground

    # Optional: clean up edges
    kernel = np.ones((5, 5), np.uint8)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_DILATE, kernel)

    return fg_mask  # H x W, float32 in [0,1]


def green_screen_mask_bgr(img_bgr: np.ndarray) -> np.ndarray:
    """
    img_bgr: H x W x 3, float32 in [0,1] or uint8 in [0,255]
    returns: H x W mask in [0,1], float32, 1 = foreground, 0 = background
    """
    if img_bgr.dtype != np.uint8:
        img_u8 = (np.clip(img_bgr, 0, 1) * 255).astype(np.uint8)
    else:
        img_u8 = img_bgr

    hsv = cv2.cvtColor(img_u8, cv2.COLOR_BGR2HSV)

    # Rough green range (tune these numbers if needed)
    # OpenCV HSV ranges: H∈[0,179], S∈[0,255], V∈[0,255]
    lower_green = np.array([35, 40, 40], dtype=np.uint8)
    upper_green = np.array([85, 255, 255], dtype=np.uint8)

    bg_mask_u8 = cv2.inRange(hsv, lower_green, upper_green)  # 255 where green
    fg_mask = 1.0 - (bg_mask_u8.astype(np.float32) / 255.0)  # 1 = foreground

    # Optional: clean up edges
    kernel = np.ones((5, 5), np.uint8)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_DILATE, kernel)

    return fg_mask  # H x W, float32 in [0,1]


import cv2
import numpy as np

def binary_mask_white_foreground(
    img_rgb: np.ndarray,
    white_thresh: int = 240,
    min_fg_fraction: float = 0.001,
):
    """
    img_rgb: HxWx3 uint8 image (RGB)
    returns: HxW uint8 mask
             foreground (white pixels) = 255
             background = 0
    """

    assert img_rgb.ndim == 3 and img_rgb.shape[2] == 3
    img_rgb = img_rgb * 255

    # 1) detect white pixels (foreground)
    min_rgb = img_rgb.min(axis=2)
    mask = (min_rgb > white_thresh).astype(np.uint8)

    # 2) morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # 3) keep largest connected component
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest = 1 + np.argmax(areas)
        mask = (labels == largest).astype(np.uint8)

    # 4) sanity fallback (loosen threshold if almost empty)
    if mask.mean() < min_fg_fraction:
        mask = (min_rgb > (white_thresh - 15)).astype(np.uint8)

    return mask


def load_and_preprocess_input(file_path, W, H, ref_size, ref_size2=0):
    """
    Load and preprocess input image for reconstruction.
    
    Args:
        file_path: Path to image file
        W: Target width
        H: Target height
        ref_size: Reference size for interpolation
    
    Returns:
        Tuple of (input_mask, input_img) as torch tensors
    """
    import torch.nn.functional as F
    
    print(f"[INFO] load image from {file_path}...")
    img = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
    
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0
    
    if img.shape[-1] == 4:
        input_mask = img[..., 3:]
        # white bg
        input_img = img[..., :3] * input_mask + (1 - input_mask)
    else:
        # input_mask = img[..., :1]
        # input_img = img[..., :3]
        # input_mask = img.mean(axis=-1, keepdims=True)
        
        # BGR case with green background: compute mask from chroma key
        if "gart" in file_path:
            input_img = img
            # fg_mask = green_screen_mask_bgr(img[..., :3])   # H x W
            # input_mask = fg_mask[..., None]                 # H x W x 1
            input_mask = img
            # if "shiba" in file_path:
            #     # composite on white background (optional)
            #     input_img = img[..., :3] * input_mask + (1 - input_mask)
            # else:
            #     input_img = img
        else:
            fg_mask = 1- binary_mask_white_foreground(img)   # H x W
            input_mask = fg_mask[..., None].astype(img.dtype)                 # H x W x 1
            input_img = img[..., :3]
            
            # from torchvision.utils import save_image
            # save_image(torch.tensor(img).permute(2, 0, 1), "./data/vis_gt_mask.png")
            # import matplotlib.pyplot as plt
            # plt.imshow(input_mask[:,:,0])
            # plt.savefig("./data/vis_gt_mask.png")

    input_img = input_img[..., ::-1].copy()  # bgr to rgb
    
    if ref_size2 == 0:
        ref_size2 = ref_size

    # to torch tensors
    input_img_torch = torch.from_numpy(input_img).permute(2, 0, 1).unsqueeze(0)
    input_img = F.interpolate(
        input_img_torch,
        (ref_size2, ref_size),
        mode="bilinear",
        align_corners=False,
    )
    input_mask_torch = torch.from_numpy(input_mask).permute(2, 0, 1).unsqueeze(0)
    input_mask = F.interpolate(
        input_mask_torch,
        (ref_size2, ref_size),
        mode="bilinear",
        align_corners=False,
    )
    
    return input_mask, input_img


def get_reconstruction_output_paths(source_path, target_path, output_path):
    """
    Construct paths for reconstruction outputs.
    
    Args:
        source_path: Path to source motion directory
        target_path: Path to target .ply file
        output_path: Base output path (may be full path or base name)
    
    Returns:
        Tuple of (final_output_path, checkpoints_path)
    """
    # Check if output_path is already a full path
    if output_path.startswith("./Outputs/") or output_path.startswith("Outputs/"):
        # Already full path, use directly
        if output_path.startswith("./"):
            base_path = output_path
        else:
            base_path = "./" + output_path
    else:
        # Base name, construct full path
        base_path = get_base_output_path(source_path, target_path, output_path)
    
    final_output_path = os.path.join(base_path, "Final_Output")
    checkpoints_path = os.path.join(final_output_path, "Checkpoints")
    
    return final_output_path, checkpoints_path


def save_visualization_video(video_frames, output_dir, vis_type, step, fps=10, save_mp4=False, report_to_wandb=False):
    """
    Save visualization video/GIF (high-level function).
    
    Args:
        video_frames: List of video frames
        output_dir: Base output directory
        vis_type: Visualization type (e.g., "final_output", "render")
        step: Step identifier (int/str)
        fps: Frames per second
        save_mp4: Also save as MP4
        report_to_wandb: If True, log video to wandb with downscaled resolution (0.5x)
    """
    import imageio
    import imageio.v3 as iio
    
    video_save_path = os.path.join(output_dir, vis_type, f"step_{step}.gif")
    _ensure_directory(os.path.dirname(video_save_path))
    # video_frames[0][0:20,0:20] = [1, 0, 0] # TODO: TO REMOVE
    imageio.mimwrite(
        video_save_path,
        video_frames,
        fps=fps,
        quality=8,
        macro_block_size=1,
        loop=0,
    )
    
    if save_mp4 or vis_type == "final_output":
        mp4_save_path = video_save_path.replace(".gif", ".mp4")
        iio.imwrite(
            mp4_save_path,
            video_frames,
            fps=fps,
            quality=8,
            macro_block_size=1,
            codec="mpeg4",
        )
    
    # Log to wandb if requested
    if report_to_wandb:
        import wandb
            
            
        scale_factor = 0.2
        # Downscale by factor
        orig_h, orig_w = video_frames[0].shape[:2]
        new_size = (int(scale_factor * orig_w), int(scale_factor * orig_h))
        resized_video = np.array(
            [
                cv2.resize(frame, dsize=new_size, interpolation=cv2.INTER_CUBIC)
                for frame in video_frames
               ]
        )
            
        # Create temporary file for wandb
        temp_video_path = video_save_path.replace(".gif", "_downsampled.gif")
        imageio.mimwrite(
            temp_video_path,
            resized_video,
            fps=fps,
            quality=8,
            macro_block_size=1,
            loop=0,
        )
        
        # Log to wandb
        wandb_key = f"{vis_type}"
        wandb.log(
            {wandb_key: wandb.Video(temp_video_path, fps=fps)},
            step=step,
        )
        
        os.remove(temp_video_path)
        


def save_mask(mask, output_dir, vis_type, frame_idx):
    """
    Save mask image.
    
    Args:
        mask: Mask array (numpy)
        output_dir: Base output directory
        vis_type: Visualization type (e.g., "final_output")
        frame_idx: Frame index
    """
    mask_save_path = os.path.join(
        output_dir, vis_type, "masks", f"mask_{frame_idx}.png"
    )
    _ensure_directory(os.path.dirname(mask_save_path))
    cv2.imwrite(mask_save_path, mask)


def load_prompt(target_path):
    """
    Load text prompt from .txt file.
    
    Args:
        target_path: Path to target .ply file
    
    Returns:
        Prompt text string
    """
    prompt_path = target_path.replace(".ply", ".txt")
    with open(prompt_path, "r") as file:
        prompt = file.read()
    return prompt

