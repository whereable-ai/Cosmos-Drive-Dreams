"""
Dual LiDAR visualization helpers.

This module is intentionally decoupled from `imagetolidar_pipeline.sample()`.
It uses the pipeline's `RGB2LidarInference.sample_raw()` to get raw range maps
for two sequential inference calls (front and rear camera groups) and builds
a 7-row visualization image that combines both views of the scene.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from cosmos_predict1.utils import log
from cosmos_predict1.utils.lidar_rangemap import (
    range_map_to_point_cloud,
    project_lidar_to_rgb_impl,
)
from cosmos_predict1.diffusion.training.datasets.lidar_dataset.configs import COMMONDATA_CONFIG


def _load_pandar128_elevations():
    from cosmos_predict1.utils.lidar_rangemap import load_pandar128_elevations
    return load_pandar128_elevations()


@dataclass
class SolidStateLidarSpec:
    """Parameters describing a solid-state LiDAR target."""
    name: str
    hfov_deg: float
    vfov_deg: float
    max_range_m: float
    position_m: Tuple[float, float, float]
    yaw_deg: float = 0.0
    color: Tuple[int, int, int] = (0, 255, 0)

    def rotation_matrix(self) -> np.ndarray:
        """3×3 rotation from LiDAR local frame to vehicle frame.

        LiDAR local frame: x=forward, y=left, z=up (same as vehicle).
        Rotation is about z axis by yaw (CCW positive).
        """
        y = math.radians(self.yaw_deg)
        c, s = math.cos(y), math.sin(y)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    def to_vehicle_transform(self) -> np.ndarray:
        """4×4 transform: lidar local → vehicle frame."""
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.rotation_matrix()
        T[:3, 3] = np.array(self.position_m, dtype=np.float64)
        return T


@dataclass
class CameraGroup:
    """One of the two camera triplets used for an inference call."""
    name: str  # 'front' or 'rear'
    mp4_indices: List[int]
    target_lidar: SolidStateLidarSpec


def crop_to_solid_state(points: np.ndarray, spec: SolidStateLidarSpec) -> np.ndarray:
    """Filter a point cloud down to a solid-state LiDAR's FOV cone.

    Assumes `points` are already expressed in the solid-state LiDAR's local frame
    (x=forward, y=left, z=up). Applies HFOV, VFOV, and range filters.

    Args:
        points: (N, 3) numpy array
        spec: target LiDAR spec

    Returns:
        (M, 3) filtered points
    """
    if points.shape[0] == 0:
        return points

    # Range filter (distance from origin)
    r = np.linalg.norm(points, axis=1)
    range_mask = (r > 0.1) & (r <= spec.max_range_m)

    # Azimuth filter: angle of projection onto xy plane, 0 = +x (forward)
    az = np.arctan2(points[:, 1], points[:, 0])  # radians, -π..+π
    az_limit = math.radians(spec.hfov_deg / 2.0)
    az_mask = np.abs(az) <= az_limit

    # Elevation filter: angle above xy plane
    elev = np.arctan2(points[:, 2], np.linalg.norm(points[:, :2], axis=1))
    el_limit = math.radians(spec.vfov_deg / 2.0)
    el_mask = np.abs(elev) <= el_limit

    mask = range_mask & az_mask & el_mask
    return points[mask]


def transform_points(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Apply a 4x4 transform to Nx3 points."""
    if points.shape[0] == 0:
        return points
    R = T[:3, :3]
    t = T[:3, 3]
    return (R @ points.T).T + t


# ─────────────────────────────────────────────────────────────────────────────
# Visualization helpers
# ─────────────────────────────────────────────────────────────────────────────

def colorcode_range_map(range_map: np.ndarray, dset_name: str = "images_to_lidar") -> np.ndarray:
    """Return an (H, W, 3) uint8 color-coded image for a range map."""
    from cosmos_predict1.diffusion.inference.imagetolidar_pipeline import colorcode_data
    dataset_config = COMMONDATA_CONFIG[dset_name]
    range_t = torch.from_numpy(range_map).unsqueeze(0)  # [1, H, W]
    colored = colorcode_data(range_t, dataset_config)  # [1, 3, H, W]
    img = (colored[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8).copy()
    return img


def rgb_input_row(data_batch: Dict, display_order: List[int]) -> np.ndarray:
    """Build Row 1/4 — horizontal concat of 3 RGB input views in display order."""
    rgbs = []
    for view_idx in display_order:
        key = f"image_rgb_{view_idx}"
        if key not in data_batch:
            rgbs.append(np.zeros((720, 1280, 3), dtype=np.uint8))
            continue
        rgb = data_batch[key][0, :, 0]  # [3, H, W]
        rgb = (rgb.clamp(-1, 1) + 1) / 2
        rgb_np = rgb.permute(1, 2, 0).float().cpu().numpy()
        rgbs.append((rgb_np * 255).astype(np.uint8))
    return np.concatenate(rgbs, axis=1)


def reprojection_row(
    data_batch: Dict,
    rgb_to_show: torch.Tensor,
    lidar_to_show: torch.Tensor,
    motion_compensated_points: Tuple[np.ndarray, np.ndarray],
    img_transform,
    display_order: List[int],
) -> np.ndarray:
    """Build Row 2/5 — LiDAR points projected onto each RGB view.

    Args:
        data_batch: needed for camera_intrinsics and camera_c2lidar_transform
        rgb_to_show: (B, 3, V*T, H, W) decoded RGB of generated views
        lidar_to_show: (B, C, 2T, H, W) concat of input+gen lidar (for projection helper)
        motion_compensated_points: tuple (input_points, recon_points) Nx3 each
        img_transform: same image transform used by the main pipeline
        display_order: list of view indices to draw
    """
    input_pts, recon_pts = motion_compensated_points
    rgb_to_show = torch.clamp(rgb_to_show + 1, 0, 2) / 2  # [B, 3, V*T, H, W]

    tiles = []
    for view_idx in display_order:
        camera_intrinsics = data_batch[f"camera_intrinsics_{view_idx}"][0]
        c2l = data_batch[f"camera_c2lidar_transform_{view_idx}"][0]
        if c2l.ndim == 3:
            c2l_use = c2l[0]
        else:
            c2l_use = c2l

        try:
            _, visual_lidar_recon = project_lidar_to_rgb_impl(
                camera_intrinsics, c2l_use, input_pts, recon_pts
            )
        except Exception as e:
            log.warning(f"[dual_vis] projection failed for view {view_idx}: {e}")
            visual_lidar_recon = np.zeros((720, 1280, 3), dtype=np.float32)

        visual_lidar = visual_lidar_recon.transpose(2, 0, 1)[None]  # [1, 3, H, W]
        visual_lidar = img_transform(torch.from_numpy(visual_lidar)).numpy()[0]  # [3, H, W]

        rgb = rgb_to_show[0, :, view_idx].cpu().numpy()
        mask = visual_lidar.sum(axis=0) > 0
        overlay = rgb.copy()
        overlay[:, mask] = (visual_lidar[:, mask] * 0.7 + rgb[:, mask] * 0.3).clip(0, 1)
        overlay = (overlay.transpose(1, 2, 0) * 255).astype(np.uint8)
        tiles.append(overlay)

    return np.concatenate(tiles, axis=1)


def range_map_with_fov_row(
    range_map: np.ndarray,
    data_batch: Dict,
    cam_view_indices_in_data_batch: List[int],
    camera_info_lookup: Dict[int, Dict],
    dset_name: str = "images_to_lidar",
) -> np.ndarray:
    """Build Row 3/6 — range map with HFOV×VFOV camera boxes overlaid.

    `range_map` is (H, W) or (1, H, W). Azimuth convention from
    `range_map_to_ray_directions`:
        azimuth = linspace(+π, -π, W)
    so col 0 = +180° (rear), col W/2 = 0° (forward).

    For each camera we read its forward direction + mount extrinsic from data_batch,
    compute azimuth/elevation spans using HFOV/VFOV from `camera_info_lookup`, and
    draw a colored rectangle.
    """
    if range_map.ndim == 3:
        range_map = range_map[0]

    img = colorcode_range_map(range_map, dset_name)
    H, W = img.shape[:2]

    elevation_angles_deg = np.asarray(_load_pandar128_elevations(), dtype=np.float64)
    # row 0 = highest elevation; row H-1 = lowest
    def elev_to_row(elev_deg: float) -> int:
        idx = int(np.argmin(np.abs(elevation_angles_deg - elev_deg)))
        return max(0, min(H - 1, idx))

    def az_deg_to_col(az_deg: float) -> int:
        return int(((180.0 - az_deg) % 360.0) / 360.0 * W) % W

    for c_view_idx in cam_view_indices_in_data_batch:
        info = camera_info_lookup.get(c_view_idx)
        if info is None:
            continue

        # Read camera_to_lidar from data_batch to get heading
        c2l_key = f"camera_c2lidar_transform_{c_view_idx}"
        if c2l_key not in data_batch:
            continue
        c2l = data_batch[c2l_key]
        while hasattr(c2l, "ndim") and c2l.ndim > 2:
            c2l = c2l[0]
        c2l_np = c2l.cpu().numpy().astype(np.float64)
        cam_forward = c2l_np[:3, 2]  # OpenCV camera +Z
        norm = np.linalg.norm(cam_forward)
        if norm < 1e-8:
            continue
        cam_forward /= norm

        heading_deg = math.degrees(math.atan2(cam_forward[1], cam_forward[0]))
        pitch_deg = math.degrees(math.atan2(cam_forward[2], math.sqrt(cam_forward[0] ** 2 + cam_forward[1] ** 2)))

        hfov = info["hfov"]
        vfov = info["vfov"]
        color = info["color"]
        name = info["name"]

        az_left_edge = heading_deg + hfov / 2.0
        az_right_edge = heading_deg - hfov / 2.0
        col_left = az_deg_to_col(az_left_edge)
        col_right = az_deg_to_col(az_right_edge)

        elev_top = pitch_deg + vfov / 2.0
        elev_bot = pitch_deg - vfov / 2.0
        # Clip to Pandar128 range
        elev_top = min(elev_top, float(elevation_angles_deg.max()))
        elev_bot = max(elev_bot, float(elevation_angles_deg.min()))
        row_top = elev_to_row(elev_top)
        row_bot = elev_to_row(elev_bot)
        if row_top > row_bot:
            row_top, row_bot = row_bot, row_top

        thickness = 2
        if col_left < col_right:
            cv2.rectangle(img, (col_left, row_top), (col_right, row_bot), color, thickness)
        else:
            cv2.rectangle(img, (col_left, row_top), (W - 1, row_bot), color, thickness)
            cv2.rectangle(img, (0, row_top), (col_right, row_bot), color, thickness)

        center_col = (col_left + col_right) // 2 if col_left < col_right else ((col_left + col_right + W) // 2) % W
        label_y = max(row_top - 4, 12)
        cv2.putText(
            img,
            f"{name} ({hfov:.0f}x{vfov:.0f})",
            (max(center_col - 60, 5), label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    return img


@dataclass
class CameraFrustumSpec:
    """Description of a camera for the BEV frustum overlay in row 7."""
    name: str
    hfov_deg: float
    position_m: Tuple[float, float, float]
    yaw_deg: float
    color: Tuple[int, int, int]
    max_range_m: float = 30.0


def merged_pointcloud_row(
    front_points_vehicle: np.ndarray,
    rear_points_vehicle: np.ndarray,
    lidar_specs: List[SolidStateLidarSpec],
    camera_specs: Optional[List[CameraFrustumSpec]] = None,
    bev_range_m: float = 100.0,
    bev_size: int = 720,
) -> np.ndarray:
    """Build the final row — merged front+rear point cloud in vehicle frame.

    Produces a concatenation of:
      - a simple "front view" image (camera slightly behind the vehicle looking forward),
      - a top-down BEV image with both solid-state LiDAR frustums drawn from their
        actual mounts, plus per-camera frustums (if `camera_specs` is provided).
    """
    all_pts = np.concatenate([front_points_vehicle, rear_points_vehicle], axis=0)

    # Simple 3D render: project onto "forward view" using pinhole
    front_img = _render_forward_view(all_pts, width=1280, height=720)

    bev_img, meter_per_px = _render_bev(all_pts, bev_range_m=bev_range_m, size=bev_size)

    # Draw each LiDAR's frustum at its actual mount
    def lidar_to_bev_px(x_v: float, y_v: float) -> Tuple[int, int]:
        px_x = int(bev_size // 2 - y_v / meter_per_px)
        px_y = int(bev_size // 2 - x_v / meter_per_px)
        return (px_x, px_y)

    def _draw_frustum(apex_xy: Tuple[float, float], yaw_deg: float, hfov_deg: float,
                      length_m: float, color: Tuple[int, int, int],
                      label: str, line_thickness: int = 2,
                      arc_thickness: int = 1, label_offset: float = 0.7,
                      apex_radius: int = 4):
        x, y = apex_xy
        apex = lidar_to_bev_px(x, y)
        yaw_rad = math.radians(yaw_deg)
        half = math.radians(hfov_deg / 2.0)
        left_ang = yaw_rad + half
        right_ang = yaw_rad - half

        def end(a: float, L: float) -> Tuple[int, int]:
            ex = x + L * math.cos(a)
            ey = y + L * math.sin(a)
            return lidar_to_bev_px(ex, ey)

        pt_l = end(left_ang, length_m)
        pt_r = end(right_ang, length_m)
        cv2.line(bev_img, apex, pt_l, color, line_thickness, cv2.LINE_AA)
        cv2.line(bev_img, apex, pt_r, color, line_thickness, cv2.LINE_AA)
        n_arc = 24
        arc_pts = [end(right_ang + (left_ang - right_ang) * i / n_arc, length_m)
                   for i in range(n_arc + 1)]
        for i in range(len(arc_pts) - 1):
            cv2.line(bev_img, arc_pts[i], arc_pts[i + 1], color, arc_thickness, cv2.LINE_AA)
        cv2.circle(bev_img, apex, apex_radius, color, -1)
        if label:
            mid = end((left_ang + right_ang) / 2.0, length_m * label_offset)
            cv2.putText(
                bev_img, label,
                (max(mid[0] - 30, 5), max(mid[1], 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
            )

    # 1) LiDAR frustums (thicker, full range)
    for spec in lidar_specs:
        _draw_frustum(
            apex_xy=(spec.position_m[0], spec.position_m[1]),
            yaw_deg=spec.yaw_deg,
            hfov_deg=spec.hfov_deg,
            length_m=spec.max_range_m,
            color=spec.color,
            label=spec.name,
            line_thickness=2,
            arc_thickness=2,
            apex_radius=5,
        )

    # 2) Camera frustums (thinner, shorter, semi-transparent feel via thinner lines)
    if camera_specs:
        for cam in camera_specs:
            _draw_frustum(
                apex_xy=(cam.position_m[0], cam.position_m[1]),
                yaw_deg=cam.yaw_deg,
                hfov_deg=cam.hfov_deg,
                length_m=cam.max_range_m,
                color=cam.color,
                label=cam.name,
                line_thickness=1,
                arc_thickness=1,
                label_offset=0.85,
                apex_radius=3,
            )

    # Ensure both images have the same height for concat
    if front_img.shape[0] != bev_img.shape[0]:
        h_target = min(front_img.shape[0], bev_img.shape[0])
        front_img = cv2.resize(
            front_img,
            (int(front_img.shape[1] * h_target / front_img.shape[0]), h_target),
        )
        bev_img = cv2.resize(
            bev_img,
            (int(bev_img.shape[1] * h_target / bev_img.shape[0]), h_target),
        )

    return np.concatenate([front_img, bev_img], axis=1)


def _render_forward_view(points: np.ndarray, width: int = 1280, height: int = 720) -> np.ndarray:
    """Pinhole-like projection of points onto a forward-looking canvas."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    if points.shape[0] == 0:
        cv2.putText(img, "(empty)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    # Camera: slightly behind and above the vehicle looking forward
    cam_pos = np.array([-5.0, 0.0, 3.0])
    # Look at origin
    fwd = np.array([1.0, 0.0, 0.0])  # looking +x
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up)
    up = np.cross(right, fwd)
    R_w2c = np.stack([right, -up, fwd], axis=0)
    pts_cam = (R_w2c @ (points - cam_pos).T).T

    # Simple pinhole (OpenCV-like after rotation above)
    # pts_cam: x=right, y=down, z=forward
    valid = pts_cam[:, 2] > 0.1
    pts_cam = pts_cam[valid]
    if pts_cam.shape[0] == 0:
        return img

    f = 600.0
    cx = width / 2
    cy = height / 2
    px_x = (f * pts_cam[:, 0] / pts_cam[:, 2] + cx).astype(np.int32)
    px_y = (f * pts_cam[:, 1] / pts_cam[:, 2] + cy).astype(np.int32)
    valid2 = (px_x >= 0) & (px_x < width) & (px_y >= 0) & (px_y < height)
    px_x = px_x[valid2]
    px_y = px_y[valid2]
    depth = pts_cam[valid2, 2]

    # Color by depth (close=warm, far=cool)
    depth_norm = np.clip(depth / 50.0, 0.0, 1.0)
    from matplotlib import cm
    cmap = cm.get_cmap("turbo")
    rgb = (cmap(1.0 - depth_norm)[:, :3] * 255).astype(np.uint8)
    img[px_y, px_x] = rgb

    return img


def _render_bev(points: np.ndarray, bev_range_m: float = 100.0, size: int = 720) -> Tuple[np.ndarray, float]:
    """Top-down BEV. Same convention as the single-lidar pipeline."""
    meter_per_px = (2.0 * bev_range_m) / size
    img = np.zeros((size, size, 3), dtype=np.uint8)

    if points.shape[0] == 0:
        return img, meter_per_px

    mask = (np.abs(points[:, 0]) < bev_range_m) & (np.abs(points[:, 1]) < bev_range_m)
    pts_in = points[mask]
    if pts_in.shape[0] == 0:
        return img, meter_per_px

    px_x = (size // 2 - pts_in[:, 1] / meter_per_px).astype(np.int32)
    px_y = (size // 2 - pts_in[:, 0] / meter_per_px).astype(np.int32)
    valid = (px_x >= 0) & (px_x < size) & (px_y >= 0) & (px_y < size)
    px_x = px_x[valid]
    px_y = px_y[valid]
    z_vals = pts_in[valid, 2]

    from matplotlib import cm
    cmap = cm.get_cmap("viridis")
    z_norm = np.clip((z_vals + 2.0) / 10.0, 0.0, 1.0)
    rgb = (cmap(z_norm)[:, :3] * 255).astype(np.uint8)
    img[px_y, px_x] = rgb

    cv2.circle(img, (size // 2, size // 2), 5, (255, 255, 255), -1)
    for r_m in [25, 50, 75]:
        cv2.circle(img, (size // 2, size // 2), int(r_m / meter_per_px), (60, 60, 60), 1)

    return img, meter_per_px


def assemble_7row(
    rows: List[np.ndarray],
    output_path: str,
) -> str:
    """Stack all rows vertically, padding/resizing widths to match the widest row."""
    max_w = max(r.shape[1] for r in rows)
    normalized = []
    for r in rows:
        if r.shape[1] != max_w:
            new_h = int(r.shape[0] * max_w / r.shape[1])
            r = cv2.resize(r, (max_w, new_h))
        normalized.append(r)
    merged = np.concatenate(normalized, axis=0)
    Image.fromarray(merged).save(output_path)
    return output_path
