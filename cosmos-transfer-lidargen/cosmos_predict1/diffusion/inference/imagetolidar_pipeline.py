# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import sys
from contextlib import nullcontext
from functools import partial
from megatron.core import parallel_state

import numpy as np
import torch
import torchvision
from einops import rearrange
from PIL import Image
import torchvision.transforms as transforms
import cv2
from matplotlib import cm

from cosmos_predict1.utils.lazy_config import instantiate
from cosmos_predict1.utils import distributed, log, misc
from cosmos_predict1.utils.easy_io import easy_io
from cosmos_predict1.utils.visualize.video import save_img_or_video

from cosmos_predict1.diffusion.training.datasets.lidar_dataset.configs import COMMONDATA_CONFIG
from cosmos_predict1.diffusion.inference.inference_utils import load_model_by_config, load_network_model_and_cast
from cosmos_predict1.diffusion.training.models.imagetolidar_model import ImageToLidarModel
from cosmos_predict1.diffusion.training.module.pretrained_vae import VideoTokenizerInterface


from cosmos_predict1.utils.visualize.point_cloud import render_range_map_to_point_cloud
from cosmos_predict1.utils.lidar_rangemap import undo_row_col_temporal_repeat, unnormalize_and_reduce_channels, range_map_to_point_cloud, colorcode_depth_maps, project_lidar_to_rgb_impl, apply_motion_compensation_impl, transform_point_cloud


def merge_images_vertically(image_paths, output_path):
    """
    Merge multiple JPG images vertically into one image.
    
    Args:
        image_paths (list): List of paths to JPG images
        output_path (str): Path where the merged image will be saved
    
    Returns:
        str: Path to the saved merged image
    """
    # Open all images
    images = [Image.open(path) for path in image_paths]
    
    # Convert all images to RGB mode if they aren't already
    images = [img.convert('RGB') for img in images]
    
    # Get the widths of all images
    widths = [img.width for img in images]
    
    # Find the maximum width
    max_width = max(widths)
    
    # Resize all images to have the same width while maintaining aspect ratio
    def resize_image(img, target_width):
        ratio = target_width / img.width
        new_height = int(img.height * ratio)
        return img.resize((target_width, new_height), Image.Resampling.LANCZOS)
    
    resized_images = [resize_image(img, max_width) for img in images]
    
    # Calculate total height
    total_height = sum(img.height for img in resized_images)
    
    # Create a new image with the max width and combined height
    merged_image = Image.new('RGB', (max_width, total_height))
    
    # Paste the images vertically
    y_offset = 0
    for img in resized_images:
        merged_image.paste(img, (0, y_offset))
        y_offset += img.height
    
    # Save the merged image
    merged_image.save(output_path)
    
    for img in image_paths:
        os.remove(img)
    return output_path


def save_pcd(points: np.ndarray, path: str) -> None:
    """Save Nx3 float32 point cloud to ASCII PCD format (no open3d required)."""
    n = len(points)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z\n"
        "SIZE 4 4 4\n"
        "TYPE F F F\n"
        "COUNT 1 1 1\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        "DATA ascii\n"
    )
    with open(path, "w") as f:
        f.write(header)
        np.savetxt(f, points.astype(np.float32), fmt="%.6f")



torch.enable_grad(False)
misc.set_random_seed(0)  # always use the same random seed

_UINT8_MAX_F = float(np.iinfo(np.uint8).max)


def render_range_image(range_map_input, range_map_recon):
    # range_map_input: [N, H, W]
    # range_map_recon: [N, H, W]

    device = range_map_input.device
    vis = render_range_map_to_point_cloud(
        range_map_input.float().cpu().numpy(), range_map_recon.float().cpu().numpy(), filter_outlier=True
    )  # shape: (bs, H, W, 3)

    vis_images = torch.from_numpy(vis).permute(0, 3, 1, 2).to(device)  # shape: (bs, 3, H, W)

    image_grid = torchvision.utils.make_grid(vis_images.clamp_(0, 1), nrow=1, pad_value=0, normalize=False)
    image_grid = image_grid.float().permute(1, 2, 0).cpu().detach().numpy()
    pil_image = Image.fromarray((image_grid * _UINT8_MAX_F).astype("uint8"))
    return pil_image


def colorcode_data(results, dataset_config, cmap="Spectral"):
    """
    Input: N,H, W
    Output: N, 3, H x W, [0, 1]
    """

    # colorcode the depth map
    color_depth = colorcode_depth_maps(
        results, near=np.log(dataset_config["min_range"]), far=np.log(dataset_config["max_range"]), cmap=cmap
    )  # N, 3, H, W

    return color_depth


class RGB2LidarInference:
    def __init__(self, args, config):
        self.args = args
        self.config = config

        rgb_resize_size = [720, 1280]
        rgb_crop_size = [704, 1280]
        self.img_transform = transforms.Compose(
            [
                transforms.Resize(
                    rgb_resize_size, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True
                ),
                transforms.CenterCrop(rgb_crop_size),
            ]
        )

        self.skip_tensor_name = ["video", "lidar_hdmap", "timestamp_list", "pose_sensor_start_end"]
        self.n_views = args.n_views

        for view_idx in range(self.n_views):
            self.skip_tensor_name.append(f"camera_intrinsics_{view_idx}")
            self.skip_tensor_name.append(f"camera_c2lidar_transform_{view_idx}")

        self.precision_type = torch.bfloat16

    def clear_cuda_cache(self):
        """Clear CUDA cache to free up memory"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            if distributed.is_initialized():
                distributed.barrier()


    def convert_dtype(self, data_batch):
        device = "cuda"
        is_cpu = (isinstance(device, str) and device == "cpu") or (
            isinstance(device, torch.device) and device.type == "cpu"
        )
        for k, v in data_batch.items():
            if isinstance(v, torch.Tensor) and torch.is_floating_point(data_batch[k]):
                if k not in self.skip_tensor_name:
                    v = v.to(
                        device=device,
                        dtype=self.precision_type,
                        non_blocking=(not is_cpu),
                    )
                else:
                    v = v.to(device=device, non_blocking=(not is_cpu))
            elif isinstance(v, torch.Tensor):
                v = v.to(device=device, non_blocking=(not is_cpu))
            else:
                v = v
            data_batch[k] = v

        return data_batch


    def setup_environment(self):
        """Initialize environment and distributed settings"""
        self.rank = distributed.get_rank()
        from megatron.core import parallel_state
        
        distributed.init()
        parallel_state.initialize_model_parallel(context_parallel_size=self.args.context_parallel_size)
        
        self.process_group = parallel_state.get_context_parallel_group()
        torch.manual_seed(0)

        self.data_parallel_id = parallel_state.get_data_parallel_rank()

    def load_model(self):
        """Load model and VAE"""
        log.info(f"Loading model from {self.args.checkpoint}")
        self.model = load_model_by_config(
            config_job_name=self.args.experiment,
            config_file=self.args.config,
            model_class=ImageToLidarModel,
        )
        load_network_model_and_cast(self.model, self.args.checkpoint)
        
        vae: VideoTokenizerInterface = instantiate(self.config.model.vae).cuda()
        self.model.vae = vae

        if self.args.context_parallel_size > 1:
            self.model.net.enable_context_parallel(self.process_group)

    def get_context(self):
        """Get model context"""
        return nullcontext

    def parse_data_batch_for_projection(self, data_batch, rgb_view_idx, batch_index=0):
        timestamp_list = data_batch["timestamp_list"][batch_index]  # t, 2
        camera_intrinsics = data_batch[f"camera_intrinsics_{rgb_view_idx}"][batch_index]  # 11
        camera_2_lidar = data_batch[f"camera_c2lidar_transform_{rgb_view_idx}"][batch_index]  # t, 4, 4
        t_sensor_start_sensor_end = data_batch["pose_sensor_start_end"][batch_index]  # t, 4, 4
        return timestamp_list, camera_intrinsics, camera_2_lidar, t_sensor_start_sensor_end
    
    
    def get_motion_compensated_points(self, data_batch,lidar_to_show, dset_name, batch_index=0, frame_index=0, n_cols=1800, column_shift=4):
        dataset_config = COMMONDATA_CONFIG[dset_name]
        repeat_row = dataset_config["repeat_row"]
        repeat_temporal = dataset_config["repeat_temporal"]
        repeat_col = dataset_config["repeat_col"]
        lidar_to_show = undo_row_col_temporal_repeat(lidar_to_show, repeat_row, repeat_col, repeat_temporal)  # [b, c, t, h, w]
        lidar_to_show, _ = unnormalize_and_reduce_channels(
            lidar_to_show,
            dataset_config["max_range"],
            dataset_config["min_range"],
            dataset_config["min_value"],
            dataset_config["inverse_depth"],
            dataset_config["to_three_channels"],
            self.args.near_buffer,
            self.args.far_buffer,
            dataset_config["inv_depth_threshold"],
        )  # b, t, h, w

        H = lidar_to_show.shape[2]

        range_map_input = lidar_to_show[:, :, : H // 2, :]
        range_map_recon = lidar_to_show[:, :, H // 2 :, :]

        # Single-frame inference: temporal dimension is 1, always use index 0
        range_map_input = range_map_input[batch_index][0].numpy()  # [h,w]
        range_map_recon = range_map_recon[batch_index][0].numpy()  # [h,w]
        input_points = range_map_to_point_cloud(range_map_input)  # N, 3
        recon_points = range_map_to_point_cloud(range_map_recon)  # N, 3
        timestamp_list = data_batch["timestamp_list"][batch_index].cpu() # t, 2
        t_sensor_start_sensor_end = data_batch["pose_sensor_start_end"][batch_index].cpu() # t, 4, 4

        # Single-frame inference: temporal dimension is 1, always use index 0
        timestamp_start = timestamp_list[0][0].item()
        timestamp_end   = timestamp_list[0][1].item()
        timestamps_startend_us = [timestamp_start, timestamp_end]
        timestamps = np.linspace(timestamp_start, timestamp_end, n_cols)

        input_column_indices = np.where(range_map_input > 0)[1]  # this is from 0 - 1791, center cropped, we need to shift it to 4 -> 1795
        input_timestamp_us = timestamps[input_column_indices + column_shift]
        recon_column_indices = np.where(range_map_recon > 0)[1]
        recon_timestamp_us = timestamps[recon_column_indices + column_shift]

        input_points_compensated = apply_motion_compensation_impl(input_points, t_sensor_start_sensor_end[0].numpy(), timestamps_startend_us, input_timestamp_us)
        recon_points_compensated = apply_motion_compensation_impl(recon_points, t_sensor_start_sensor_end[0].numpy(), timestamps_startend_us, recon_timestamp_us)
        
        return input_points_compensated, recon_points_compensated
        

    def project_lidar_to_rgb(
        self, data_batch, save_folder, dset_name, base_fp_wo_ext, lidar_to_show, rgb_to_show, batch_index=0, frame_index=0
    ):
        input_points_compensated, recon_points_compensated = self.get_motion_compensated_points(data_batch, lidar_to_show, dset_name, batch_index, frame_index)
        overlaid_rgb_list = []
        rgb_to_show = torch.clamp(rgb_to_show + 1, 0, 2) / 2  # B, 3, V*T, H, W
        for rgb_view_idx in self.VIS_VIEW_ORDER:
            _, camera_intrinsics, camera_2_lidar, _ = self.parse_data_batch_for_projection(data_batch, rgb_view_idx)
            # camera_2_lidar shape: [T, 4, 4] where T=1 (single-frame inference)
            # Always use index 0 since we process one frame at a time
            visual_lidar_input, visual_lidar_recon = project_lidar_to_rgb_impl(camera_intrinsics, camera_2_lidar[0], input_points_compensated, recon_points_compensated)

            # apply the same image transformation
            visual_lidar = np.stack([visual_lidar_input, visual_lidar_recon], axis=0)  # 2, H, W, 3
            visual_lidar = visual_lidar.transpose(0, 3, 1, 2)  # N, 3, H, W
            visual_lidar = self.img_transform(torch.from_numpy(visual_lidar)).numpy()[0]  # N, 3, H, W

            # overlap rgb
            rgb = rgb_to_show[batch_index, :, rgb_view_idx].cpu().numpy()  # 3, H, W
            rgbs = rgb

            overlaid_rgbs = (visual_lidar * 0.6 + rgbs).clip(0, 1)  # 3, H, W
            overlaid_rgbs = overlaid_rgbs.transpose(1, 2, 0)  # H, W, 3
            overlaid_rgb_list.append(overlaid_rgbs)

        overlaid_rgb = np.concatenate(overlaid_rgb_list, axis=1)  # H, W*n_views, 3

        clip_name = data_batch["__key__"][batch_index]
        frame_indice = data_batch['rgb_frame_indices'][batch_index][frame_index]
        base_fp_wo_ext = f"{base_fp_wo_ext}_{clip_name}_{frame_indice}"

        save_path = f"{save_folder}/{base_fp_wo_ext}_overlay.jpg"
        media = Image.fromarray((overlaid_rgb * 255).astype(np.uint8))
        media.save(save_path)

        return save_path

    def save_vis(
        self, data_batch, to_show, save_folder, base_fp_wo_ext, dset_name, save_video_fps=10, data_type="lidar", batch_index=0, frame_index=0
    ):
        """
        Save visualization of lidar data
        to_show: b,c,t,h,w, [-1, 1]
        """
        dataset_config = COMMONDATA_CONFIG[dset_name]
        repeat_row = dataset_config["repeat_row"]
        repeat_temporal = dataset_config["repeat_temporal"]
        repeat_col = dataset_config["repeat_col"]

        clip_name = data_batch["__key__"][batch_index]
        frame_indice = data_batch['rgb_frame_indices'][batch_index][frame_index]

        file_base_fp = f"{base_fp_wo_ext}_{clip_name}_{frame_indice}.jpg"
        local_path = f"{save_folder}/{file_base_fp}"

        save_list = []        
        # remove row, col and temporal repeat
        if data_type == "lidar":
            to_show = undo_row_col_temporal_repeat(to_show, repeat_row, repeat_col, repeat_temporal)  # [b, c, t, h, w]
            to_show, _ = unnormalize_and_reduce_channels(
                to_show,
                dataset_config["max_range"],
                dataset_config["min_range"],
                dataset_config["min_value"],
                dataset_config["inverse_depth"],
                dataset_config["to_three_channels"],
                self.args.near_buffer,
                self.args.far_buffer,
                dataset_config["inv_depth_threshold"],
            )  # b, t, h, w

        ###################################
        # save the video
        vid_save_path = local_path
        if data_type == "lidar":
            to_show_grid = colorcode_data(to_show[batch_index], dataset_config)  # t, 3, h, w
            to_show_grid = to_show_grid.permute(1, 0, 2, 3)  # [c, t, Hx2, W]
        else:
            to_show = (to_show + 1).clamp(0, 2) / 2
            to_show_grid = rearrange(to_show, "b c t h w -> c t h (b w)")  # [c, t, Hx2, W]

        save_img_or_video(
            to_show_grid,
            vid_save_path.split(".jpg")[0],  # remove .mp4
            fps=save_video_fps,
        )
        log.info(f"save video to {vid_save_path}")
        save_list.append(vid_save_path)

        ###################################
        # sample the middle frame for visualization
        _T = to_show.shape[1]
        if _T > 1:
            to_show = to_show[:, [0, _T // 2, _T - 1]]  # [b, 3, h, w]

        if data_type == "lidar":
            H = to_show.shape[2]

            range_map_input = to_show[:, :, : H // 2, :]
            range_map_recon = to_show[:, :, H // 2 :, :]

            range_map_input = range_map_input[batch_index]  # [t,h,w]
            range_map_recon = range_map_recon[batch_index]  # [t,h,w]

            pil_media = render_range_image(range_map_input, range_map_recon)
            pil_media.save(local_path.replace(".jpg", "_pointcloud.jpg"))
            save_list.append(local_path.replace(".jpg", "_pointcloud.jpg"))

        return save_list

    def sample(self, dset_name, save_folder, data_batch, c_iter_idx, frame_idx=0):
        """Generate samples from the model

        Args:
            dset_name: Dataset name
            save_folder: Output folder path
            data_batch: Batch of input data
            c_iter_idx: Sample iteration index
            frame_idx: Frame index within the sample (default: 0)

        Returns:
            str: Path to the generated 5-row visualization image
        """

        raw_data, x0, condition = self.model.get_data_and_condition(data_batch)

        seed = 1 if self.args.guidance > 0 else np.random.randint(0, 2**30 - 1)
        sample = self.model.generate_samples_from_batch(
            data_batch,
            guidance=self.args.guidance,
            state_shape=x0.shape[1:],
            n_sample=x0.shape[0],
            is_negative_prompt=False,
            num_steps=self.args.ddim_iters,
            sigma_min=self.args.sigma_min,
            seed=seed,
            condition_latent=x0
        )

        lidar_latent_gen, rgb_latent_gen = self.model.split_latent_state(sample)
        lidar_latent_input, rgb_latent_input = self.model.split_latent_state(x0)

        if hasattr(self.model, "decode"):
            lidar_gen = self.model.vae.decode_lidar(lidar_latent_gen)  # [b, c, t, h, w]
            lidar_input = self.model.vae.decode_lidar(lidar_latent_input)

            rgb_latent_gen = rearrange(rgb_latent_gen, "b c (t v) h w -> (b v) c t h w", v=self.n_views)
            rgb_gen = self.model.vae.decode_image(rgb_latent_gen)
            rgb_gen = rearrange(rgb_gen, "(b v) c t h w -> b c (t v) h w", v=self.n_views)


            rgb_latent_input = rearrange(rgb_latent_input, "b c (t v) h w -> (b v) c t h w", v=self.n_views)
            rgb_input = self.model.vae.decode_image(rgb_latent_input)
            rgb_input = rearrange(rgb_input, "(b v) c t h w -> b c (t v) h w", v=self.n_views)

            lidar_to_show = torch.cat([lidar_input, lidar_gen], dim=-2).float().cpu()  # [b, c, t, h, w]

        base_fp_wo_ext = f"DataParallelID{self.data_parallel_id:04d}_Sample_Iter{c_iter_idx:09d}"

        batch_index = 0
        clip_name = data_batch["__key__"][batch_index]
        # Use frame_idx for consistent naming across all frames
        sample_id = f"{base_fp_wo_ext}_{clip_name}_frame{frame_idx:04d}"

        # ── 1. Range image (color-coded) + point cloud render ──────────────
        lidar_vis = self.save_vis(data_batch, lidar_to_show, save_folder, base_fp_wo_ext+"_lidar", dset_name, False, data_type="lidar")
        # lidar_vis[0] = range image jpg  (kept as-is)
        # lidar_vis[1] = point cloud jpg  (kept as-is)

        # ── 2. Raw range map (.npy) for generated lidar ─────────────────────
        dataset_config = COMMONDATA_CONFIG[dset_name]
        lidar_raw = undo_row_col_temporal_repeat(
            lidar_to_show,
            dataset_config["repeat_row"],
            dataset_config["repeat_col"],
            dataset_config["repeat_temporal"],
        )  # [b, c, t, h, w]
        lidar_raw, _ = unnormalize_and_reduce_channels(
            lidar_raw,
            dataset_config["max_range"],
            dataset_config["min_range"],
            dataset_config["min_value"],
            dataset_config["inverse_depth"],
            dataset_config["to_three_channels"],
            self.args.near_buffer,
            self.args.far_buffer,
            dataset_config["inv_depth_threshold"],
        )  # [b, t, h, w]
        H = lidar_raw.shape[2]
        range_map_gen = lidar_raw[batch_index, :, H // 2 :, :].numpy()  # [t, h/2, w]
        npy_path = f"{save_folder}/{sample_id}_range_map_gen.npy"
        np.save(npy_path, range_map_gen)
        log.info(f"saved raw range map to {npy_path}")

        # ── 3. PCD files (input + generated) ────────────────────────────────
        range_map_input = lidar_raw[batch_index, :, : H // 2, :].numpy()  # [t, h/2, w]
        for t_idx in range(range_map_gen.shape[0]):
            pts_gen   = range_map_to_point_cloud(range_map_gen[t_idx])
            pts_input = range_map_to_point_cloud(range_map_input[t_idx])
            save_pcd(pts_gen,   f"{save_folder}/{sample_id}_frame{t_idx:02d}_gen.pcd")
            save_pcd(pts_input, f"{save_folder}/{sample_id}_frame{t_idx:02d}_input.pcd")
        log.info(f"saved pcd files to {save_folder}")

        # ── 3. Overlay (lidar projected onto RGB) ───────────────────────────
        # Overlay requires camera_intrinsics_* keys which may not be present
        # in multiview inference mode — skip gracefully if missing.
        overlay_path = None
        try:
            overlay_path = self.project_lidar_to_rgb(data_batch, save_folder, dset_name, base_fp_wo_ext, lidar_to_show, rgb_gen.float(), batch_index=0)
        except (KeyError, Exception) as e:
            import traceback
            log.warning(f"Skipping overlay (camera intrinsics not available): {e}\n{traceback.format_exc()}")

        # ── 4. New 4-row visualization layout ───────────────────────────────
        output_path = f"{save_folder}/{sample_id}.jpg"

        # Resolve which mp4 indices were used (passed via args or default)
        view_indices_used = getattr(self.args, '_current_view_indices', [4, 0, 5])

        # Row 1: Input RGB views (3 views used for generation)
        row1_path = self._create_rgb_input_row(data_batch, save_folder, sample_id, batch_index=0, frame_index=0)

        # Row 2: Generated point cloud reprojected to input RGB views
        row2_path = self._create_reprojection_row(
            data_batch, save_folder, sample_id, dset_name,
            lidar_to_show, rgb_gen.float(), batch_index=0, frame_index=0
        )

        # Row 3: Generated range map with camera FOV boxes
        row3_path = self._create_range_map_with_fov(
            range_map_gen[0], save_folder, sample_id, dset_name, data_batch, view_indices_used
        )

        # Row 4: Point cloud renders (front + top-down) with FOV frustums on top-down
        row4_path = self._create_dual_pointcloud_row_with_frustum(
            range_map_gen[0], save_folder, sample_id, data_batch, view_indices_used
        )

        # Merge all 4 rows
        merge_images_vertically([row1_path, row2_path, row3_path, row4_path], output_path)
        log.info(f"saved 4-row visualization to {output_path}")

        distributed.barrier()
        return output_path

    def sample_raw(self, data_batch, c_iter_idx, frame_idx=0, dset_name: str = "images_to_lidar"):
        """Run diffusion and return raw range map + decoded RGB tensors.

        Unlike `sample()`, this method does NOT produce any visualization and
        does NOT call `distributed.barrier()`. It is intended for multi-pass
        pipelines (e.g. dual LiDAR runner) that need to aggregate results from
        multiple inference calls before rendering.

        Returns:
            dict with keys:
              - 'range_map_gen': np.ndarray (t, h, w), unnormalized generated range map
              - 'range_map_input': np.ndarray (t, h, w), unnormalized condition range map
                                   (zeros in inference mode since condition is dummy)
              - 'lidar_to_show': torch.Tensor (b, c, t, 2h, w), concat of input+gen for save_vis/projection
              - 'rgb_gen': torch.Tensor (b, c, v*t, h, w), decoded RGB of generated views
              - 'rgb_input': torch.Tensor (b, c, v*t, h, w), decoded RGB of input views
        """
        raw_data, x0, condition = self.model.get_data_and_condition(data_batch)

        seed = 1 if self.args.guidance > 0 else np.random.randint(0, 2**30 - 1)
        sample = self.model.generate_samples_from_batch(
            data_batch,
            guidance=self.args.guidance,
            state_shape=x0.shape[1:],
            n_sample=x0.shape[0],
            is_negative_prompt=False,
            num_steps=self.args.ddim_iters,
            sigma_min=self.args.sigma_min,
            seed=seed,
            condition_latent=x0,
        )

        lidar_latent_gen, rgb_latent_gen = self.model.split_latent_state(sample)
        lidar_latent_input, rgb_latent_input = self.model.split_latent_state(x0)

        lidar_gen = self.model.vae.decode_lidar(lidar_latent_gen)
        lidar_input = self.model.vae.decode_lidar(lidar_latent_input)

        rgb_latent_gen = rearrange(rgb_latent_gen, "b c (t v) h w -> (b v) c t h w", v=self.n_views)
        rgb_gen = self.model.vae.decode_image(rgb_latent_gen)
        rgb_gen = rearrange(rgb_gen, "(b v) c t h w -> b c (t v) h w", v=self.n_views)

        rgb_latent_input = rearrange(rgb_latent_input, "b c (t v) h w -> (b v) c t h w", v=self.n_views)
        rgb_input = self.model.vae.decode_image(rgb_latent_input)
        rgb_input = rearrange(rgb_input, "(b v) c t h w -> b c (t v) h w", v=self.n_views)

        lidar_to_show = torch.cat([lidar_input, lidar_gen], dim=-2).float().cpu()

        # Decode range map to unnormalized values
        dataset_config = COMMONDATA_CONFIG[dset_name]
        lidar_raw = undo_row_col_temporal_repeat(
            lidar_to_show,
            dataset_config["repeat_row"],
            dataset_config["repeat_col"],
            dataset_config["repeat_temporal"],
        )
        lidar_raw, _ = unnormalize_and_reduce_channels(
            lidar_raw,
            dataset_config["max_range"],
            dataset_config["min_range"],
            dataset_config["min_value"],
            dataset_config["inverse_depth"],
            dataset_config["to_three_channels"],
            self.args.near_buffer,
            self.args.far_buffer,
            dataset_config["inv_depth_threshold"],
        )
        H = lidar_raw.shape[2]
        range_map_input = lidar_raw[0, :, : H // 2, :].numpy()
        range_map_gen = lidar_raw[0, :, H // 2 :, :].numpy()

        return {
            "range_map_gen": range_map_gen,
            "range_map_input": range_map_input,
            "lidar_to_show": lidar_to_show,
            "rgb_gen": rgb_gen.float(),
            "rgb_input": rgb_input.float(),
        }

    # Visualization order: reorder model views for display
    # With --view_indices 0 4 5: image_rgb_0=front, image_rgb_1=rear_left, image_rgb_2=rear_right
    # Display as [rear_left, front, rear_right] → [1, 0, 2]
    VIS_VIEW_ORDER = [1, 0, 2]

    def _create_rgb_input_row(self, data_batch, save_folder, sample_id, batch_index=0, frame_index=0):
        """Create Row 1: Horizontal concatenation of 3 input RGB views.

        Display order: [rear_left, front, rear_right] for surround-view visualization.
        """
        rgb_list = []
        for c_view_idx in self.VIS_VIEW_ORDER:
            key = f"image_rgb_{c_view_idx}"
            if key in data_batch:
                rgb = data_batch[key][batch_index, :, frame_index]  # [3, H, W]
                rgb = (rgb.clamp(-1, 1) + 1) / 2  # [-1,1] → [0,1]
                rgb_np = rgb.permute(1, 2, 0).float().cpu().numpy()  # [H, W, 3] - convert to float32 first
                rgb_list.append((rgb_np * 255).astype(np.uint8))

        if not rgb_list:
            # Fallback: create black placeholder
            rgb_list = [np.zeros((720, 1280, 3), dtype=np.uint8) for _ in range(3)]

        row1_img = np.concatenate(rgb_list, axis=1)  # [H, W*3, 3]
        row1_path = f"{save_folder}/{sample_id}_row1_rgb_inputs.jpg"
        Image.fromarray(row1_img).save(row1_path)
        return row1_path

    def _create_reprojection_row(self, data_batch, save_folder, sample_id, dset_name,
                                  lidar_to_show, rgb_to_show, batch_index=0, frame_index=0):
        """Create Row 2: Generated LiDAR point cloud reprojected onto input RGB views in order [4, 0, 5].

        Note: For multi-view inference without camera intrinsics, this falls back to RGB inputs.
        """
        # Check if camera intrinsics are available
        # In multi-view inference, views are named 0,1,2 (not the physical camera indices)
        has_intrinsics = all(f"camera_intrinsics_{i}" in data_batch for i in range(3))

        if not has_intrinsics:
            log.info("Camera intrinsics not available - Row 2 showing RGB inputs instead of reprojection")
            # Fallback: just show the RGB inputs (same as Row 1)
            rgb_list = []
            for c_view_idx in range(3):  # image_rgb_0, image_rgb_1, image_rgb_2
                key = f"image_rgb_{c_view_idx}"
                if key in data_batch:
                    rgb = data_batch[key][batch_index, :, frame_index]  # [3, H, W]
                    rgb = (rgb.clamp(-1, 1) + 1) / 2  # [-1,1] → [0,1]
                    rgb_np = rgb.permute(1, 2, 0).float().cpu().numpy()
                    rgb_list.append((rgb_np * 255).astype(np.uint8))

            if rgb_list:
                row2_img = np.concatenate(rgb_list, axis=1)
            else:
                row2_img = np.zeros((720, 1280*3, 3), dtype=np.uint8)

            row2_path = f"{save_folder}/{sample_id}_row2_reprojection.jpg"
            Image.fromarray(row2_img).save(row2_path)
            return row2_path

        # Actual reprojection (only when camera intrinsics are available)
        try:
            input_points_compensated, recon_points_compensated = self.get_motion_compensated_points(
                data_batch, lidar_to_show, dset_name, batch_index, frame_index
            )

            overlaid_rgb_list = []
            rgb_to_show = torch.clamp(rgb_to_show + 1, 0, 2) / 2  # B, 3, V*T, H, W

            for c_view_idx in self.VIS_VIEW_ORDER:  # display order: [rear_left, front, rear_right]
                _, camera_intrinsics, camera_2_lidar, _ = self.parse_data_batch_for_projection(data_batch, c_view_idx)
                # camera_2_lidar shape: [T, 4, 4] where T=1 (single-frame inference)
                # Always use index 0 since we process one frame at a time
                visual_lidar_input, visual_lidar_recon = project_lidar_to_rgb_impl(
                    camera_intrinsics, camera_2_lidar[0],
                    input_points_compensated, recon_points_compensated
                )

                # apply the same image transformation
                visual_lidar = np.stack([visual_lidar_input, visual_lidar_recon], axis=0)  # 2, H, W, 3
                visual_lidar = visual_lidar.transpose(0, 3, 1, 2)  # N, 3, H, W
                visual_lidar = self.img_transform(torch.from_numpy(visual_lidar)).numpy()[1]  # use recon (index 1)

                # overlap rgb — only blend where LiDAR points exist, keep original RGB elsewhere
                rgb = rgb_to_show[batch_index, :, c_view_idx].cpu().numpy()  # 3, H, W

                mask = visual_lidar.sum(axis=0) > 0  # [H, W] — pixels with LiDAR points
                overlaid_rgbs = rgb.copy()
                overlaid_rgbs[:, mask] = (visual_lidar[:, mask] * 0.7 + rgb[:, mask] * 0.3).clip(0, 1)
                overlaid_rgbs = overlaid_rgbs.transpose(1, 2, 0)  # H, W, 3
                overlaid_rgb_list.append(overlaid_rgbs)

            row2_img = np.concatenate(overlaid_rgb_list, axis=1)  # H, W*n_views, 3
            row2_path = f"{save_folder}/{sample_id}_row2_reprojection.jpg"
            Image.fromarray((row2_img * 255).astype(np.uint8)).save(row2_path)
            return row2_path

        except Exception as e:
            log.warning(f"Reprojection row failed: {e}, using RGB inputs as fallback")
            # Fallback: show RGB inputs
            rgb_list = []
            for c_view_idx in range(3):
                key = f"image_rgb_{c_view_idx}"
                if key in data_batch:
                    rgb = data_batch[key][batch_index, :, frame_index]
                    rgb = (rgb.clamp(-1, 1) + 1) / 2
                    rgb_np = rgb.permute(1, 2, 0).float().cpu().numpy()
                    rgb_list.append((rgb_np * 255).astype(np.uint8))

            if rgb_list:
                row2_img = np.concatenate(rgb_list, axis=1)
            else:
                row2_img = np.zeros((720, 1280*3, 3), dtype=np.uint8)

            row2_path = f"{save_folder}/{sample_id}_row2_reprojection.jpg"
            Image.fromarray(row2_img).save(row2_path)
            return row2_path

    def _create_aligned_range_map_row(self, lidar_input, save_folder, sample_id, dset_name, batch_index=0):
        """Create Row 3: Feature-aligned range map (condition input to diffusion model)."""
        dataset_config = COMMONDATA_CONFIG[dset_name]

        # lidar_input is already decoded from VAE latent - it's the condition/input
        # lidar_input shape: [b, c, t, h, w] (5D)
        lidar_for_vis = lidar_input.float().cpu()  # Keep as [b, c, t, h, w]

        lidar_raw = undo_row_col_temporal_repeat(
            lidar_for_vis,
            dataset_config["repeat_row"],
            dataset_config["repeat_col"],
            dataset_config["repeat_temporal"],
        )
        lidar_raw, _ = unnormalize_and_reduce_channels(
            lidar_raw,
            dataset_config["max_range"],
            dataset_config["min_range"],
            dataset_config["min_value"],
            dataset_config["inverse_depth"],
            dataset_config["to_three_channels"],
            self.args.near_buffer,
            self.args.far_buffer,
            dataset_config["inv_depth_threshold"],
        )

        # Take first frame
        range_map_aligned = lidar_raw[batch_index, 0]  # [h, w]

        # Color-code using same method as generated output
        range_colored = colorcode_data(range_map_aligned.unsqueeze(0), dataset_config)  # [1, 3, h, w]
        range_colored = range_colored[0].permute(1, 2, 0).numpy()  # [h, w, 3]
        range_img = (range_colored * 255).astype(np.uint8)

        row3_path = f"{save_folder}/{sample_id}_row3_aligned_range.jpg"
        Image.fromarray(range_img).save(row3_path)
        return row3_path

    def _create_dual_pointcloud_row(self, range_map_gen, save_folder, sample_id):
        """Create Row 4: Two point cloud views (front + top-down)."""
        from cosmos_predict1.utils.visualize.point_cloud import visualize_point_cloud, CAMERA_VIEWS

        pts = range_map_to_point_cloud(range_map_gen)
        n_pts = pts.shape[0]
        colors = np.array([[0, 0.651, 0.929]] * n_pts, dtype=np.float32)  # cyan

        # Front view
        front_img = visualize_point_cloud(
            pts, colors,
            point_size=0.3,
            camera_position=CAMERA_VIEWS["front_view_1"],
            width=1280,
            height=720,
            range=100,
            opacity=1.0,
            bgcolor=(0, 0, 0)
        )

        # Top-down view
        top_img = visualize_point_cloud(
            pts, colors,
            point_size=0.3,
            camera_position=CAMERA_VIEWS["top_down_view_1"],
            width=1280,
            height=720,
            range=100,
            opacity=1.0,
            bgcolor=(0, 0, 0)
        )

        row4_img = np.concatenate([front_img, top_img], axis=1)  # [H, W*2, 3]
        row4_path = f"{save_folder}/{sample_id}_row4_pointclouds.jpg"
        Image.fromarray(row4_img).save(row4_path)
        return row4_path

    # ── Camera display metadata (FOV read from CAMERA_FOVS, heading from extrinsics) ──
    CAMERA_INFO = {
        0: {"name": "front_wide",  "fov": 120.0, "color": (0, 255, 0)},
        1: {"name": "cross_left",  "fov": 120.0, "color": (255, 165, 0)},
        2: {"name": "cross_right", "fov": 120.0, "color": (0, 165, 255)},
        3: {"name": "rear_tele",   "fov": 30.0,  "color": (128, 0, 128)},
        4: {"name": "rear_left",   "fov": 70.0,  "color": (255, 0, 0)},
        5: {"name": "rear_right",  "fov": 70.0,  "color": (0, 0, 255)},
    }

    def _get_camera_pose_from_databatch(self, data_batch, c_view_idx):
        """Extract camera position and forward direction (in lidar frame) from data_batch.

        Returns:
            cam_pos: (3,) np array — camera origin in lidar frame
            cam_forward: (3,) np array — unit forward direction (OpenCV camera +Z)
        """
        key = f"camera_c2lidar_transform_{c_view_idx}"
        c2l = data_batch[key]  # shape [B=1, T=1, 4, 4]
        # Index to [4, 4]
        while c2l.ndim > 2:
            c2l = c2l[0]
        c2l = c2l.cpu().numpy().astype(np.float64)
        cam_pos = c2l[:3, 3]
        cam_forward = c2l[:3, 2]  # OpenCV: camera +Z is forward
        norm = np.linalg.norm(cam_forward)
        if norm > 1e-8:
            cam_forward = cam_forward / norm
        return cam_pos, cam_forward

    def _create_range_map_with_fov(self, range_map_gen, save_folder, sample_id, dset_name,
                                    data_batch, view_indices_used):
        """Create range map row with camera FOV coverage boxes overlaid.

        Range map azimuth convention (from range_map_to_ray_directions):
            azimuth = np.linspace(π, -π, W)  → col 0 = +π (rear), col W/2 = 0 (forward)
            col(az_deg) = ((180 - az_deg) mod 360) / 360 * W

        Camera heading is computed from actual camera_c2lidar extrinsic.
        """
        dataset_config = COMMONDATA_CONFIG[dset_name]
        range_colored = colorcode_data(
            torch.from_numpy(range_map_gen).unsqueeze(0), dataset_config
        )  # [1, 3, H, W]
        range_img = (range_colored[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8).copy()
        H, W = range_img.shape[:2]

        def az_to_col(az_deg):
            return int(((180.0 - az_deg) % 360.0) / 360.0 * W) % W

        for c_view_idx, mp4_idx in enumerate(view_indices_used):
            info = self.CAMERA_INFO.get(mp4_idx)
            if info is None:
                continue
            fov = info["fov"]
            color = info["color"]

            # Heading from extrinsic (camera forward projected onto lidar xy plane)
            _, cam_forward = self._get_camera_pose_from_databatch(data_batch, c_view_idx)
            heading_deg = float(np.degrees(np.arctan2(cam_forward[1], cam_forward[0])))

            # Azimuth range spanned by this camera
            az_left_edge  = heading_deg + fov / 2.0  # CCW edge (higher az)
            az_right_edge = heading_deg - fov / 2.0  # CW edge (lower az)

            # Map to columns. Note: az_to_col decreases as az_deg increases,
            # so the "left edge az" → smaller col, "right edge az" → larger col
            col_at_left_edge  = az_to_col(az_left_edge)
            col_at_right_edge = az_to_col(az_right_edge)

            thickness = 2
            if col_at_left_edge < col_at_right_edge:
                cv2.rectangle(range_img, (col_at_left_edge, 0),
                              (col_at_right_edge, H - 1), color, thickness)
            else:
                # Wraps around column boundary (near rear)
                cv2.rectangle(range_img, (col_at_left_edge, 0),
                              (W - 1, H - 1), color, thickness)
                cv2.rectangle(range_img, (0, 0),
                              (col_at_right_edge, H - 1), color, thickness)

            # Label at the center column (handle wrap)
            if col_at_left_edge < col_at_right_edge:
                col_center = (col_at_left_edge + col_at_right_edge) // 2
            else:
                col_center = ((col_at_left_edge + col_at_right_edge + W) // 2) % W
            label = f"{info['name']} ({fov:.0f}°)"
            cv2.putText(range_img, label, (max(col_center - 50, 5), 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        row_path = f"{save_folder}/{sample_id}_row3_range_fov.jpg"
        Image.fromarray(range_img).save(row_path)
        return row_path

    def _render_bev_image(self, pts, bev_range=100.0, size=720):
        """Render a top-down BEV image from 3D points.

        BEV convention:
            image center = lidar origin (ego)
            image -y axis (up)   = lidar +x (forward)
            image -x axis (left) = lidar +y (left)

        Args:
            pts: (N, 3) lidar-frame points (x=forward, y=left, z=up)
            bev_range: half-width in meters (default ±100m)
            size: output image size in pixels (square)

        Returns:
            bev_img: (size, size, 3) uint8
            meter_per_px: float
        """
        from matplotlib import cm
        meter_per_px = (2.0 * bev_range) / size
        bev_img = np.zeros((size, size, 3), dtype=np.uint8)

        if pts.shape[0] == 0:
            return bev_img, meter_per_px

        # Filter points within BEV range
        mask = (np.abs(pts[:, 0]) < bev_range) & (np.abs(pts[:, 1]) < bev_range)
        pts_in = pts[mask]
        if pts_in.shape[0] == 0:
            cv2.circle(bev_img, (size // 2, size // 2), 4, (255, 255, 255), -1)
            return bev_img, meter_per_px

        # Convert to pixel coordinates
        px_x = (size // 2 - pts_in[:, 1] / meter_per_px).astype(np.int32)
        px_y = (size // 2 - pts_in[:, 0] / meter_per_px).astype(np.int32)
        valid = (px_x >= 0) & (px_x < size) & (px_y >= 0) & (px_y < size)
        px_x = px_x[valid]
        px_y = px_y[valid]
        z_vals = pts_in[valid, 2]

        # Color by height (z)
        z_norm = np.clip((z_vals + 2.0) / 10.0, 0.0, 1.0)  # -2m → 8m
        cmap = cm.get_cmap("viridis")
        rgba = cmap(z_norm)
        rgb = (rgba[:, :3] * 255).astype(np.uint8)
        bev_img[px_y, px_x] = rgb

        # Ego marker and range rings
        cv2.circle(bev_img, (size // 2, size // 2), 5, (255, 255, 255), -1)
        for r_m in [25, 50, 75]:
            r_px = int(r_m / meter_per_px)
            cv2.circle(bev_img, (size // 2, size // 2), r_px, (60, 60, 60), 1)

        return bev_img, meter_per_px

    def _create_dual_pointcloud_row_with_frustum(self, range_map_gen, save_folder, sample_id,
                                                  data_batch, view_indices_used):
        """Create point cloud row: front view (plotly) + top-down BEV with FOV frustums.

        Frustum vertices use actual camera extrinsics (position + forward from c2l transform).
        """
        from cosmos_predict1.utils.visualize.point_cloud import visualize_point_cloud, CAMERA_VIEWS

        pts = range_map_to_point_cloud(range_map_gen)
        n_pts = pts.shape[0]
        colors = np.array([[0, 0.651, 0.929]] * n_pts, dtype=np.float32)

        # Front view: reuse plotly renderer (no overlay)
        front_img = visualize_point_cloud(
            pts, colors,
            point_size=0.3,
            camera_position=CAMERA_VIEWS["front_view_1"],
            width=1280, height=720, range=100, opacity=1.0, bgcolor=(0, 0, 0)
        )

        # Top-down BEV: render our own so we control the coordinate system
        bev_range = 100.0
        bev_size = 720
        top_img, meter_per_px = self._render_bev_image(pts, bev_range=bev_range, size=bev_size)

        def lidar_to_px(x_lidar, y_lidar):
            px_x = int(bev_size // 2 - y_lidar / meter_per_px)
            px_y = int(bev_size // 2 - x_lidar / meter_per_px)
            return (px_x, px_y)

        for c_view_idx, mp4_idx in enumerate(view_indices_used):
            info = self.CAMERA_INFO.get(mp4_idx)
            if info is None:
                continue
            fov = info["fov"]
            color = info["color"]

            # Extract actual camera position and forward direction in lidar frame
            cam_pos, cam_forward = self._get_camera_pose_from_databatch(data_batch, c_view_idx)
            heading_rad = np.arctan2(cam_forward[1], cam_forward[0])
            half_fov_rad = np.radians(fov / 2.0)

            # Frustum apex at actual camera position (projected to BEV)
            apex_px = lidar_to_px(cam_pos[0], cam_pos[1])

            # Frustum length in meters — extend to image boundary conservatively
            frustum_len_m = 60.0

            left_angle  = heading_rad + half_fov_rad
            right_angle = heading_rad - half_fov_rad

            def endpoint_px(angle_rad, length_m):
                ex = cam_pos[0] + length_m * np.cos(angle_rad)
                ey = cam_pos[1] + length_m * np.sin(angle_rad)
                return lidar_to_px(ex, ey)

            pt_left  = endpoint_px(left_angle,  frustum_len_m)
            pt_right = endpoint_px(right_angle, frustum_len_m)

            cv2.line(top_img, apex_px, pt_left,  color, 2, cv2.LINE_AA)
            cv2.line(top_img, apex_px, pt_right, color, 2, cv2.LINE_AA)

            # Arc at far end
            n_arc = 24
            arc_pts = []
            for i in range(n_arc + 1):
                a = right_angle + (left_angle - right_angle) * i / n_arc
                arc_pts.append(endpoint_px(a, frustum_len_m))
            for i in range(len(arc_pts) - 1):
                cv2.line(top_img, arc_pts[i], arc_pts[i + 1], color, 1, cv2.LINE_AA)

            # Camera mount dot
            cv2.circle(top_img, apex_px, 4, color, -1)

            # Label near the arc midpoint
            mid_angle = (left_angle + right_angle) / 2.0
            label_px = endpoint_px(mid_angle, frustum_len_m * 0.75)
            cv2.putText(top_img, info["name"],
                        (max(label_px[0] - 30, 5), max(label_px[1], 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        # Ensure both rows have the same height for concatenation
        if front_img.shape[0] != top_img.shape[0]:
            target_h = min(front_img.shape[0], top_img.shape[0])
            front_img = cv2.resize(front_img, (int(front_img.shape[1] * target_h / front_img.shape[0]), target_h))
            top_img = cv2.resize(top_img, (int(top_img.shape[1] * target_h / top_img.shape[0]), target_h))

        row_path = f"{save_folder}/{sample_id}_row4_pc_frustum.jpg"
        merged = np.concatenate([front_img, top_img], axis=1)
        Image.fromarray(merged).save(row_path)
        return row_path

    def _timing_frame_update(self, frame_id: str, key: str, ts: float):
        """Append or update a frame entry in the stage timing JSON (best-effort)."""
        timing_dir = getattr(self.args, "timing_dir", None)
        stage_id   = getattr(self.args, "timing_stage", "stage4_lidar")
        if not timing_dir:
            return
        import json, pathlib
        p = pathlib.Path(timing_dir) / f"{stage_id}.json"
        try:
            data = json.loads(p.read_text()) if p.exists() else {
                "stage": stage_id, "start_ts": -1, "end_ts": -1, "exit_code": -1, "frames": []
            }
            frames = data.setdefault("frames", [])
            if key == "start":
                frames.append({"id": frame_id, "start_ts": ts, "end_ts": -1})
            else:  # end
                for f in reversed(frames):
                    if f["id"] == frame_id and f["end_ts"] == -1:
                        f["end_ts"] = ts
                        break
            p.write_text(json.dumps(data, indent=2))
        except Exception:
            pass

    # ──────────────────────────────────────────────────────────────────────────
    # Multi-view mp4 → data_batch builder
    # ──────────────────────────────────────────────────────────────────────────

    def _load_mp4_frames(self, mp4_path: str, frame_indices=None):
        """Load frames from an mp4 as a float32 tensor [N, C, H, W] in [-1, 1]."""
        try:
            import av
            frames = []
            with av.open(mp4_path) as container:
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                all_frames = [f.to_ndarray(format="rgb24") for f in container.decode(stream)]
            if frame_indices is None:
                frame_indices = [0]
            frames = [all_frames[min(i, len(all_frames) - 1)] for i in frame_indices]
        except ImportError:
            from decord import VideoReader
            vr = VideoReader(mp4_path, num_threads=4)
            if frame_indices is None:
                frame_indices = [0]
            frame_indices = [min(i, len(vr) - 1) for i in frame_indices]
            frames = vr.get_batch(frame_indices).asnumpy()
            frames = list(frames)

        import numpy as np
        arr = np.stack(frames, axis=0).astype(np.float32) / 255.0  # [N, H, W, 3]
        tensor = torch.from_numpy(arr).permute(0, 3, 1, 2)  # [N, 3, H, W]
        tensor = self.img_transform(tensor)                  # resize + crop → [N, 3, 704, 1280]
        tensor = tensor * 2.0 - 1.0                         # [0,1] → [-1,1]
        return tensor  # [N, 3, H, W]

    def _build_dummy_metadata(self, n_frames: int = 1):
        """Build dummy pose/timestamp metadata for inference (no motion compensation)."""
        import numpy as np
        # timestamps: 0 → 100_000 µs per frame
        ts_start = np.arange(n_frames, dtype=np.float64) * 100_000.0
        ts_end   = ts_start + 100_000.0
        timestamp_list = np.stack([ts_start, ts_end], axis=1)  # [N, 2]

        # identity relative pose (no motion)
        pose_sensor_start_end = np.tile(np.eye(4, dtype=np.float32)[None], (n_frames, 1, 1))  # [N, 4, 4]

        return (
            torch.from_numpy(timestamp_list).float(),       # [N, 2]
            torch.from_numpy(pose_sensor_start_end).float() # [N, 4, 4]
        )

    def _create_video_from_frames(self, frame_paths: list, output_path: str, fps: float = 24.0):
        """Create MP4 video from a list of image frames.

        Args:
            frame_paths: List of paths to frame images
            output_path: Output video path
            fps: Frames per second
        """
        import cv2
        from PIL import Image

        if not frame_paths:
            log.warning("No frames to create video")
            return

        # Read first frame to get dimensions
        first_img = Image.open(frame_paths[0])
        width, height = first_img.size

        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        for frame_path in frame_paths:
            img = cv2.imread(frame_path)
            if img is not None:
                out.write(img)

        out.release()
        log.info(f"Created video with {len(frame_paths)} frames at {fps} FPS")

    def _compute_camera_intrinsics(self, fov_deg: float, width: int = 1280, height: int = 720):
        """
        Compute camera intrinsic matrix from FOV and image size.

        Args:
            fov_deg: Field of view in degrees
            width: Image width in pixels
            height: Image height in pixels

        Returns:
            3x3 camera intrinsic matrix as numpy array
        """
        import numpy as np
        import math

        # Convert FOV to radians
        fov_rad = math.radians(fov_deg)

        # Compute focal length from FOV
        # For fisheye/wide-angle cameras, use: f = w / (2 * tan(fov/2))
        focal_length = width / (2.0 * math.tan(fov_rad / 2.0))

        # Principal point at image center
        cx = width / 2.0
        cy = height / 2.0

        # Build intrinsic matrix
        K = np.array([
            [focal_length, 0.0, cx],
            [0.0, focal_length, cy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)

        return K

    def _load_ftheta_intrinsics(self, sample_key: str):
        """Load ftheta intrinsics from tar file, matching HD map rendering pipeline.

        Searches for the intrinsic tar in the same location as the HD map renderer:
        1. {input_root}/ftheta_intrinsic/{clip_id}.tar  (dataset-specific)
        2. assets/default_ftheta_intrinsic.tar           (RDS-HQ default)

        Returns dict mapping camera_name → numpy array (11 elements).
        """
        import tarfile, io

        # Extract clip_id from sample_key (strip variation suffix like _Original)
        # sample_key example: "2d23a1f4-..._2445396400000_Original"
        parts = sample_key.rsplit('_', 1)
        clip_id = parts[0] if len(parts) > 1 else sample_key

        # Search paths
        search_paths = []
        # 1. Dataset example assets
        pipeline_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))))))  # cosmos-transfer-lidargen root → Cosmos-Drive-Dreams
        search_paths.append(os.path.join(pipeline_root, "assets", "example", "ftheta_intrinsic", f"{clip_id}.tar"))
        # 2. Lidargen dataset
        search_paths.append(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))), "datasets", "lidar_dataset_release", "ftheta_intrinsic", f"{clip_id}.tar"))
        # 3. Default fallback
        search_paths.append(os.path.join(pipeline_root, "cosmos-drive-dreams-toolkits", "assets", "default_ftheta_intrinsic.tar"))

        intrinsics = {}
        for tar_path in search_paths:
            if os.path.exists(tar_path):
                log.info(f"Loading ftheta intrinsics from {tar_path}")
                try:
                    with tarfile.open(tar_path, 'r') as tf:
                        for member in tf.getmembers():
                            if member.name.endswith('.npy'):
                                f = tf.extractfile(member)
                                arr = np.load(io.BytesIO(f.read()))
                                # Extract camera name: "...ftheta_intrinsic.camera_front_wide_120fov.npy"
                                cam_name = member.name.split('.')[-2]
                                intrinsics[cam_name] = arr
                    if intrinsics:
                        return intrinsics
                except Exception as e:
                    log.warning(f"Failed to load intrinsics from {tar_path}: {e}")

        log.warning("No ftheta intrinsic tar found, will use FOV-based fallback")
        return {}

    def _load_mp4_idx_to_camera_from_profile(self):
        """Build the mp4 index → camera name mapping from the active pipeline profile.

        Looks up the profile via `PIPELINE_PROFILE` env var (default `rds_hq`)
        and falls back to an RDS-HQ-compatible mapping if the profile loader
        is unavailable.
        """
        # Try to import the repo-level profile loader
        here = os.path.dirname(os.path.abspath(__file__))
        # cosmos-transfer-lidargen is 4 levels deep: Cosmos-Drive-Dreams/cosmos-transfer-lidargen/cosmos_predict1/diffusion/inference
        repo_root = os.path.abspath(os.path.join(here, "..", "..", "..", "..", ".."))
        scripts_dir = os.path.join(repo_root, "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        try:
            from pipeline_profile import load_profile  # type: ignore
            profile = load_profile()
            mapping = profile.mp4_index_to_camera
            log.info(f"Loaded mp4→camera mapping from profile '{profile.name}': {mapping}")
            return mapping
        except Exception as e:
            log.warning(f"Failed to load pipeline profile ({e}); falling back to RDS-HQ mapping")
            return {
                0: "camera_front_wide_120fov",
                1: "camera_cross_left_120fov",
                2: "camera_cross_right_120fov",
                3: "camera_rear_tele_30fov",
                4: "camera_rear_left_70fov",
                5: "camera_rear_right_70fov",
            }

    def _get_camera_to_lidar_transform(self, sample_key: str, camera_name: str, frame_idx: int):
        """Compute camera_to_lidar transform from pose data.

        camera_to_lidar = inv(lidar_to_world) @ camera_to_world

        For RDS-HQ, lidar_to_world ≈ vehicle_pose (lidar mounted on vehicle roof).
        """
        import tarfile, io

        parts = sample_key.rsplit('_', 1)
        clip_id = parts[0] if len(parts) > 1 else sample_key

        pipeline_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))))))

        # Load camera pose (camera_to_world)
        pose_tar_path = os.path.join(pipeline_root, "assets", "example", "pose", f"{clip_id}.tar")
        vehicle_pose_tar_path = os.path.join(pipeline_root, "assets", "example", "vehicle_pose", f"{clip_id}.tar")

        camera_to_world = np.eye(4, dtype=np.float32)
        lidar_to_world = np.eye(4, dtype=np.float32)

        try:
            if os.path.exists(pose_tar_path):
                with tarfile.open(pose_tar_path, 'r') as tf:
                    member_name = f"{clip_id}.{frame_idx:06d}.pose.{camera_name}.npy"
                    for m in tf.getmembers():
                        if m.name == member_name:
                            f = tf.extractfile(m)
                            camera_to_world = np.load(io.BytesIO(f.read())).astype(np.float32)
                            break

            if os.path.exists(vehicle_pose_tar_path):
                with tarfile.open(vehicle_pose_tar_path, 'r') as tf:
                    for m in tf.getmembers():
                        if f".{frame_idx:06d}." in m.name and m.name.endswith('.npy'):
                            f = tf.extractfile(m)
                            lidar_to_world = np.load(io.BytesIO(f.read())).astype(np.float32)
                            break
        except Exception as e:
            log.warning(f"Failed to load pose data for {camera_name} frame {frame_idx}: {e}")

        camera_to_lidar = np.linalg.inv(lidar_to_world) @ camera_to_world
        return camera_to_lidar.astype(np.float32)

    def _build_data_batch_from_multiview(
        self,
        sample_dir: str,
        view_indices: list,
        sample_key: str,
        frame_idx: int = 0,
    ) -> dict:
        """
        Build a data_batch dict from multi-view mp4 files.

        Args:
            sample_dir:   path to {multi_view_dir}/{sample_name}_{variation}/
            view_indices: list of 3 mp4 indices to use, e.g. [4, 0, 5]
            sample_key:   string key for this sample (used in output filenames)
            frame_idx:    which frame to extract from each mp4
        """
        import numpy as np

        n_frames = 1  # single-frame inference (sample_n_frames=1 in config)

        # mp4 index → camera name mapping.
        # Loaded from pipeline profile (single source of truth); see
        # scripts/pipeline_profile.py and config/profiles/*.json.
        MP4_IDX_TO_CAMERA = self._load_mp4_idx_to_camera_from_profile()

        # Load real ftheta intrinsics from tar (same source as HD map rendering)
        ftheta_intrinsics = self._load_ftheta_intrinsics(sample_key)

        # Render resolution = intrinsic native resolution (no rescale)
        render_w, render_h = 1280, 720
        orig_w, orig_h = 1280, 720

        # ── RGB views ────────────────────────────────────────────────────────
        rgb_tensors = {}
        camera_intrinsics_dict = {}
        camera_2_lidar_dict = {}

        for c_view_idx, mp4_idx in enumerate(view_indices):
            mp4_path = os.path.join(sample_dir, f"{mp4_idx}.mp4")
            if not os.path.exists(mp4_path):
                raise FileNotFoundError(f"Expected multi-view mp4: {mp4_path}")
            frames = self._load_mp4_frames(mp4_path, frame_indices=[frame_idx])  # [1, 3, H, W]
            # model expects [C, N, H, W] → permute
            rgb_tensors[f"image_rgb_{c_view_idx}"] = frames.permute(1, 0, 2, 3)  # [3, 1, H, W]

            # Load real ftheta intrinsics (matching HD map rendering)
            cam_name = MP4_IDX_TO_CAMERA.get(mp4_idx)
            if cam_name and cam_name in ftheta_intrinsics:
                intr = ftheta_intrinsics[cam_name].copy().astype(np.float32)
                # Determine the native resolution from the intrinsic itself.
                # RDS-HQ stock tars: 1920x1080 → must rescale to 1280x720.
                # Custom profile tars: already 1280x720 → no rescale.
                native_w = float(intr[2])
                native_h = float(intr[3])
                if abs(native_h - render_h) > 1.0 or abs(native_w - render_w) > 1.0:
                    scale = render_h / native_h
                    intr[0] *= scale  # cx
                    intr[1] *= scale  # cy
                    intr[2] = render_w   # width
                    intr[3] = render_h   # height
                    # Rescale bw_poly coefficients: coef[i] *= (1/scale)^i
                    is_bw_poly = intr[-1] > 0
                    if is_bw_poly:
                        for i in range(4, len(intr) - 1):
                            poly_order = i - 4
                            intr[i] *= (1.0 / scale) ** poly_order
                camera_intrinsics_dict[f"camera_intrinsics_{c_view_idx}"] = torch.from_numpy(intr)
            else:
                # Fallback: FOV-based dummy intrinsics
                CAMERA_FOVS = {0: 120.0, 1: 120.0, 2: 120.0, 3: 30.0, 4: 70.0, 5: 70.0}
                fov = CAMERA_FOVS.get(mp4_idx, 90.0)
                K = self._compute_camera_intrinsics(fov, width=render_w, height=render_h)
                camera_intrinsics_dict[f"camera_intrinsics_{c_view_idx}"] = torch.from_numpy(K)

            # Load camera_to_lidar transform from pose data
            c2l = self._get_camera_to_lidar_transform(sample_key, cam_name, frame_idx)
            camera_2_lidar_dict[f"camera_c2lidar_transform_{c_view_idx}"] = torch.from_numpy(c2l).unsqueeze(0)  # [1, 4, 4]

        # ── dummy lidar (zeros — model generates this) ───────────────────────
        from cosmos_predict1.diffusion.training.datasets.lidar_dataset.configs import COMMONDATA_CONFIG
        from cosmos_predict1.utils.lidar_rangemap import normalize_range_map
        dset_cfg = COMMONDATA_CONFIG["images_to_lidar"]
        H_lidar, W_lidar = dset_cfg["lidar_size"]
        lidar_zeros = torch.zeros(3, n_frames, H_lidar, W_lidar)  # [C, T, H, W]

        # ── dummy metadata ───────────────────────────────────────────────────
        timestamp_list, pose_sensor_start_end = self._build_dummy_metadata(n_frames)

        # ── dummy T5 embeddings ──────────────────────────────────────────────
        n_views_plus = self.n_views + 1  # +1 for lidar view
        t5_emb  = torch.zeros(512 * n_views_plus, 1024)
        t5_mask = torch.zeros(512 * n_views_plus)
        t5_mask[0] = 1.0

        # ── view_indices tensor (n_views+1 entries) ──────────────────────────
        view_indices_tensor = torch.arange(n_views_plus)

        batch = {
            "video":                lidar_zeros,
            "__key__":              sample_key,
            "clip_name":            f"multiview-{sample_key}-0",
            "data_type":            "lidar",
            "num_frames":           torch.tensor(n_frames),            # scalar → unsqueeze(0) → [1] 1-D
            "is_preprocessed":      True,
            "image_size":           torch.tensor([H_lidar, W_lidar]),
            "padding_mask":         torch.zeros(1, H_lidar, W_lidar),
            "fps":                  torch.tensor(24.0),               # scalar → unsqueeze(0) → [1] 1-D
            "num_views":            self.n_views,
            "view_indices":         view_indices_tensor,
            "timestamp_list":       timestamp_list,
            "pose_sensor_start_end": pose_sensor_start_end,
            "rgb_frame_indices":    [[frame_idx] * n_frames],
            "t5_text_embeddings":   t5_emb,
            "t5_text_mask":         t5_mask,
        }
        batch.update(rgb_tensors)
        batch.update(camera_intrinsics_dict)
        batch.update(camera_2_lidar_dict)

        # collate into batch-of-1 (add batch dim)
        # Note: is_preprocessed must remain a plain bool (not wrapped in a list)
        # because model.py checks `data_batch[IS_PREPROCESSED_KEY] is True`
        def _add_batch_dim(k, v):
            if k == "is_preprocessed":
                return v  # keep as plain bool
            if isinstance(v, torch.Tensor):
                return v.unsqueeze(0)
            return [v]

        return {k: _add_batch_dim(k, v) for k, v in batch.items()}

    def run_inference_from_multiview(self, multi_view_dir: str, view_indices: list):
        """
        Run LiDAR inference using multi-view mp4 frames as RGB conditioning.

        Scans multi_view_dir for subdirectories containing {0..5}.mp4,
        picks view_indices (default [0,4,5]) as the 3 RGB conditioning views,
        and runs one inference pass per sample.
        """
        self.setup_environment()
        self.load_model()

        os.makedirs(self.args.save_dir, exist_ok=True)

        # collect sample dirs
        sample_dirs = sorted([
            d for d in os.listdir(multi_view_dir)
            if os.path.isdir(os.path.join(multi_view_dir, d))
            and os.path.exists(os.path.join(multi_view_dir, d, f"{view_indices[0]}.mp4"))
        ])

        if not sample_dirs:
            log.warning(f"No valid multi-view sample dirs found in {multi_view_dir}")
            return

        log.info(f"Found {len(sample_dirs)} sample(s) in {multi_view_dir}")

        import time as _time
        dset_name = "images_to_lidar"

        with self.get_context()():
            for c_iter_idx, sample_name in enumerate(sample_dirs):
                sample_dir = os.path.join(multi_view_dir, sample_name)
                log.info(f"[{c_iter_idx+1}/{len(sample_dirs)}] Processing {sample_name}")

                # Create per-scene output folder
                scene_save_dir = os.path.join(self.args.save_dir, sample_name)
                os.makedirs(scene_save_dir, exist_ok=True)

                # Get frame count from first mp4
                import cv2
                first_mp4 = os.path.join(sample_dir, f"{view_indices[0]}.mp4")
                cap = cv2.VideoCapture(first_mp4)
                n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                cap.release()
                log.info(f"  Processing {n_frames} frames at {fps} FPS → {scene_save_dir}")

                frame_id = f"{c_iter_idx:04d}"
                t0 = _time.time()
                self._timing_frame_update(frame_id, "start", t0)

                # Collect all 5-row frame paths for video generation
                row_frame_paths = []

                try:
                    for frame_idx in range(n_frames):
                        if frame_idx % 10 == 0:
                            log.info(f"    Frame {frame_idx+1}/{n_frames}")

                        data_batch = self._build_data_batch_from_multiview(
                            sample_dir=sample_dir,
                            view_indices=view_indices,
                            sample_key=sample_name,
                            frame_idx=frame_idx,
                        )
                        data_batch = self.convert_dtype(data_batch)

                        # Pass view_indices so sample() can draw FOV overlays
                        self.args._current_view_indices = view_indices

                        # sample() saves into per-scene folder
                        row_path = self.sample(dset_name, scene_save_dir, data_batch, c_iter_idx, frame_idx)
                        row_frame_paths.append(row_path)

                        del data_batch
                        torch.cuda.empty_cache()

                    # Generate 5-row video from frames
                    if row_frame_paths:
                        output_video_path = os.path.join(scene_save_dir, f"{sample_name}_5row.mp4")
                        self._create_video_from_frames(row_frame_paths, output_video_path, fps)
                        log.info(f"  saved 5-row video to {output_video_path}")

                except Exception as e:
                    log.warning(f"Skipping {sample_name}: {e}")
                    import traceback; traceback.print_exc()

                t1 = _time.time()
                self._timing_frame_update(frame_id, "end", t1)
                log.info(f"  done in {t1-t0:.2f}s")

        if self.args.context_parallel_size > 1:
            parallel_state.destroy_model_parallel()
            import torch.distributed as dist
            dist.destroy_process_group()

    def run_inference(self):
        self.setup_environment()
        self.load_model()
        """Run inference pipeline"""
        dataloader_train = instantiate(self.config.dataloader_train)
        if dataloader_train is None:
            # Fallback: config.dataloader_train was not merged from experiment config.
            # Build the dataloader directly using the known dataset name.
            log.info("config.dataloader_train is None — building dataloader directly from imagetolidar_dataloader")
            from cosmos_predict1.diffusion.training.datasets.lidar_dataset.imagetolidar_dataloader import (
                get_lidar_dataset,
                dict_collation_fn,
            )
            from torch.utils.data import DataLoader, SequentialSampler

            dataset = get_lidar_dataset("images_to_lidar")
            dataloader_train = DataLoader(
                dataset,
                batch_size=1,
                sampler=SequentialSampler(dataset),
                collate_fn=dict_collation_fn,
            )
        dset_name = "images_to_lidar"
        os.makedirs(self.args.save_dir, exist_ok=True)

        import time as _time
        with self.get_context()():
            for c_iter_idx, data_batch in enumerate(dataloader_train):
                log.info(f"n_iter: {c_iter_idx}")
                frame_id = f"{c_iter_idx:04d}"
                t0 = _time.time()
                self._timing_frame_update(frame_id, "start", t0)

                data_batch = self.convert_dtype(data_batch)
                self.sample(dset_name, self.args.save_dir, data_batch, c_iter_idx)

                t1 = _time.time()
                self._timing_frame_update(frame_id, "end", t1)
                log.info(f"n_iter {c_iter_idx} done in {t1-t0:.2f}s")

                del data_batch
                torch.cuda.empty_cache()
                
        # clean up properly
        if self.args.context_parallel_size > 1:
            parallel_state.destroy_model_parallel()
            import torch.distributed as dist
            dist.destroy_process_group()