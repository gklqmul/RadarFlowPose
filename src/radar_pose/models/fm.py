"""Shared Stage 1 and Stage 2 FM definitions for all three datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from radar_pose.data.types import DatasetSpec


class TimeAwareCompressedRadarEncoder(nn.Module):
    """Encode 128 six-channel radar points into 64 latent tokens."""

    def __init__(
        self,
        in_channels: int = 6,
        embed_dim: int = 256,
        num_latents: int = 64,
        normalize_snr: bool = True,
        clone_input: bool = False,
    ):
        super().__init__()
        assert in_channels == 6, "Expected six radar channels"
        self.normalize_snr = normalize_snr
        self.clone_input = clone_input
        self.phys_mlp = nn.Sequential(
            nn.Linear(5, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.time_mlp = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, embed_dim))
        self.fusion = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim), nn.ReLU())
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=4,
            dim_feedforward=embed_dim * 2,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.latents = nn.Parameter(torch.randn(1, num_latents, embed_dim))
        self.compress_attn = nn.MultiheadAttention(embed_dim, num_heads=4, batch_first=True)
        self.norm_out = nn.LayerNorm(embed_dim)

    def forward(self, point_cloud: torch.Tensor) -> torch.Tensor:
        if self.clone_input:
            point_cloud = point_cloud.clone()
        if self.normalize_snr:
            point_cloud[..., 4] = point_cloud[..., 4] / 1000.0
        physical = point_cloud[..., :5]
        time_index = point_cloud[..., 5:]
        features = self.fusion(self.phys_mlp(physical) + self.time_mlp(time_index))
        features = self.transformer(features)
        latents = self.latents.repeat(point_cloud.shape[0], 1, 1)
        compressed, _ = self.compress_attn(query=latents, key=features, value=features)
        return self.norm_out(compressed)


class TemporalAdapter(nn.Module):
    def __init__(self, embed_dim: int = 256, num_heads: int = 4, num_layers: int = 2, num_latents: int = 64):
        super().__init__()
        self.num_latents = num_latents
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, flat_latents: torch.Tensor, batch_size: int, frames: int) -> torch.Tensor:
        embed_dim = flat_latents.shape[-1]
        latents = flat_latents.view(batch_size, frames, self.num_latents, embed_dim)
        latents = latents.permute(0, 2, 1, 3).reshape(batch_size * self.num_latents, frames, embed_dim)
        latents = self.transformer(latents)
        latents = latents.view(batch_size, self.num_latents, frames, embed_dim)
        latents = latents.permute(0, 2, 1, 3).contiguous()
        return latents.reshape(batch_size * frames, self.num_latents, embed_dim)


class CoarseSkeletonHead(nn.Module):
    """Generate a root-relative skeleton using forward kinematics."""

    def __init__(self, latent_dim: int, num_joints: int, parent: tuple[int, ...]):
        super().__init__()
        self.num_joints = num_joints
        self.parent = parent
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.SiLU(),
            nn.Linear(512, (num_joints - 1) * 4),
        )

    def forward(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = latent.shape[0]
        raw = self.mlp(latent).view(batch_size, self.num_joints - 1, 4)
        direction = F.normalize(raw[..., :3], dim=-1, eps=1e-6)
        length = F.softplus(raw[..., 3])
        offsets = torch.zeros(batch_size, self.num_joints, 3, device=latent.device)
        offsets[:, 1:] = direction * length.unsqueeze(-1)
        joints = torch.zeros_like(offsets)
        joints[:, 0] = 0.0
        for joint in range(1, self.num_joints):
            joints[:, joint] = joints[:, self.parent[joint]] + offsets[:, joint]
        return joints, offsets, length


class DirectJointHead(nn.Module):
    def __init__(self, latent_dim: int = 256, num_joints: int = 27):
        super().__init__()
        self.num_joints = num_joints
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.SiLU(),
            nn.Linear(512, num_joints * 3),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.net(latent).view(latent.shape[0], self.num_joints, 3)


class RadarStage1Model(nn.Module):
    """Stage 1: coarse radar-to-pose model used before Stage 2."""

    def __init__(
        self,
        in_channels: int = 6,
        radar_embed_dim: int = 256,
        num_latents: int = 64,
        num_joints: int = 27,
        parent_list: tuple[int, ...] | list[int] | None = None,
        use_direct_head: bool = False,
        spec: DatasetSpec | None = None,
    ):
        super().__init__()
        if spec is not None:
            num_joints = spec.num_joints
            parent_list = spec.parents
            normalize_snr = spec.normalize_snr
        else:
            if parent_list is None:
                raise ValueError("parent_list is required when spec is not provided")
            normalize_snr = True
        self.encoder = TimeAwareCompressedRadarEncoder(
            in_channels,
            radar_embed_dim,
            num_latents,
            normalize_snr=normalize_snr,
            clone_input=True,
        )
        self.temporal_adapter = TemporalAdapter(radar_embed_dim, num_latents=num_latents)
        self.coarse_head = CoarseSkeletonHead(radar_embed_dim, num_joints, tuple(parent_list))
        self.direct_head = DirectJointHead(radar_embed_dim, num_joints)
        self.use_direct_head = use_direct_head
        self.num_joints = num_joints

    def forward(self, radar_sequence: torch.Tensor) -> torch.Tensor:
        batch_size, frames, points, channels = radar_sequence.shape
        assert channels == 6, f"Expected six radar channels, got {channels}"
        latents = self.encoder(radar_sequence.view(batch_size * frames, points, channels))
        latents = self.temporal_adapter(latents, batch_size, frames)
        global_latent = latents.mean(dim=1)
        if self.use_direct_head:
            coarse = self.direct_head(global_latent)
        else:
            coarse, _, _ = self.coarse_head(global_latent)
        return coarse.view(batch_size, frames, self.num_joints, 3)


def stage1_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean per-joint position error over non-padding frames."""
    valid = target.abs().sum(dim=(2, 3)) > 1e-6
    error = torch.norm(prediction - target, dim=-1).mean(dim=-1)
    error = error[valid]
    if error.numel() == 0:
        return torch.tensor(0.0, device=prediction.device)
    return error.mean()


def skeleton_attention_mask(parents: tuple[int, ...], num_joints: int) -> torch.Tensor:
    """Allow attention between each joint and its direct skeleton neighbors."""
    mask = torch.full((num_joints, num_joints), float("-inf"))
    for child, parent in enumerate(parents):
        mask[child, child] = 0.0
        if child != parent:
            mask[child, parent] = 0.0
            mask[parent, child] = 0.0
    return mask


class SingleFrameFlowTransformer(nn.Module):
    """Predict the ODE velocity field conditioned on radar and the coarse pose."""

    def __init__(
        self,
        spec: DatasetSpec,
        radar_in_channels: int = 6,
        embed_dim: int = 512,
        local_radius: float = 0.1,
        nhead: int = 8,
        num_layers: int = 6,
    ):
        super().__init__()
        self.num_joints = spec.num_joints
        self.base_radius = local_radius
        self.nhead = nhead
        self.pc_proj = nn.Linear(radar_in_channels, embed_dim)
        self.joint_embed = nn.Linear(3, embed_dim)
        self.coarse_embed = nn.Linear(3, embed_dim)
        self.diff_embed = nn.Linear(3, embed_dim)
        self.joint_id_embed = nn.Embedding(spec.num_joints, embed_dim)
        self.doppler_head = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, embed_dim))
        self.time_embed = nn.Sequential(nn.Linear(1, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim))
        self.diffusion_proj = nn.Linear(embed_dim * 2, embed_dim)
        layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=2048,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.register_buffer("topo_mask", skeleton_attention_mask(spec.parents, spec.num_joints))
        self.register_buffer("p_idx", torch.tensor(spec.parents).long())
        scales = torch.ones(spec.num_joints)
        scales[list(spec.core_joints)] = 0.6
        scales[list(spec.radius_end_effectors)] = 1.5
        self.register_buffer("radius_scales", scales.view(1, spec.num_joints, 1))
        self.end_effectors = list(spec.radius_end_effectors)
        self.vel_head = nn.Linear(embed_dim, 3)

    def forward(
        self,
        current_pose: torch.Tensor,
        time: torch.Tensor,
        coarse_pose: torch.Tensor,
        raw_radar: torch.Tensor,
    ) -> torch.Tensor:
        _, joints, _ = current_pose.shape
        radar_xyz = raw_radar[:, :, :3]
        radar_doppler = raw_radar[:, :, 3:4]
        memory = self.pc_proj(raw_radar)
        distance = torch.cdist(current_pose, radar_xyz, p=2)
        adaptive_radius = self.radius_scales * self.base_radius
        adaptive_sigma = adaptive_radius / 2.0
        density = torch.exp(-(distance**2) / (2 * adaptive_sigma**2))
        doppler_features = self.doppler_head(radar_doppler)
        denominator = density.sum(dim=-1, keepdim=True) + 1e-6
        local_doppler = torch.einsum("bjn,bnd->bjd", density, doppler_features) / denominator
        current = self.joint_embed(current_pose)
        parent = current[:, self.p_idx, :]
        structure = self.diffusion_proj(torch.cat([current, parent], dim=-1))
        joint_ids = self.joint_id_embed(torch.arange(joints, device=current_pose.device)).unsqueeze(0)
        query = (
            structure
            + self.coarse_embed(coarse_pose)
            + self.diff_embed(current_pose - coarse_pose)
            + joint_ids
            + local_doppler
            + self.time_embed(time).unsqueeze(1)
        )
        spatial_mask = distance > adaptive_radius
        nearest = distance.argmin(dim=-1, keepdim=True)
        rescue = ~torch.zeros_like(spatial_mask).scatter_(-1, nearest, 1).bool()
        spatial_mask = torch.where(spatial_mask.all(dim=-1, keepdim=True), rescue, spatial_mask)
        memory_mask = spatial_mask.repeat_interleave(self.nhead, dim=0)
        refined = self.transformer(
            tgt=query,
            memory=memory,
            tgt_mask=self.topo_mask,
            memory_mask=memory_mask,
        )
        return self.vel_head(refined)


class RadarPoseRefiner(nn.Module):
    """Frozen Stage 1 followed by the flow-matching refiner (Stage 2)."""

    def __init__(
        self,
        in_channels: int = 6,
        radar_embed_dim: int = 256,
        num_latents: int = 64,
        num_joints: int = 27,
        parent_list: tuple[int, ...] | list[int] | None = None,
        refine_embed_dim: int = 512,
        spec: DatasetSpec | None = None,
        local_radius: float = 0.1,
    ):
        super().__init__()
        if spec is None:
            raise ValueError("The unified RadarPoseRefiner requires a DatasetSpec")
        num_joints = spec.num_joints
        parent_list = spec.parents
        self.spec = spec
        self.encoder = TimeAwareCompressedRadarEncoder(
            in_channels,
            radar_embed_dim,
            num_latents,
            normalize_snr=spec.normalize_snr,
            clone_input=False,
        )
        self.temporal_adapter = TemporalAdapter(radar_embed_dim, num_latents=num_latents)
        self.coarse_head = CoarseSkeletonHead(radar_embed_dim, num_joints, tuple(parent_list))
        self.refiner = SingleFrameFlowTransformer(spec, in_channels, refine_embed_dim, local_radius)
        self.parent_dict = {joint: parent for joint, parent in enumerate(spec.parents)}
        self.parent_list = list(spec.parents)
        self.num_joints = num_joints
        self.end_effectors = list(spec.loss_end_effectors)

    def get_coarse_prior(self, radar_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, frames, points, channels = radar_input.shape
        radar_flat = radar_input.view(batch_size * frames, points, channels)
        latents = self.encoder(radar_flat)
        latents = self.temporal_adapter(latents, batch_size, frames)
        coarse, _, _ = self.coarse_head(latents.mean(dim=1))
        return latents, coarse

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        if len(args) == 3:
            current_pose, time, radar_input = args
            with torch.no_grad():
                _, coarse = self.get_coarse_prior(radar_input)
            return self.refiner(current_pose, time, coarse, radar_input.flatten(0, 1))
        if len(args) == 1:
            return self.inference(args[0], **kwargs)
        raise TypeError("RadarPoseRefiner.forward expects either radar or (pose, time, radar)")

    def _flow_loss(self, radar_input: torch.Tensor, target: torch.Tensor, noise_level: float) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch_size, frames = radar_input.shape[:2]
        count = batch_size * frames
        target_flat = target.reshape(count, self.num_joints, 3)
        time = torch.distributions.Beta(2.0, 2.0).sample((count, 1)).to(
            device=radar_input.device,
            dtype=radar_input.dtype,
        )
        time_broadcast = time.view(count, 1, 1)
        with torch.no_grad():
            _, coarse = self.get_coarse_prior(radar_input)
            coarse = coarse.detach()
        if noise_level > 0:
            coarse = coarse + torch.randn_like(coarse) * noise_level * (1.0 - time_broadcast)
        alpha = 3.0 * time_broadcast**2 - 2.0 * time_broadcast**3
        alpha_dot = 6.0 * time_broadcast - 6.0 * time_broadcast**2
        state = (1.0 - alpha) * coarse + alpha * target_flat
        velocity_target = alpha_dot * (target_flat - coarse)
        velocity = self.refiner(state, time, coarse, radar_input.flatten(0, 1))
        unit_loss = F.mse_loss(velocity, velocity_target, reduction="none")
        joint_weights = torch.ones(self.num_joints, device=radar_input.device, dtype=radar_input.dtype)
        joint_weights[self.end_effectors] = 3.0
        time_weights = 1.0 + 2.0 * time_broadcast
        velocity_loss = (unit_loss * time_weights).mean(dim=-1)
        velocity_loss = (velocity_loss * joint_weights.view(1, -1)).mean()
        endpoint = state + (1.0 - time_broadcast) * velocity
        target_lengths, target_directions = self.calc_bone_lengths_and_dirs(target_flat)
        pred_lengths, pred_directions = self.calc_bone_lengths_and_dirs(endpoint)
        geometry_loss = F.mse_loss(pred_lengths, target_lengths)
        direction_loss = F.mse_loss(pred_directions, target_directions)
        total = 100.0 * velocity_loss + 100.0 * geometry_loss + direction_loss
        components = {
            "total": total.detach(),
            "loss_velocity": velocity_loss.detach(),
            "loss_geom": geometry_loss.detach(),
            "loss_dir": direction_loss.detach(),
        }
        return total, components

    def compute_fm_loss(
        self,
        radar_input: torch.Tensor,
        target: torch.Tensor,
        noise_level: float = 0.01,
        eps: float = 1e-4,
    ) -> torch.Tensor:
        del eps
        return self._flow_loss(radar_input, target, noise_level)[0]

    def compute_refine_loss(
        self,
        radar_input: torch.Tensor,
        target: torch.Tensor,
        noise_level: float = 0.01,
        eps: float = 1e-6,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return the mmBody Stage 2 loss and its original component dictionary."""
        del eps
        return self._flow_loss(radar_input, target, noise_level)

    def calc_bone_lengths_and_dirs(self, pose: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        children = sorted(self.parent_dict)
        parents = [self.parent_dict[child] for child in children]
        difference = pose[:, children, :] - pose[:, parents, :]
        return torch.norm(difference, dim=-1), F.normalize(difference, dim=-1, eps=1e-6)

    @torch.no_grad()
    def inference(self, radar_input: torch.Tensor, steps: int = 5, method: str | None = None) -> torch.Tensor:
        self.eval()
        if steps < 1:
            raise ValueError(f"steps must be at least one, got {steps}")
        method = (method or self.spec.fm_solver).lower()
        batch_size, frames = radar_input.shape[:2]
        count = batch_size * frames
        _, coarse = self.get_coarse_prior(radar_input)
        raw_radar = radar_input.flatten(0, 1)
        pose = coarse.clone()
        step_size = 1.0 / float(steps)
        for step in range(steps):
            if method == "euler" and self.spec.name == "mmbody":
                time = torch.full(
                    (count, 1),
                    (step + 0.5) / float(steps),
                    device=radar_input.device,
                    dtype=radar_input.dtype,
                )
                pose = pose + step_size * self.refiner(pose, time, coarse, raw_radar)
            elif method == "euler":
                time = torch.full((count, 1), step / float(steps), device=radar_input.device)
                velocity = self.refiner(pose, time, coarse, raw_radar)
                scale = 1.0 - 0.5 * time.view(-1, 1, 1)
                pose = pose + step_size * scale * velocity
            elif method == "heun":
                time0 = torch.full((count, 1), step / float(steps), device=radar_input.device)
                velocity0 = self.refiner(pose, time0, coarse, raw_radar)
                euler_pose = pose + step_size * velocity0
                time1 = torch.full((count, 1), (step + 1) / float(steps), device=radar_input.device)
                velocity1 = self.refiner(euler_pose, time1, coarse, raw_radar)
                pose = pose + 0.5 * step_size * (velocity0 + velocity1)
            else:
                raise ValueError(f"Unknown integration method: {method}")
        return pose.view(batch_size, frames, self.num_joints, 3)

    @torch.no_grad()
    def inference_with_coarse(
        self, radar_input: torch.Tensor, steps: int = 5, method: str | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return both coarse and refined sequences, as provided by the mmBody model."""
        batch_size, frames = radar_input.shape[:2]
        _, coarse = self.get_coarse_prior(radar_input)
        refined = self.inference(radar_input, steps=steps, method=method)
        return coarse.view(batch_size, frames, self.num_joints, 3), refined

    def load_pretrained_stage1(self, checkpoint_path: str | Path, freeze: bool = True) -> None:
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Stage 1 checkpoint not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        self.load_state_dict(state, strict=False)
        if freeze:
            for name, parameter in self.named_parameters():
                if "refiner" not in name and "update_gate" not in name:
                    parameter.requires_grad = False
