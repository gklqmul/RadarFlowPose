"""Selected PointTransformer baseline used for REB3D and MM-Fi."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from point_transformer_pytorch import PointTransformerLayer


class HPEBaseline(nn.Module):
    def __init__(self, num_joints: int, input_dim: int = 128, depth: int = 4):
        super().__init__()
        self.num_joints = num_joints
        self.input_projection = nn.Linear(6, input_dim)
        self.layers = nn.ModuleList(
            [
                PointTransformerLayer(
                    dim=input_dim,
                    pos_mlp_hidden_dim=64,
                    attn_mlp_hidden_mult=4,
                    num_neighbors=16,
                )
                for _ in range(depth)
            ]
        )
        self.regression_head = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_joints * 3),
        )

    def forward(self, point_cloud: torch.Tensor) -> torch.Tensor:
        positions = point_cloud[..., :3].float()
        mask = torch.ones(point_cloud.shape[:2], device=point_cloud.device).bool()
        features = self.input_projection(point_cloud.float())
        for layer in self.layers:
            features = layer(features, positions, mask=mask)
        global_feature = torch.max(features, dim=1)[0]
        coordinates = self.regression_head(global_feature)
        return coordinates.view(point_cloud.shape[0], self.num_joints, 3)

    def compute_loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(prediction, target)
