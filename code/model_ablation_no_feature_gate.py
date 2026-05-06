from typing import Tuple

import torch
import torch.nn as nn

from model import (
    AttentivePooling,
    MultiBranchSOHModel as _BaseMultiBranchSOHModel,
    StandardTCNBlock,
)


class TemporalBranchEncoderNoFeatureGate(nn.Module):
    """Temporal branch encoder with the feature gate removed."""

    def __init__(
        self,
        input_dim: int,
        branch_hidden_dim: int = 64,
        fusion_dim: int = 64,
        tcn_levels: int = 3,
        tcn_kernel_size: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_proj = nn.Linear(input_dim, branch_hidden_dim)
        self.tcn = nn.ModuleList(
            [
                StandardTCNBlock(
                    channels=branch_hidden_dim,
                    kernel_size=tcn_kernel_size,
                    dilation=2 ** i,
                    dropout=dropout,
                )
                for i in range(max(1, tcn_levels))
            ]
        )
        self.pool = AttentivePooling(branch_hidden_dim)
        self.token_proj = nn.Sequential(
            nn.LayerNorm(branch_hidden_dim * 2),
            nn.Linear(branch_hidden_dim * 2, fusion_dim),
            nn.GELU(),
            nn.LayerNorm(fusion_dim),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(f"TemporalBranchEncoderNoFeatureGate 期望输入 [B, T, C]，实际得到 {tuple(x.shape)}")
        h = self.input_norm(x)
        h = self.input_proj(h)
        h = h.transpose(1, 2)
        for block in self.tcn:
            h = block(h)
        h = h.transpose(1, 2)
        pooled = self.pool(h)
        last_state = h[:, -1, :]
        token = self.token_proj(torch.cat([pooled, last_state], dim=-1))
        feature_weights = torch.ones(x.size(0), self.input_dim, dtype=x.dtype, device=x.device)
        return token, feature_weights


class MultiBranchSOHModel(_BaseMultiBranchSOHModel):
    """Ablation model that removes FeatureSEGate from each branch."""

    def __init__(
        self,
        charge_input_dim=None,
        discharge_input_dim=None,
        use_charge=True,
        use_discharge=True,
        branch_hidden_dim=64,
        fusion_dim=64,
        tcn_levels=3,
        tcn_kernel_size=3,
        kan_hidden_dim=64,
        kan_grid_size=8,
        dropout=0.1,
        max_window_size=512,
    ):
        super().__init__(
            charge_input_dim=charge_input_dim,
            discharge_input_dim=discharge_input_dim,
            use_charge=use_charge,
            use_discharge=use_discharge,
            branch_hidden_dim=branch_hidden_dim,
            fusion_dim=fusion_dim,
            tcn_levels=tcn_levels,
            tcn_kernel_size=tcn_kernel_size,
            kan_hidden_dim=kan_hidden_dim,
            kan_grid_size=kan_grid_size,
            dropout=dropout,
            max_window_size=max_window_size,
        )
        branch_dims = {"charge": charge_input_dim, "discharge": discharge_input_dim}
        self.branch_encoders = nn.ModuleDict()
        for name in self.branch_names:
            input_dim = branch_dims[name]
            if input_dim is None:
                raise ValueError(f"启用了 {name} 分支，但输入维度为 None。")
            self.branch_encoders[name] = TemporalBranchEncoderNoFeatureGate(
                input_dim=int(input_dim),
                branch_hidden_dim=branch_hidden_dim,
                fusion_dim=fusion_dim,
                tcn_levels=tcn_levels,
                tcn_kernel_size=tcn_kernel_size,
                dropout=dropout,
            )

