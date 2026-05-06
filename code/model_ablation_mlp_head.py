import torch
import torch.nn as nn

from model import MultiBranchSOHModel as _BaseMultiBranchSOHModel


class MLPHead(nn.Module):
    """MLP regression head used to replace the KAN prediction head."""

    def __init__(self, input_dim: int, hidden_dim: int = 64, num_grids: int = 8):
        super().__init__()
        del num_grids
        hidden_dim = 16
        self.norm = nn.LayerNorm(input_dim)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(x))


class MultiBranchSOHModel(_BaseMultiBranchSOHModel):
    """Ablation model that replaces the KAN head with an MLP head."""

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
        self.regressor = MLPHead(
            input_dim=fusion_dim,
            hidden_dim=kan_hidden_dim,
            num_grids=kan_grid_size,
        )

