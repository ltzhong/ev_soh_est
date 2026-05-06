import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


BRANCH_ORDER = ["charge", "discharge"]


class FeatureSEGate(nn.Module):
    """
    针对多维输入特征的轻量门控。
    使用时间维的均值与标准差作为统计量，输出每个特征维度的 0~1 权重。
    """

    def __init__(self, input_dim: int, reduction: int = 4):
        super().__init__()
        hidden = max(4, input_dim // max(1, reduction))
        self.mlp = nn.Sequential(
            nn.LayerNorm(input_dim * 2),
            nn.Linear(input_dim * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, input_dim),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(f"FeatureSEGate 期望输入 [B, T, C]，实际得到 {tuple(x.shape)}")
        mean = x.mean(dim=1)
        std = x.std(dim=1, unbiased=False)
        summary = torch.cat([mean, std], dim=-1)
        weights = torch.sigmoid(self.mlp(summary))
        return x * weights.unsqueeze(1), weights


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size <= 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class StandardTCNBlock(nn.Module):
    """
    标准 TCN 残差块：两层因果膨胀卷积 + ReLU + Dropout + 残差连接。
    """

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.utils.weight_norm(nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.utils.weight_norm(nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.net(x) + x)


class AttentivePooling(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = torch.softmax(self.score(x), dim=1)
        return torch.sum(attn * x, dim=1)


class TemporalBranchEncoder(nn.Module):
    """
    分支结构：特征门控 -> 输入投影 -> 标准 TCN -> token 汇聚。
    仅输出：
    1) token
    2) feature gate 权重（用于解释）
    """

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
        self.feature_gate = FeatureSEGate(input_dim=input_dim, reduction=4)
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
            raise ValueError(f"TemporalBranchEncoder 期望输入 [B, T, C]，实际得到 {tuple(x.shape)}")
        x, feature_weights = self.feature_gate(x)
        h = self.input_norm(x)
        h = self.input_proj(h)            # [B, T, H]
        h = h.transpose(1, 2)             # [B, H, T]
        for block in self.tcn:
            h = block(h)
        h = h.transpose(1, 2)             # [B, T, H]

        pooled = self.pool(h)
        last_state = h[:, -1, :]
        summary = torch.cat([pooled, last_state], dim=-1)
        token = self.token_proj(summary)
        return token, feature_weights


class MaskedAdaptiveFusion(nn.Module):
    """
    自适应掩码加权融合：
    1) 每个可用分支独立产生 gate 分数，不做 softmax 竞争；
    2) 对不可用分支通过 availability_mask 自然屏蔽；
    3) 对可用分支做归一化加权，方便后续迁移时直接处理缺失模态。
    """

    def __init__(self, fusion_dim: int, branch_names: Sequence[str]):
        super().__init__()
        self.branch_names = list(branch_names)
        self.num_branches = len(self.branch_names)
        self.branch_to_idx = {name: idx for idx, name in enumerate(self.branch_names)}
        self.modality_embeddings = nn.ParameterDict(
            {name: nn.Parameter(torch.randn(1, fusion_dim) * 0.02) for name in self.branch_names}
        )
        self.token_transforms = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.LayerNorm(fusion_dim),
                    nn.Linear(fusion_dim, fusion_dim),
                    nn.GELU(),
                )
                for name in self.branch_names
            }
        )
        self.gate_mlp = nn.Sequential(
            nn.LayerNorm(fusion_dim + self.num_branches),
            nn.Linear(fusion_dim + self.num_branches, fusion_dim),
            nn.GELU(),
            nn.Linear(fusion_dim, 1),
        )
        self.post = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, fusion_dim),
            nn.GELU(),
            nn.LayerNorm(fusion_dim),
        )

    def forward(
        self,
        tokens: Dict[str, torch.Tensor],
        availability_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if not tokens:
            raise ValueError("没有可用于融合的分支 token。")

        transformed_tokens = []
        raw_scores = []
        active_names = [name for name in self.branch_names if name in tokens]
        for name in active_names:
            idx = self.branch_to_idx[name]
            token = tokens[name] + self.modality_embeddings[name]
            gate_in = torch.cat([token, availability_mask.to(token.dtype)], dim=-1)
            gate_score = torch.sigmoid(self.gate_mlp(gate_in))
            availability = availability_mask[:, idx:idx + 1].to(token.dtype)
            gate_score = gate_score * availability
            raw_scores.append(gate_score)
            transformed_tokens.append(self.token_transforms[name](token).unsqueeze(1))

        score_tensor = torch.cat(raw_scores, dim=1)                    # [B, M]
        token_tensor = torch.cat(transformed_tokens, dim=1)            # [B, M, D]
        norm = score_tensor.sum(dim=1, keepdim=True).clamp_min(1e-6)
        weights = score_tensor / norm
        fused = torch.sum(token_tensor * weights.unsqueeze(-1), dim=1)
        fused = self.post(fused)
        weight_dict = {name: weights[:, idx:idx + 1] for idx, name in enumerate(active_names)}
        return fused, weight_dict


class FastKANLinear(nn.Module):
    """轻量 FastKAN 风格线性层。"""

    def __init__(self, in_features: int, out_features: int, num_grids: int = 8):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.num_grids = int(num_grids)
        grid = torch.linspace(-2.0, 2.0, steps=self.num_grids)
        self.register_buffer("grid", grid)
        self.log_h = nn.Parameter(torch.zeros(1))
        self.coeff = nn.Parameter(torch.randn(out_features, in_features, self.num_grids) * 0.02)
        self.base = nn.Parameter(torch.randn(out_features, in_features) * 0.02)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.exp(self.log_h).clamp_min(1e-4)
        x_exp = x.unsqueeze(-1)
        rbf = torch.exp(-((x_exp - self.grid) / h) ** 2)
        basis_term = torch.einsum("big,oig->bo", rbf, self.coeff)
        base_term = torch.einsum("bi,oi->bo", x, self.base)
        return basis_term + base_term + self.bias


class KANHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_grids: int = 8):
        super().__init__()
        hidden_dim = max(16, int(hidden_dim))
        self.norm = nn.LayerNorm(input_dim)
        self.kan1 = FastKANLinear(input_dim, hidden_dim, num_grids=num_grids)
        self.kan2 = FastKANLinear(hidden_dim, 1, num_grids=num_grids)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        x = F.gelu(self.kan1(x))
        x = self.kan2(x)
        return x


class MultiBranchSOHModel(nn.Module):
    """
    双分支同构序列模型：
    1) 分支内做特征门控；
    2) 主干为标准 TCN；
    3) 融合采用自适应掩码加权融合；
    4) 预测头为 FastKAN 风格 KAN 头；
    5) 仅输出一个主预测值。
    """

    def __init__(
        self,
        charge_input_dim: Optional[int] = None,
        discharge_input_dim: Optional[int] = None,
        use_charge: bool = True,
        use_discharge: bool = True,
        branch_hidden_dim: int = 64,
        fusion_dim: int = 64,
        tcn_levels: int = 3,
        tcn_kernel_size: int = 3,
        kan_hidden_dim: int = 64,
        kan_grid_size: int = 8,
        dropout: float = 0.1,
        max_window_size: int = 512,
    ):
        super().__init__()
        del max_window_size
        self.branch_enabled = {
            "charge": bool(use_charge),
            "discharge": bool(use_discharge),
        }
        self.branch_names = [name for name in BRANCH_ORDER if self.branch_enabled[name]]
        if not self.branch_names:
            raise ValueError("至少需要启用一个输入分支。")

        self.branch_index = {name: idx for idx, name in enumerate(self.branch_names)}
        self.branch_encoders = nn.ModuleDict()
        for name, input_dim in [
            ("charge", charge_input_dim),
            ("discharge", discharge_input_dim),
        ]:
            if not self.branch_enabled.get(name, False):
                continue
            if input_dim is None:
                raise ValueError(f"启用了 {name} 分支，但输入维度为 None。")
            self.branch_encoders[name] = TemporalBranchEncoder(
                input_dim=int(input_dim),
                branch_hidden_dim=branch_hidden_dim,
                fusion_dim=fusion_dim,
                tcn_levels=tcn_levels,
                tcn_kernel_size=tcn_kernel_size,
                dropout=dropout,
            )

        self.fusion = MaskedAdaptiveFusion(fusion_dim=fusion_dim, branch_names=self.branch_names)
        self.regressor = KANHead(
            input_dim=fusion_dim,
            hidden_dim=kan_hidden_dim,
            num_grids=kan_grid_size,
        )

    def _collect_inputs(
        self,
        charge_x: Optional[torch.Tensor] = None,
        discharge_x: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        inputs: Dict[str, torch.Tensor] = {}
        if self.branch_enabled.get("charge", False) and charge_x is not None:
            inputs["charge"] = charge_x
        if self.branch_enabled.get("discharge", False) and discharge_x is not None:
            inputs["discharge"] = discharge_x
        return inputs

    def _infer_batch_size_device(self, inputs: Dict[str, torch.Tensor]) -> Tuple[int, torch.device]:
        if not inputs:
            raise ValueError("至少需要传入一个真实可用的分支输入。")
        tensor = next(iter(inputs.values()))
        return int(tensor.size(0)), tensor.device

    def _encode_tokens(
        self,
        inputs: Dict[str, torch.Tensor],
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        tokens: Dict[str, torch.Tensor] = {}
        feature_weights: Dict[str, torch.Tensor] = {}
        for name in self.branch_names:
            x = inputs.get(name, None)
            if x is None:
                continue
            token, feat_w = self.branch_encoders[name](x)
            tokens[name] = token
            feature_weights[name] = feat_w
        return tokens, feature_weights

    def _build_availability_mask(self, tokens: Dict[str, torch.Tensor], batch_size: int, device: torch.device) -> torch.Tensor:
        mask = torch.zeros(batch_size, len(self.branch_names), dtype=torch.float32, device=device)
        for name in tokens:
            mask[:, self.branch_index[name]] = 1.0
        return mask

    def forward(
        self,
        charge_x: Optional[torch.Tensor] = None,
        discharge_x: Optional[torch.Tensor] = None,
    ):
        inputs = self._collect_inputs(charge_x=charge_x, discharge_x=discharge_x)
        batch_size, device = self._infer_batch_size_device(inputs)
        tokens, feature_weights = self._encode_tokens(inputs)
        if not tokens:
            raise ValueError("当前前向中没有任何真实可用分支。")
        availability_mask = self._build_availability_mask(tokens, batch_size, device)
        fused_repr, gate_weights = self.fusion(tokens=tokens, availability_mask=availability_mask)
        pred = self.regressor(fused_repr)
        return pred
