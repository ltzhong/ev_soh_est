import sys
from pathlib import Path
from typing import Dict, Sequence

import torch

import main_transfer as base


CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DEFAULT_DATA_DIR = PROJECT_DIR / "data2_features"
DEFAULT_SOURCE_CHECKPOINT = CODE_DIR / "outputs_data1" / "best_model.pt"
DEFAULT_SAVE_DIR = CODE_DIR / "outputs_data2_tl_charge1"
ORIGINAL_GET_SOURCE_ENABLED_BRANCHES = base.get_source_enabled_branches


def _arg_passed(name: str) -> bool:
    return any(arg == name or arg.startswith(f"{name}=") for arg in sys.argv[1:])


def _charge_only_source_enabled_branches(source_cfg: Dict) -> Sequence[str]:
    enabled = ORIGINAL_GET_SOURCE_ENABLED_BRANCHES(source_cfg)
    if "charge" not in enabled:
        raise ValueError("The source checkpoint does not contain a charge branch.")
    return ["charge"]


class ChargeOnlyNoDischargeTransferSOHModel(base.TransferSOHModel):
    """Transfer wrapper that keeps only the charge branch active."""

    def __init__(
        self,
        backbone: base.MultiBranchSOHModel,
        source_enabled_branches: Sequence[str],
        observed_branches: Sequence[str],
        pseudo_branch_scale: float = 1.0,
    ):
        del pseudo_branch_scale
        if "charge" not in source_enabled_branches:
            raise ValueError("Charge-only transfer requires a charge branch in the source checkpoint.")
        if "charge" not in observed_branches:
            raise ValueError("Charge-only transfer requires charge data in the target domain.")

        super().__init__(
            backbone=backbone,
            source_enabled_branches=["charge"],
            observed_branches=["charge"],
            pseudo_branch_scale=0.0,
        )
        self.missing_branches = []
        self._freeze_blocked_discharge_path()

    def _freeze_module(self, module: torch.nn.Module):
        for param in module.parameters():
            param.requires_grad = False

    def _freeze_blocked_discharge_path(self):
        if "discharge" in self.backbone.branch_encoders:
            self._freeze_module(self.backbone.branch_encoders["discharge"])
        if "discharge" in self.backbone.fusion.modality_embeddings:
            self.backbone.fusion.modality_embeddings["discharge"].requires_grad = False
        if "discharge" in self.backbone.fusion.token_transforms:
            self._freeze_module(self.backbone.fusion.token_transforms["discharge"])
        self._freeze_module(self.context_refine)
        self._freeze_module(self.missing_generators)

    def freeze_parts(
        self,
        freeze_observed_branch_encoders: bool = False,
        freeze_missing_branch_encoders: bool = True,
        freeze_fusion: bool = False,
        freeze_regressor: bool = False,
    ):
        super().freeze_parts(
            freeze_observed_branch_encoders=freeze_observed_branch_encoders,
            freeze_missing_branch_encoders=True,
            freeze_fusion=freeze_fusion,
            freeze_regressor=freeze_regressor,
        )
        self._freeze_blocked_discharge_path()

    def build_missing_tokens(self, observed_tokens):
        del observed_tokens
        return {}

    def forward(self, batch, return_aux: bool = False):
        if "charge" not in batch:
            raise ValueError("Charge-only transfer received a batch without the charge branch.")
        return super().forward(batch=batch, return_aux=return_aux)


def main():
    base.get_source_enabled_branches = _charge_only_source_enabled_branches
    base.TransferSOHModel = ChargeOnlyNoDischargeTransferSOHModel

    cfg = base.parse_args()
    cfg.use_charge = True
    cfg.use_discharge = False
    cfg.pseudo_branch_scale = 0.0
    cfg.freeze_missing_branch_encoders = True

    if not _arg_passed("--data_dir"):
        cfg.data_dir = str(DEFAULT_DATA_DIR)
    if not _arg_passed("--source_checkpoint"):
        cfg.source_checkpoint = str(DEFAULT_SOURCE_CHECKPOINT)
    if not _arg_passed("--save_dir"):
        cfg.save_dir = str(DEFAULT_SAVE_DIR)

    base.run_experiment(cfg)


if __name__ == "__main__":
    main()
