import argparse
import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

import main_transfer as base
from main_pseudo_token import CrossModalTokenGenerator


@dataclass
class Config:
    data_dir: str = "../data2_features"
    source_checkpoint: str = "outputs_data1_pseudo_token/best_model_with_pseudo_generator.pt"

    use_charge: bool = True
    use_discharge: bool = False

    window_size: int = None
    train_vehicle_count: int = 2
    val_vehicle_count: int = 2
    test_vehicle_count: int = 4

    batch_size: int = 128
    epochs: int = 100
    lr: float = 5e-4
    weight_decay: float = 1e-4
    grad_clip: float = 5.0

    point_loss: str = "huber"
    huber_delta: float = 0.01
    point_loss_weight: float = 1.0
    slope_loss_weight: float = 0.1

    freeze_observed_branch_encoders: bool = False
    freeze_missing_branch_encoders: bool = True
    freeze_fusion: bool = False
    freeze_regressor: bool = False
    freeze_pseudo_generator: bool = False

    num_workers: int = 0
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    save_dir: str = "outputs_data2_tl_pseudo_token"
    plot_dpi: int = 180

    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 0.0


def parse_args() -> Config:
    default = Config()
    parser = argparse.ArgumentParser(description="使用源域监督式伪 token 生成器的目标域迁移脚本")
    for field_name, field_value in asdict(default).items():
        if isinstance(field_value, bool):
            parser.add_argument(f"--{field_name}", type=int, choices=[0, 1], default=int(field_value))
        elif field_value is None:
            parser.add_argument(f"--{field_name}", type=int, default=None)
        else:
            parser.add_argument(f"--{field_name}", type=type(field_value), default=field_value)
    args = parser.parse_args()
    values = vars(args)
    for key in [
        "use_charge",
        "use_discharge",
        "freeze_observed_branch_encoders",
        "freeze_missing_branch_encoders",
        "freeze_fusion",
        "freeze_regressor",
        "freeze_pseudo_generator",
    ]:
        values[key] = bool(values[key])
    return Config(**values)


def get_observed_branches(cfg: Config) -> List[str]:
    observed = []
    if cfg.use_charge:
        observed.append("charge")
    if cfg.use_discharge:
        observed.append("discharge")
    if len(observed) == 0:
        raise ValueError("至少需要启用一个目标域真实可观测分支。")
    return observed


class PseudoSupervisedTransferSOHModel(nn.Module):
    """
    观测分支走源域预训练编码器；缺失 discharge 分支由源域监督训练好的
    charge -> discharge 生成器补全，再进入源域 fusion + regressor。
    """

    def __init__(
        self,
        backbone: nn.Module,
        source_checkpoint: Dict,
        source_enabled_branches: Sequence[str],
        observed_branches: Sequence[str],
    ):
        super().__init__()
        self.backbone = backbone
        self.source_enabled_branches = [b for b in base.BRANCH_ORDER if b in source_enabled_branches]
        self.observed_branches = [b for b in base.BRANCH_ORDER if b in observed_branches]
        self.missing_branches = [b for b in self.source_enabled_branches if b not in self.observed_branches]

        if self.missing_branches != ["discharge"]:
            raise ValueError(
                "当前脚本实现的是目标域缺失 discharge、观测 charge 的迁移。"
                f" 实际 missing_branches={self.missing_branches}, observed_branches={self.observed_branches}"
            )
        if "charge" not in self.observed_branches:
            raise ValueError("源域监督式 charge->discharge 伪 token 生成要求目标域可观测 charge 分支。")

        gen_cfg = source_checkpoint.get("pseudo_generator_config", None)
        gen_state = source_checkpoint.get("pseudo_generator_state_dict", None)
        if gen_cfg is None or gen_state is None:
            raise ValueError("source_checkpoint 中缺少 pseudo_generator_config / pseudo_generator_state_dict。")
        if gen_cfg.get("source_branch") != "charge" or gen_cfg.get("target_branch") != "discharge":
            raise ValueError(f"伪 token 生成器方向不匹配: {gen_cfg}")

        fusion_dim = int(gen_cfg["fusion_dim"])
        self.pseudo_generator = CrossModalTokenGenerator(
            fusion_dim=fusion_dim,
            hidden_mult=int(gen_cfg.get("hidden_mult", 2)),
            dropout=float(gen_cfg.get("dropout", 0.1)),
        )
        self.pseudo_generator.load_state_dict(gen_state, strict=True)

    def freeze_parts(
        self,
        freeze_observed_branch_encoders: bool = False,
        freeze_missing_branch_encoders: bool = True,
        freeze_fusion: bool = False,
        freeze_regressor: bool = False,
        freeze_pseudo_generator: bool = False,
    ):
        for branch in self.observed_branches:
            for p in self.backbone.branch_encoders[branch].parameters():
                p.requires_grad = not freeze_observed_branch_encoders

        for branch in self.missing_branches:
            if branch in self.backbone.branch_encoders:
                for p in self.backbone.branch_encoders[branch].parameters():
                    p.requires_grad = not freeze_missing_branch_encoders

        for p in self.backbone.fusion.parameters():
            p.requires_grad = not freeze_fusion
        for p in self.backbone.regressor.parameters():
            p.requires_grad = not freeze_regressor
        for p in self.pseudo_generator.parameters():
            p.requires_grad = not freeze_pseudo_generator

    def encode_observed_tokens(self, batch: Dict[str, torch.Tensor]):
        tokens: Dict[str, torch.Tensor] = {}
        feature_weights: Dict[str, torch.Tensor] = {}
        for branch in self.observed_branches:
            x = batch.get(branch, None)
            if x is None:
                continue
            token, feat_w = self.backbone.branch_encoders[branch](x)
            tokens[branch] = token
            feature_weights[branch] = feat_w
        if not tokens:
            raise ValueError("当前 batch 中没有任何真实可观测分支输入。")
        return tokens, feature_weights

    def build_missing_tokens(self, observed_tokens: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        charge_token = observed_tokens.get("charge", None)
        if charge_token is None:
            raise ValueError("生成 pseudo discharge token 需要 charge token。")
        return {"discharge": self.pseudo_generator(charge_token)}

    def build_availability_mask(self, batch_size: int, device: torch.device, token_names: Sequence[str]) -> torch.Tensor:
        mask = torch.zeros(batch_size, len(self.backbone.branch_names), dtype=torch.float32, device=device)
        for name in token_names:
            idx = self.backbone.branch_index[name]
            mask[:, idx] = 1.0
        return mask

    def fuse_and_predict(self, tokens: Dict[str, torch.Tensor], availability_mask: torch.Tensor):
        fused_repr, gate_weights = self.backbone.fusion(tokens=tokens, availability_mask=availability_mask)
        pred = self.backbone.regressor(fused_repr)
        return pred, fused_repr, gate_weights

    def forward(self, batch: Dict[str, torch.Tensor], return_aux: bool = False):
        observed_tokens, feature_weights = self.encode_observed_tokens(batch)
        batch_size = next(iter(observed_tokens.values())).size(0)
        device = next(iter(observed_tokens.values())).device

        missing_tokens = self.build_missing_tokens(observed_tokens)
        full_tokens = {}
        for branch in self.source_enabled_branches:
            if branch in observed_tokens:
                full_tokens[branch] = observed_tokens[branch]
            elif branch in missing_tokens:
                full_tokens[branch] = missing_tokens[branch]

        full_mask = self.build_availability_mask(batch_size, device, token_names=list(full_tokens.keys()))
        pred_full, fused_full, gate_full = self.fuse_and_predict(full_tokens, full_mask)

        if not return_aux:
            return pred_full
        return pred_full, {
            "observed_tokens": observed_tokens,
            "missing_tokens": missing_tokens,
            "feature_weights": feature_weights,
            "full_gate_weights": gate_full,
            "fused_full": fused_full,
        }


def run_experiment(cfg: Config):
    base.set_seed(cfg.seed)
    os.makedirs(cfg.save_dir, exist_ok=True)

    observed_branches = get_observed_branches(cfg)
    source_checkpoint = base.load_source_checkpoint(cfg.source_checkpoint, cfg.device)
    source_enabled_branches = base.get_source_enabled_branches(source_checkpoint["config"])
    missing_branches = [b for b in source_enabled_branches if b not in observed_branches]

    invalid = [b for b in observed_branches if b not in source_enabled_branches]
    if invalid:
        raise ValueError(
            f"目标域观测分支 {invalid} 不在源域模型启用分支 {source_enabled_branches} 中。"
        )

    source_window_size = int(source_checkpoint["config"].get("window_size", 32))
    cfg.window_size = int(cfg.window_size) if cfg.window_size is not None else source_window_size

    vehicle_dirs = base.get_vehicle_dirs(cfg.data_dir)
    min_required = cfg.train_vehicle_count + cfg.val_vehicle_count + 1
    if len(vehicle_dirs) < min_required:
        raise ValueError(f"Vehicle 目录数量必须至少为 {min_required}。")

    train_vehicle_dirs = vehicle_dirs[: cfg.train_vehicle_count]
    val_vehicle_dirs = vehicle_dirs[cfg.train_vehicle_count : cfg.train_vehicle_count + cfg.val_vehicle_count]
    test_vehicle_dirs = vehicle_dirs[len(vehicle_dirs) - cfg.test_vehicle_count :]

    print("=" * 112)
    print("源域模型启用分支:", source_enabled_branches)
    print("目标域真实可观测分支:", observed_branches)
    print("目标域缺失分支:", missing_branches)
    print("迁移策略: 使用源域监督训练好的 charge->discharge 生成器生成 pseudo discharge token。")
    print("source_checkpoint:", cfg.source_checkpoint)
    print(
        f"freeze_observed_branch_encoders={cfg.freeze_observed_branch_encoders}, "
        f"freeze_missing_branch_encoders={cfg.freeze_missing_branch_encoders}, "
        f"freeze_fusion={cfg.freeze_fusion}, freeze_regressor={cfg.freeze_regressor}, "
        f"freeze_pseudo_generator={cfg.freeze_pseudo_generator}"
    )
    print("=" * 112)

    raw_cache = base.preload_vehicle_data(vehicle_dirs, observed_branches)
    feature_scalers = base.fit_feature_scalers_from_cache(vehicle_dirs, observed_branches, raw_cache)
    label_scalers = base.fit_label_scalers_from_cache(vehicle_dirs, raw_cache, cfg.window_size)
    processed_cache = base.build_preprocessed_vehicle_cache(
        vehicle_dirs=vehicle_dirs,
        observed_branches=observed_branches,
        feature_scalers=feature_scalers,
        label_scalers=label_scalers,
        window_size=cfg.window_size,
        raw_cache=raw_cache,
    )
    del raw_cache

    device = torch.device(cfg.device)
    pin_memory = device.type == "cuda"
    train_bundle = base.build_random_train_loader(
        train_vehicle_dirs, processed_cache, cfg.window_size, cfg.batch_size, cfg.num_workers, pin_memory
    )
    val_bundle = base.build_global_eval_loader(
        val_vehicle_dirs, processed_cache, cfg.window_size, cfg.batch_size, cfg.num_workers, pin_memory
    )
    test_loader_cache, total_test_samples = base.build_vehicle_loader_cache(
        test_vehicle_dirs, processed_cache, cfg.window_size, cfg.batch_size, cfg.num_workers, pin_memory
    )
    if len(test_loader_cache) == 0:
        raise ValueError("测试集中没有可用样本。")

    backbone = base.build_model_from_checkpoint(source_checkpoint)
    transfer_model = PseudoSupervisedTransferSOHModel(
        backbone=backbone,
        source_checkpoint=source_checkpoint,
        source_enabled_branches=source_enabled_branches,
        observed_branches=observed_branches,
    )
    transfer_model.freeze_parts(
        freeze_observed_branch_encoders=cfg.freeze_observed_branch_encoders,
        freeze_missing_branch_encoders=cfg.freeze_missing_branch_encoders,
        freeze_fusion=cfg.freeze_fusion,
        freeze_regressor=cfg.freeze_regressor,
        freeze_pseudo_generator=cfg.freeze_pseudo_generator,
    )
    transfer_model = transfer_model.to(device)

    optimizer = torch.optim.AdamW(
        [p for p in transfer_model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))
    point_criterion = base.build_point_criterion(cfg)

    total_params, trainable_params = base.count_trainable_parameters(transfer_model)
    print(f"训练样本数: {train_bundle['num_samples']}")
    print(f"验证样本数: {val_bundle['num_samples']}")
    print(f"测试样本数: {total_test_samples}")
    print(f"模型运行设备: {device}")
    print(f"模型总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    print("-" * 112)

    best_val_mae = float("inf")
    best_val_rmse = float("inf")
    best_state = None
    no_improve_count = 0
    best_train_weight_info = {}
    best_val_full_weight_info = {}

    for epoch in range(1, cfg.epochs + 1):
        train_stats = base.train_one_epoch_random_batch(
            model=transfer_model,
            train_loader=train_bundle["loader"],
            optimizer=optimizer,
            point_criterion=point_criterion,
            device=device,
            cfg=cfg,
        )
        scheduler.step()

        val_mae, val_rmse, val_full_weights = base.evaluate_loader(
            model=transfer_model,
            loader=val_bundle["loader"],
            device=device,
        )

        improved = val_mae < (best_val_mae - cfg.early_stopping_min_delta)
        if improved:
            best_val_mae = val_mae
            best_val_rmse = val_rmse
            best_state = {k: v.detach().cpu().clone() for k, v in transfer_model.state_dict().items()}
            best_train_weight_info = dict(train_stats["full_gate_weights"])
            best_val_full_weight_info = dict(val_full_weights)
            no_improve_count = 0
        else:
            no_improve_count += 1

        if epoch == 1 or epoch % 10 == 0 or epoch == cfg.epochs or improved:
            print(
                f"Epoch [{epoch:03d}/{cfg.epochs:03d}] "
                f"Loss={train_stats['loss']:.6f} Point={train_stats['point_loss']:.6f} "
                f"Slope={train_stats['slope_loss']:.6f} ValMAE={val_mae:.6f} "
                f"ValRMSE={val_rmse:.6f} LR={optimizer.param_groups[0]['lr']:.8f} "
                f"NoImprove={no_improve_count}/{cfg.early_stopping_patience}"
            )
            print("  Train融合权重(全路径):", base.format_weight_dict(train_stats["full_gate_weights"], source_enabled_branches))
            print("  Val融合权重(全路径):  ", base.format_weight_dict(val_full_weights, source_enabled_branches))

        if no_improve_count >= cfg.early_stopping_patience:
            print(f"Early stopping at epoch {epoch}. Best Val MAE={best_val_mae:.6f}, Best Val RMSE={best_val_rmse:.6f}")
            break

    if best_state is None:
        raise RuntimeError("迁移微调过程中未得到可保存的最优模型。")

    transfer_model.load_state_dict(best_state)
    mae, rmse, vehicle_results = base.evaluate_vehicle_loader_cache(
        model=transfer_model,
        loader_cache=test_loader_cache,
        device=device,
    )

    result = base.save_results(
        cfg=cfg,
        model=transfer_model,
        source_checkpoint=source_checkpoint,
        source_enabled_branches=source_enabled_branches,
        observed_branches=observed_branches,
        feature_scalers=feature_scalers,
        label_scalers=label_scalers,
        vehicle_results=vehicle_results,
        mae=mae,
        rmse=rmse,
        best_val_mae=best_val_mae,
        best_val_rmse=best_val_rmse,
        train_fusion_weights=best_train_weight_info,
        val_fusion_weights=best_val_full_weight_info,
    )
    print("=" * 112)
    print(f"Best Val MAE={best_val_mae:.6f}, Best Val RMSE={best_val_rmse:.6f}")
    print(f"Test MAE={mae:.6f}, Test RMSE={rmse:.6f}")
    print(f"迁移结果已保存到: {cfg.save_dir}")
    print("=" * 112)
    return result


def main():
    cfg = parse_args()
    run_experiment(cfg)


if __name__ == "__main__":
    main()
