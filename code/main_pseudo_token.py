import argparse
import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import main as base
from model import MultiBranchSOHModel


@dataclass
class Config:
    data_dir: str = "../data1_features"
    source_checkpoint: str = ""
    save_dir: str = "outputs_data1_pseudo_token"

    window_size: int = 32
    train_vehicle_count: int = 10
    val_vehicle_count: int = 2
    test_vehicle_count: int = 4

    batch_size: int = 128
    epochs: int = 100
    generator_epochs: int = 80
    lr: float = 5e-4
    generator_lr: float = 5e-4
    weight_decay: float = 1e-5
    grad_clip: float = 5.0

    branch_hidden_dim: int = 128
    fusion_dim: int = 128
    tcn_levels: int = 3
    tcn_kernel_size: int = 3
    kan_hidden_dim: int = 128
    kan_grid_size: int = 8

    point_loss: str = "huber"
    huber_delta: float = 0.01
    point_loss_weight: float = 1.0
    slope_loss_weight: float = 0.1
    token_mse_weight: float = 0.5
    token_cos_weight: float = 0.1
    pred_distill_weight: float = 0.5
    pseudo_soh_weight: float = 1.0
    pseudo_slope_weight: float = 0.1

    generator_hidden_mult: int = 2
    generator_dropout: float = 0.1
    target_missing_branch: str = "discharge"

    num_workers: int = 0
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    plot_dpi: int = 180
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 0.0
    generator_early_stopping_patience: int = 12


def parse_args() -> Config:
    default = Config()
    parser = argparse.ArgumentParser(
        description="源域完整充放电训练 + 源域监督式缺失放电伪 token 生成器训练"
    )
    for field_name, field_value in asdict(default).items():
        arg_type = type(field_value)
        if isinstance(field_value, bool):
            parser.add_argument(f"--{field_name}", type=int, choices=[0, 1], default=int(field_value))
        else:
            parser.add_argument(f"--{field_name}", type=arg_type, default=field_value)
    args = parser.parse_args()
    values = vars(args)
    return Config(**values)


def to_base_config(cfg: Config) -> base.Config:
    return base.Config(
        data_dir=cfg.data_dir,
        use_charge=True,
        use_discharge=True,
        window_size=cfg.window_size,
        train_vehicle_count=cfg.train_vehicle_count,
        val_vehicle_count=cfg.val_vehicle_count,
        test_vehicle_count=cfg.test_vehicle_count,
        batch_size=cfg.batch_size,
        epochs=cfg.epochs,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        grad_clip=cfg.grad_clip,
        branch_hidden_dim=cfg.branch_hidden_dim,
        fusion_dim=cfg.fusion_dim,
        tcn_levels=cfg.tcn_levels,
        tcn_kernel_size=cfg.tcn_kernel_size,
        kan_hidden_dim=cfg.kan_hidden_dim,
        kan_grid_size=cfg.kan_grid_size,
        point_loss=cfg.point_loss,
        huber_delta=cfg.huber_delta,
        point_loss_weight=cfg.point_loss_weight,
        slope_loss_weight=cfg.slope_loss_weight,
        num_workers=cfg.num_workers,
        seed=cfg.seed,
        device=cfg.device,
        save_dir=cfg.save_dir,
        plot_dpi=cfg.plot_dpi,
        early_stopping_patience=cfg.early_stopping_patience,
        early_stopping_min_delta=cfg.early_stopping_min_delta,
    )


class CrossModalTokenGenerator(nn.Module):
    def __init__(self, fusion_dim: int, hidden_mult: int = 2, dropout: float = 0.1):
        super().__init__()
        hidden_dim = max(fusion_dim, int(fusion_dim) * max(1, int(hidden_mult)))
        self.net = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
        )

    def forward(self, observed_token: torch.Tensor) -> torch.Tensor:
        return self.net(observed_token)


def build_model_from_checkpoint(checkpoint: Dict) -> MultiBranchSOHModel:
    source_cfg = checkpoint["config"]
    input_dims = checkpoint["input_dims"]
    model = MultiBranchSOHModel(
        charge_input_dim=input_dims.get("charge"),
        discharge_input_dim=input_dims.get("discharge"),
        use_charge=bool(source_cfg.get("use_charge", False)),
        use_discharge=bool(source_cfg.get("use_discharge", False)),
        branch_hidden_dim=int(source_cfg.get("branch_hidden_dim", 64)),
        fusion_dim=int(source_cfg.get("fusion_dim", 64)),
        tcn_levels=int(source_cfg.get("tcn_levels", 3)),
        tcn_kernel_size=int(source_cfg.get("tcn_kernel_size", 3)),
        kan_hidden_dim=int(source_cfg.get("kan_hidden_dim", 64)),
        kan_grid_size=int(source_cfg.get("kan_grid_size", 8)),
        max_window_size=max(512, int(source_cfg.get("window_size", 32))),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model


def load_or_train_source_checkpoint(cfg: Config) -> Tuple[Dict, str]:
    if cfg.source_checkpoint:
        checkpoint = torch.load(cfg.source_checkpoint, map_location=cfg.device)
        return checkpoint, cfg.source_checkpoint

    base_cfg = to_base_config(cfg)
    result = base.run_experiment(base_cfg)
    checkpoint_path = result["checkpoint_path"]
    checkpoint = torch.load(checkpoint_path, map_location=cfg.device)
    return checkpoint, checkpoint_path


def prepare_source_loaders(cfg: Config, enabled_branches: Sequence[str]):
    vehicle_dirs = base.get_vehicle_dirs(cfg.data_dir)
    min_required = cfg.train_vehicle_count + cfg.val_vehicle_count + 1
    if len(vehicle_dirs) < min_required:
        raise ValueError(f"Vehicle 目录数量必须至少为 {min_required}。")

    train_vehicle_dirs = vehicle_dirs[: cfg.train_vehicle_count]
    val_vehicle_dirs = vehicle_dirs[cfg.train_vehicle_count : cfg.train_vehicle_count + cfg.val_vehicle_count]

    raw_cache = base.preload_vehicle_data(vehicle_dirs, enabled_branches)
    feature_scalers = base.fit_feature_scalers_from_cache(vehicle_dirs, enabled_branches, raw_cache)
    label_scalers = base.fit_label_scalers_from_cache(vehicle_dirs, raw_cache, cfg.window_size)
    processed_cache = base.build_preprocessed_vehicle_cache(
        vehicle_dirs=vehicle_dirs,
        enabled_branches=enabled_branches,
        feature_scalers=feature_scalers,
        label_scalers=label_scalers,
        window_size=cfg.window_size,
        raw_cache=raw_cache,
    )

    device = torch.device(cfg.device)
    pin_memory = device.type == "cuda"
    train_bundle = base.build_random_train_loader(
        train_vehicle_dirs, processed_cache, cfg.window_size, cfg.batch_size, cfg.num_workers, pin_memory
    )
    val_bundle = base.build_global_eval_loader(
        val_vehicle_dirs, processed_cache, cfg.window_size, cfg.batch_size, cfg.num_workers, pin_memory
    )
    return train_bundle, val_bundle


def encode_pair(backbone: MultiBranchSOHModel, batch: Dict[str, torch.Tensor]):
    charge_token, _ = backbone.branch_encoders["charge"](batch["charge"])
    discharge_token, _ = backbone.branch_encoders["discharge"](batch["discharge"])
    return charge_token, discharge_token


def fuse_predict(backbone: MultiBranchSOHModel, charge_token: torch.Tensor, discharge_token: torch.Tensor):
    tokens = {"charge": charge_token, "discharge": discharge_token}
    mask = backbone._build_availability_mask(tokens, charge_token.size(0), charge_token.device)
    fused, gate_weights = backbone.fusion(tokens=tokens, availability_mask=mask)
    pred = backbone.regressor(fused)
    return pred, gate_weights


def generator_losses(
    generator: CrossModalTokenGenerator,
    backbone: MultiBranchSOHModel,
    batch: Dict[str, torch.Tensor],
    point_criterion: nn.Module,
    cfg: Config,
):
    charge_token, real_discharge_token = encode_pair(backbone, batch)
    charge_token = charge_token.detach()
    real_discharge_token = real_discharge_token.detach()

    pseudo_discharge_token = generator(charge_token)
    pred_pseudo, _ = fuse_predict(backbone, charge_token, pseudo_discharge_token)
    pred_pseudo, target = base.align_prediction_and_target(pred_pseudo, batch["y"])

    with torch.no_grad():
        pred_real, _ = fuse_predict(backbone, charge_token, real_discharge_token)
        pred_real, _ = base.align_prediction_and_target(pred_real, batch["y"])

    token_mse = F.mse_loss(pseudo_discharge_token, real_discharge_token)
    token_cos = 1.0 - F.cosine_similarity(pseudo_discharge_token, real_discharge_token, dim=-1).mean()
    pred_distill = F.mse_loss(pred_pseudo, pred_real)
    pseudo_soh = point_criterion(pred_pseudo, target)
    pseudo_slope = base.compute_window_slope_constraint_loss(
        pred=pred_pseudo,
        trend_start=batch["trend_start"],
        slope_target=batch["slope_target"],
        window_size=cfg.window_size,
    )
    loss = (
        cfg.token_mse_weight * token_mse
        + cfg.token_cos_weight * token_cos
        + cfg.pred_distill_weight * pred_distill
        + cfg.pseudo_soh_weight * pseudo_soh
        + cfg.pseudo_slope_weight * pseudo_slope
    )
    return loss, {
        "token_mse": token_mse.detach(),
        "token_cos": token_cos.detach(),
        "pred_distill": pred_distill.detach(),
        "pseudo_soh": pseudo_soh.detach(),
        "pseudo_slope": pseudo_slope.detach(),
    }


def run_generator_epoch(generator, backbone, loader, optimizer, point_criterion, device, cfg: Config, train: bool):
    generator.train(mode=train)
    backbone.eval()
    totals = {"loss": 0.0, "token_mse": 0.0, "token_cos": 0.0, "pred_distill": 0.0, "pseudo_soh": 0.0, "pseudo_slope": 0.0}
    total_samples = 0

    for batch in loader:
        batch = base.move_batch_to_device(batch, device)
        cur_bs = batch["y"].size(0)
        if train:
            optimizer.zero_grad(set_to_none=True)

        loss, parts = generator_losses(generator, backbone, batch, point_criterion, cfg)
        if train:
            loss.backward()
            if cfg.grad_clip is not None and cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(generator.parameters(), cfg.grad_clip)
            optimizer.step()

        total_samples += cur_bs
        totals["loss"] += float(loss.detach().item()) * cur_bs
        for key, value in parts.items():
            totals[key] += float(value.item()) * cur_bs

    total_samples = max(total_samples, 1)
    return {key: value / total_samples for key, value in totals.items()}


def train_pseudo_generator(cfg: Config, source_checkpoint: Dict, source_checkpoint_path: str):
    if cfg.target_missing_branch != "discharge":
        raise ValueError("当前脚本实现的是 charge -> discharge 的源域监督式伪 token 生成。")

    source_cfg = source_checkpoint["config"]
    if not bool(source_cfg.get("use_charge", False)) or not bool(source_cfg.get("use_discharge", False)):
        raise ValueError("源域 checkpoint 必须同时启用 charge 与 discharge 分支。")

    device = torch.device(cfg.device)
    backbone = build_model_from_checkpoint(source_checkpoint).to(device)
    for p in backbone.parameters():
        p.requires_grad = False
    backbone.eval()

    fusion_dim = int(backbone.regressor.norm.normalized_shape[0])
    generator = CrossModalTokenGenerator(
        fusion_dim=fusion_dim,
        hidden_mult=cfg.generator_hidden_mult,
        dropout=cfg.generator_dropout,
    ).to(device)

    train_bundle, val_bundle = prepare_source_loaders(cfg, enabled_branches=["charge", "discharge"])
    optimizer = torch.optim.AdamW(generator.parameters(), lr=cfg.generator_lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.generator_epochs, 1))
    point_criterion = base.build_point_criterion(to_base_config(cfg))

    best_state = None
    best_val_loss = math.inf
    best_train_stats = {}
    best_val_stats = {}
    no_improve_count = 0

    print("=" * 112)
    print("源域监督式伪 token 生成器训练: charge token -> pseudo discharge token")
    print(f"source_checkpoint: {source_checkpoint_path}")
    print(f"训练样本数: {train_bundle['num_samples']} | 验证样本数: {val_bundle['num_samples']}")
    print("=" * 112)

    for epoch in range(1, cfg.generator_epochs + 1):
        train_stats = run_generator_epoch(generator, backbone, train_bundle["loader"], optimizer, point_criterion, device, cfg, train=True)
        scheduler.step()
        with torch.no_grad():
            val_stats = run_generator_epoch(generator, backbone, val_bundle["loader"], optimizer, point_criterion, device, cfg, train=False)

        improved = val_stats["loss"] < (best_val_loss - cfg.early_stopping_min_delta)
        if improved:
            best_val_loss = val_stats["loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in generator.state_dict().items()}
            best_train_stats = dict(train_stats)
            best_val_stats = dict(val_stats)
            no_improve_count = 0
        else:
            no_improve_count += 1

        if epoch == 1 or epoch % 10 == 0 or epoch == cfg.generator_epochs or improved:
            print(
                f"Generator Epoch [{epoch:03d}/{cfg.generator_epochs:03d}] "
                f"TrainLoss={train_stats['loss']:.6f} ValLoss={val_stats['loss']:.6f} "
                f"TokenMSE={val_stats['token_mse']:.6f} TokenCos={val_stats['token_cos']:.6f} "
                f"PredDistill={val_stats['pred_distill']:.6f} NoImprove={no_improve_count}/{cfg.generator_early_stopping_patience}"
            )

        if no_improve_count >= cfg.generator_early_stopping_patience:
            print(f"Generator early stopping at epoch {epoch}. Best Val Loss={best_val_loss:.6f}")
            break

    if best_state is None:
        raise RuntimeError("伪 token 生成器训练未得到可保存状态。")

    generator.load_state_dict(best_state)
    os.makedirs(cfg.save_dir, exist_ok=True)
    checkpoint = dict(source_checkpoint)
    checkpoint.update(
        {
            "pseudo_generator_state_dict": generator.state_dict(),
            "pseudo_generator_config": {
                "type": "CrossModalTokenGenerator",
                "source_branch": "charge",
                "target_branch": "discharge",
                "fusion_dim": fusion_dim,
                "hidden_mult": cfg.generator_hidden_mult,
                "dropout": cfg.generator_dropout,
            },
            "pseudo_training_config": asdict(cfg),
            "pseudo_training_metrics": {
                "best_val_loss": best_val_loss,
                "best_train_stats": best_train_stats,
                "best_val_stats": best_val_stats,
            },
            "source_checkpoint": source_checkpoint_path,
        }
    )
    checkpoint_path = os.path.join(cfg.save_dir, "best_model_with_pseudo_generator.pt")
    torch.save(checkpoint, checkpoint_path)

    config_path = os.path.join(cfg.save_dir, "pseudo_token_run_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)

    metrics_path = os.path.join(cfg.save_dir, "pseudo_token_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(checkpoint["pseudo_training_metrics"], f, ensure_ascii=False, indent=2)

    print("=" * 112)
    print(f"伪 token 生成器 checkpoint 已保存到: {checkpoint_path}")
    print(f"运行配置已保存到: {config_path}")
    print(f"训练指标已保存到: {metrics_path}")
    print("=" * 112)
    return checkpoint_path


def main():
    cfg = parse_args()
    base.set_seed(cfg.seed)
    checkpoint, checkpoint_path = load_or_train_source_checkpoint(cfg)
    train_pseudo_generator(cfg, checkpoint, checkpoint_path)


if __name__ == "__main__":
    main()
