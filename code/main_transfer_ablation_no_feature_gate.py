import sys
from pathlib import Path

import main_transfer as base
from model_ablation_no_feature_gate import MultiBranchSOHModel


CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DEFAULT_SOURCE_CHECKPOINT = CODE_DIR / "outputs_data1_ablation_no_feature_gate" / "best_model.pt"
DEFAULT_SAVE_DIR = CODE_DIR / "outputs_data2_tl_ablation_no_feature_gate"


def _arg_passed(name: str) -> bool:
    return any(arg == name or arg.startswith(f"{name}=") for arg in sys.argv[1:])


def main():
    base.MultiBranchSOHModel = MultiBranchSOHModel
    cfg = base.parse_args()
    cfg.use_charge = True
    cfg.use_discharge = False
    if not _arg_passed("--data_dir"):
        cfg.data_dir = str(PROJECT_DIR / "data2_features")
    if not _arg_passed("--source_checkpoint"):
        cfg.source_checkpoint = str(DEFAULT_SOURCE_CHECKPOINT)
    if not _arg_passed("--save_dir"):
        cfg.save_dir = str(DEFAULT_SAVE_DIR)
    base.run_experiment(cfg)


if __name__ == "__main__":
    main()

