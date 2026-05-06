from model import MultiBranchSOHModel as _BaseMultiBranchSOHModel


class MultiBranchSOHModel(_BaseMultiBranchSOHModel):
    """Charge-branch-only ablation model."""

    def __init__(self, *args, **kwargs):
        kwargs["use_charge"] = True
        kwargs["use_discharge"] = False
        super().__init__(*args, **kwargs)

