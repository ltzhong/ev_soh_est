from model import MultiBranchSOHModel as _BaseMultiBranchSOHModel


class MultiBranchSOHModel(_BaseMultiBranchSOHModel):
    """Discharge-branch-only ablation model."""

    def __init__(self, *args, **kwargs):
        kwargs["use_charge"] = False
        kwargs["use_discharge"] = True
        super().__init__(*args, **kwargs)

