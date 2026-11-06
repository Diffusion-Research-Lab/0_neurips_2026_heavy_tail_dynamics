"""Common vector backbone and its adapter for the DLPM author code."""

import torch
from gendynamics.nn import MLPModel


MLP_PARAMS = {"width": 240, "depth": 4, "time_dim": 128, "dropout": 0.0, "use_norm": True}


class AuthorMLP(torch.nn.Module):
    """Keep the author's channel dimension around the common vector MLP."""

    def __init__(self, params: dict):
        super().__init__()
        self.core = MLPModel(dim=params["data"]["dim"], **MLP_PARAMS)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.core(x.flatten(1), t.reshape(-1)).reshape_as(x)
