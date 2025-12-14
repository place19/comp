from __future__ import annotations

import torch

from src.core.registry import build
from src.optim.registry import OPTIM_REGISTRY

# Side-effect import registers optimizers.
from src.optim import optimizers as _optimizers  # noqa: F401


def build_optimizer(cfg: dict, model: torch.nn.Module) -> torch.optim.Optimizer:
    """
    Expects:
      cfg["optim"] = {"name": "...", "args": {...}}
    """
    optim_spec = cfg.get("optim")
    if not isinstance(optim_spec, dict) or not optim_spec.get("name"):
        raise KeyError("Missing required config: cfg.optim.name")

    factory = build(optim_spec, registry=OPTIM_REGISTRY)
    if not callable(factory):
        raise TypeError(f"Optimizer factory must be callable, got {type(factory)}")
    return factory(model)
