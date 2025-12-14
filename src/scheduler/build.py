from __future__ import annotations

import torch

from src.core.registry import build
from src.scheduler.registry import SCHED_REGISTRY

# Side-effect import registers schedulers.
from src.scheduler import schedulers as _schedulers  # noqa: F401


def build_scheduler(cfg: dict, optimizer: torch.optim.Optimizer, *, total_steps: int):
    """
    Expects:
      cfg["scheduler"] = {"name": "...", "args": {...}}
    """
    sched_spec = cfg.get("scheduler")
    if not isinstance(sched_spec, dict) or not sched_spec.get("name"):
        raise KeyError("Missing required config: cfg.scheduler.name")

    # Inject total_steps if scheduler expects it and it's not set.
    args = dict(sched_spec.get("args", {}) or {})
    args.setdefault("total_steps", total_steps)
    sched_spec = dict(sched_spec)
    sched_spec["args"] = args

    return build(sched_spec, registry=SCHED_REGISTRY, extra_kwargs={"optimizer": optimizer})
