from __future__ import annotations

from src.core.registry import build
from src.metrics.registry import METRIC_REGISTRY

# Side-effect import registers metrics.
from src.metrics import metrics as _metrics  # noqa: F401


def build_metrics(cfg: dict):
    """
    Expects:
      cfg["metrics"] = [{"name": "...", "args": {...}}, ...]
    """
    metrics_spec = cfg.get("metrics")
    if metrics_spec is None:
        raise KeyError("Missing required config: cfg.metrics")

    if not isinstance(metrics_spec, list):
        raise TypeError("cfg.metrics must be a list of metric specs")

    metrics = []
    for spec in metrics_spec:
        metrics.append(build(spec, registry=METRIC_REGISTRY))
    return metrics
