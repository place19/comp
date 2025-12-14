from __future__ import annotations

from src.core.registry import build
from src.loss.registry import LOSS_REGISTRY

# Side-effect import registers score modules and criteria.
from src.loss import losses as _losses  # noqa: F401


def build_loss(cfg: dict):
    """
    Expects:
      cfg["loss"] = {"name": "...", "args": {...}}
    """
    loss_cfg = cfg.get("loss")
    if not isinstance(loss_cfg, dict) or not loss_cfg.get("name"):
        raise KeyError("Missing required config: cfg.loss.name")

    criterion = build(loss_cfg, registry=LOSS_REGISTRY)
    terms = (loss_cfg.get("args") or {}).get("terms", []) or []
    if getattr(criterion, "set_modules", None) is not None and terms:
        modules = []
        for t in terms:
            term_name = t["name"]
            term_args = dict(t.get("args", {}) or {})

            # Only inject common shape args if the term accepts them.
            try:
                import inspect

                term_cls = LOSS_REGISTRY.get(term_name)
                sig = inspect.signature(getattr(term_cls, "__init__", term_cls))
                params = sig.parameters
                has_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                if has_kwargs or "max_SB" in params:
                    term_args.setdefault("max_SB", cfg["model"]["max_SB"])
                if has_kwargs or "max_port" in params:
                    term_args.setdefault("max_port", cfg["model"]["max_port"])
            except Exception:
                pass

            modules.append(
                build(
                    {"name": term_name, "args": term_args},
                    registry=LOSS_REGISTRY,
                )
            )
        criterion.set_modules(modules)
    return criterion
