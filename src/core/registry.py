from __future__ import annotations

import importlib
from typing import Any, Callable, Dict, Optional, TypeVar, Union

T = TypeVar("T")


class Registry:
    def __init__(self, *, items: Dict[str, Any]):
        self.items = items

    def register(self, name: Optional[str] = None) -> Callable[[T], T]:
        def deco(obj: T) -> T:
            key = name or getattr(obj, "__name__", None)
            if not key:
                raise ValueError("Registry key could not be inferred")
            if key in self.items:
                raise KeyError(f"Duplicate registry key: {key}")
            self.items[key] = obj
            return obj

        return deco

    def get(self, name: str) -> Any:
        return self.items[name]

    def has(self, name: str) -> bool:
        return name in self.items


def locate(qualified_name: str, registry: Optional[Registry] = None) -> Any:
    """
    Resolve a class/function by:
    - registry key (if provided and registered)
    - 'module:attr' form
    - 'module.attr' form (splits on last dot)
    """
    if registry is not None and registry.has(qualified_name):
        return registry.get(qualified_name)

    if ":" in qualified_name:
        module_name, attr = qualified_name.split(":", 1)
        mod = importlib.import_module(module_name)
        return getattr(mod, attr)

    if "." in qualified_name:
        module_name, attr = qualified_name.rsplit(".", 1)
        mod = importlib.import_module(module_name)
        return getattr(mod, attr)

    raise KeyError(f"Unknown component: {qualified_name}")


Spec = Union[str, Dict[str, Any]]


def _filtered_kwargs(fn: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    try:
        import inspect

        sig = inspect.signature(fn)
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return kwargs
        return {k: v for k, v in kwargs.items() if k in params}
    except Exception:
        return kwargs


def build(
    spec: Spec,
    *,
    registry: Optional[Registry] = None,
    extra_kwargs: Optional[Dict[str, Any]] = None,
) -> Any:
    """
    spec:
      - str: registry key or import path
      - dict: {"name": "...", "args": {...}}
    """
    extra_kwargs = extra_kwargs or {}

    if isinstance(spec, str):
        cls = locate(spec, registry=registry)
        kwargs = _filtered_kwargs(getattr(cls, "__init__", cls), extra_kwargs)
        return cls(**kwargs) if callable(cls) else cls

    if not isinstance(spec, dict):
        raise TypeError(f"Unsupported spec type: {type(spec)}")

    name = spec.get("name")
    if not name:
        raise KeyError("Spec dict must include 'name'")
    args = spec.get("args", {}) or {}
    if not isinstance(args, dict):
        raise TypeError("'args' must be a dict")

    inline_args = {k: v for k, v in spec.items() if k not in ("name", "args")}
    cls = locate(name, registry=registry)

    merged = dict(_filtered_kwargs(getattr(cls, "__init__", cls), extra_kwargs))
    merged.update(inline_args)
    merged.update(args)
    return cls(**merged)
