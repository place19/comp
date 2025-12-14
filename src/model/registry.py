from __future__ import annotations

import importlib
import re
from typing import Any, Callable, Dict, List, Optional, TypeVar, Union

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


MODEL_REGISTRY = Registry(items={})


def locate(qualified_name: str) -> Any:
    """
    Resolve a class/function by:
    - registry key (if registered)
    - 'module:attr' form
    - 'module.attr' form (splits on last dot)
    """
    if MODEL_REGISTRY.has(qualified_name):
        return MODEL_REGISTRY.get(qualified_name)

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

_INDEXED_KEY_RE = re.compile(r"^(?P<prefix>[a-zA-Z_]+)_(?P<idx>\d+)$")


def normalize_sequence_spec(spec: Any, *, indexed_prefix: Optional[str] = None) -> List[Any]:
    """
    Allow either:
      - list: [{"name": "...", "args": {...}}, ...]
      - dict: {"block_0": {...}, "block_1": {...}} (or any insertion-ordered mapping)

    If keys match '<indexed_prefix>_<int>' for all items (e.g. block_0, block_1),
    returns values sorted by the numeric suffix; otherwise preserves insertion order.
    """
    if spec is None:
        return []
    if isinstance(spec, list):
        return spec
    if isinstance(spec, dict):
        items = list(spec.items())
        if indexed_prefix is not None:
            parsed = []
            for k, v in items:
                m = _INDEXED_KEY_RE.match(str(k))
                if not m or m.group("prefix") != indexed_prefix:
                    parsed = None
                    break
                parsed.append((int(m.group("idx")), v))
            if parsed is not None:
                return [v for _, v in sorted(parsed, key=lambda t: t[0])]
        return [v for _, v in items]
    raise TypeError(f"Expected list or dict for sequence spec, got {type(spec)}")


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


def build(spec: Spec, *, extra_kwargs: Optional[Dict[str, Any]] = None) -> Any:
    """
    spec:
      - str: registry key or import path
      - dict: {"name": "...", "args": {...}}
    """
    extra_kwargs = extra_kwargs or {}

    if isinstance(spec, str):
        cls = locate(spec)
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

    # Allow inline args:
    #   {"name": "ConvBNAct2d", "in_channels": 2, ...}
    # in addition to the explicit form:
    #   {"name": "ConvBNAct2d", "args": {"in_channels": 2, ...}}
    inline_args = {k: v for k, v in spec.items() if k not in ("name", "args")}

    cls = locate(name)
    # Merge precedence (low -> high):
    #   extra_kwargs (shared defaults) < inline args < explicit args
    # so per-block config always overrides shared defaults.
    merged = dict(_filtered_kwargs(getattr(cls, "__init__", cls), extra_kwargs))
    merged.update(inline_args)
    merged.update(args)  # explicit args win over inline keys
    return cls(**merged)
