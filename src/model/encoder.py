import re
import torch
from typing import Optional

from src.model.registry import MODEL_REGISTRY, build
from src.utils.utils import _get

_INDEXED_BLOCK_KEY_RE = re.compile(r"^block_(\d+)$")


def _collect_blocks(cfg_root: dict) -> list[tuple[int, dict]]:
    items = []
    for k, v in cfg_root.items():
        m = _INDEXED_BLOCK_KEY_RE.match(str(k))
        if not m:
            continue
        if not isinstance(v, dict):
            raise TypeError(f"{k} must be a dict block spec, got {type(v)}")
        items.append((int(m.group(1)), v))
    items.sort(key=lambda t: t[0])
    return items


def _normalize_block_item(block_item) -> dict:
    if not isinstance(block_item, dict):
        raise TypeError(f"Block spec must be a dict, got {type(block_item)}")
    if "name" not in block_item:
        raise KeyError("Each block must define 'name'")
    # Accept either inline args or {"args": {...}}; registry.build supports both.
    return block_item


def _call_flops(module, input_shape) -> dict:
    if not hasattr(module, "get_flops_params"):
        return {}

    return module.get_flops_params(input_shape)


@MODEL_REGISTRY.register("TransformerEncoder")
class TransformerEncoder(torch.nn.Module):
    """
    Pipeline-only encoder.
    Expects:
      model.encoder.config: {name, input_format, d_embed?, final_activation?}
      model.encoder.block_0..: each has {"name": ..., ...}

    Typical block order:
      EncoderEmbedding -> PositionalEncoding -> TransformerLayer* -> EncoderOut
    """

    def __init__(self, cfg: dict):
        super().__init__()
        encoder_root = cfg["model"]["encoder"]
        meta = encoder_root.get("config", {}) or {}

        self.input_dim = cfg["model"]["max_port"] * 2
        self.seq_len = cfg["model"]["max_SB"]
        self.output_dim = cfg["model"]["latent_dim"]
        self.d_embed = _get(cfg=meta, key="d_embed", default=128)
        self.final_activation = _get(cfg=meta, key="final_activation", default="tanh")

        block_items = _collect_blocks(encoder_root)
        if not block_items:
            raise KeyError("TransformerEncoder requires block_0, block_1, ... under model.encoder")

        self.block_labels: list[str] = []
        self.blocks = torch.nn.ModuleList()
        extra = {
            "inpt_dim": self.input_dim,
            "d_embed": self.d_embed,
            "seq_len": self.seq_len,
            "out_dim": self.output_dim,
        }

        for idx, spec in block_items:
            spec = _normalize_block_item(spec)
            block = build(spec, extra_kwargs=extra)
            self.block_labels.append(f"block_{idx}:{spec['name']}")
            self.blocks.append(block)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        if self.final_activation == "tanh":
            x = torch.tanh(x)
        return x

    @torch.jit.unused
    def get_flops_params(self, cfg: dict):
        blocks_flops: dict = {}
        shape = (self.seq_len, self.input_dim)
        for i, block in enumerate(self.blocks):
            if not hasattr(block, "infer_output_shape"):
                raise AttributeError(f"{block.__class__.__name__} missing infer_output_shape()")
            label = self.block_labels[i] if i < len(self.block_labels) else f"block_{i}:{block.__class__.__name__}"
            blocks_flops[label] = _call_flops(block, shape)
            shape = block.infer_output_shape(shape)
        return blocks_flops


@MODEL_REGISTRY.register("CNNEncoder")
class CNNEncoder(torch.nn.Module):
    """
    Pipeline-only encoder.
    Expects:
      model.encoder.config: {name, input_format, final_activation?}
      model.encoder.block_0..: each has {"name": ..., ...}

    Typical block order:
      ConvBNAct2d* -> ... -> CNNOut (last)
    """

    def __init__(self, cfg: dict):
        super().__init__()
        encoder_root = cfg["model"]["encoder"]
        meta = encoder_root.get("config", {}) or {}

        self.max_SB = cfg["model"]["max_SB"]
        self.max_port = cfg["model"]["max_port"]
        self.final_activation = _get(cfg=meta, key="final_activation", default="tanh")

        block_items = _collect_blocks(encoder_root)
        if not block_items:
            raise KeyError("CNNEncoder requires block_0, block_1, ... under model.encoder")

        self.block_labels: list[str] = []
        self.blocks = torch.nn.ModuleList()
        for idx, spec in block_items:
            spec = _normalize_block_item(spec)
            block = build(spec)
            self.block_labels.append(f"block_{idx}:{spec['name']}")
            self.blocks.append(block)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        if self.final_activation == "tanh":
            x = torch.tanh(x)
        return x

    @torch.jit.unused
    def get_flops_params(self, cfg: dict):
        blocks_flops: dict = {}
        shape = (2, self.max_SB, self.max_port)
        for i, block in enumerate(self.blocks):
            if not hasattr(block, "infer_output_shape"):
                raise AttributeError(f"{block.__class__.__name__} missing infer_output_shape()")
            label = self.block_labels[i] if i < len(self.block_labels) else f"block_{i}:{block.__class__.__name__}"
            blocks_flops[label] = _call_flops(block, shape)
            shape = block.infer_output_shape(shape)
        return blocks_flops


# Backward-compat aliases
TF_Encoder = TransformerEncoder
CNN_Encoder = CNNEncoder
