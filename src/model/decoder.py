import re
from typing import Optional

import torch

from src.model.registry import MODEL_REGISTRY, build
from src.utils.utils import _get

_INDEXED_BLOCK_KEY_RE = re.compile(r"^block_(\d+)$")


def _collect_blocks(cfg_root: dict) -> list[tuple[int, dict]]:
    items = []
    for k, v in cfg_root.items():
        m = _INDEXED_BLOCK_KEY_RE.match(str(k))
        if not m:
            continue
        items.append((int(m.group(1)), v))
    items.sort(key=lambda t: t[0])
    return items


def _normalize_block_item(block_item) -> dict:
    if not isinstance(block_item, dict):
        raise TypeError(f"Block spec must be a dict, got {type(block_item)}")
    if "name" not in block_item:
        raise KeyError("Each block must define 'name'")
    return block_item


def _call_flops(module, input_shape) -> dict:
    if not hasattr(module, "get_flops_params"):
        return {}

    return module.get_flops_params(input_shape)


@MODEL_REGISTRY.register("TransformerDecoder")
class TransformerDecoder(torch.nn.Module):
    """
    Pipeline-only decoder.
    Expects:
      model.decoder.config: {name, d_embed?, final_activation?}
      model.decoder.block_0..: each has {"name": ..., ...}

    Typical block order:
      DecoderInput -> PositionalEncoding -> TransformerLayer* -> DecoderOut
    """

    def __init__(self, cfg: dict):
        super().__init__()
        decoder_root = cfg["model"]["decoder"]
        meta = decoder_root.get("config", {}) or {}

        self.input_dim = cfg["model"]["latent_dim"]
        self.seq_len = cfg["model"]["max_SB"]
        self.max_port = cfg["model"]["max_port"]
        self.d_embed = _get(cfg=meta, key="d_embed", default=128)
        self.final_activation = _get(cfg=meta, key="final_activation", default="tanh")

        indexed_block_specs = [(idx, _normalize_block_item(spec)) for idx, spec in _collect_blocks(decoder_root)]
        if not indexed_block_specs:
            raise KeyError("TransformerDecoder requires block_0, block_1, ... under model.decoder")

        self.block_cfgs: list[dict] = []
        self.blocks = torch.nn.ModuleList()
        self.block_labels: list[str] = []
        extra = {
            "inpt_dim": self.input_dim,
            "d_embed": self.d_embed,
            "seq_len": self.seq_len,
            "max_port": self.max_port,
        }

        for idx, spec in indexed_block_specs:
            block = build(spec, extra_kwargs=extra)
            cfg_dict = {k: v for k, v in spec.items() if k not in ("name", "args")}
            cfg_dict.update(spec.get("args", {}) or {})
            if "activation" in cfg_dict and "activate" not in cfg_dict:
                cfg_dict["activate"] = cfg_dict.pop("activation")
            self.block_cfgs.append(cfg_dict)
            self.blocks.append(block)
            self.block_labels.append(f"block_{idx}:{spec['name']}")

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        if self.final_activation == "tanh":
            x = torch.tanh(x)
        return x

    @torch.jit.unused
    def get_flops_params(self, cfg: dict):
        blocks_flops: dict = {}
        shape = (self.input_dim,)
        for i, block in enumerate(self.blocks):
            if not hasattr(block, "infer_output_shape"):
                raise AttributeError(f"{block.__class__.__name__} missing infer_output_shape()")
            label = self.block_labels[i] if i < len(self.block_labels) else f"block_{i}:{block.__class__.__name__}"
            blocks_flops[label] = _call_flops(block, shape)
            shape = block.infer_output_shape(shape)
        return blocks_flops


# Backward-compat alias
TF_Decoder = TransformerDecoder
