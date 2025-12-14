from __future__ import annotations

from typing import Iterable, Sequence

import torch

from src.optim.registry import OPTIM_REGISTRY


def split_weight_decay_params(
    model: torch.nn.Module,
    *,
    no_decay_keywords: Sequence[str] = ("bias", "ln", "pe", "pos_embed"),
):
    decay = []
    no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(k in name for k in no_decay_keywords):
            no_decay.append(param)
        else:
            decay.append(param)
    return decay, no_decay


@OPTIM_REGISTRY.register("AdamW")
class AdamWFactory:
    def __init__(
        self,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        no_decay_keywords: Iterable[str] = ("bias", "ln", "pe", "pos_embed"),
    ):
        self.lr = float(lr)
        self.betas = tuple(float(x) for x in betas)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.no_decay_keywords = tuple(str(x) for x in no_decay_keywords)

    def __call__(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        decay, no_decay = split_weight_decay_params(model, no_decay_keywords=self.no_decay_keywords)
        return torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": self.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=self.lr,
            betas=self.betas,
            eps=self.eps,
        )
