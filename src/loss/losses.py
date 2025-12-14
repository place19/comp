from __future__ import annotations

from typing import Dict, List, TypedDict

import torch

from src.loss.sgcs import GCS_score, SGCS_score
from src.loss.registry import LOSS_REGISTRY


class LossDict(TypedDict):
    loss: torch.Tensor
    logs: Dict[str, torch.Tensor]

def _masked_mse(pred: torch.Tensor, target: torch.Tensor, SB_mask: torch.Tensor, port_mask: torch.Tensor):
    """
    pred/target: (B, SB, port, 2)
    SB_mask: (B, SB) bool
    port_mask: (B, port) bool
    """
    # (B, SB, port, 1)
    mask = SB_mask[:, :, None, None] & port_mask[:, None, :, None]
    diff2 = (pred - target) ** 2
    diff2 = diff2 * mask
    # sum over all elements
    total = diff2.sum()
    denom = mask.sum() * pred.shape[-1]
    denom = torch.clamp(denom, min=1)
    return total / denom


def _masked_mse_per_sb(pred: torch.Tensor, target: torch.Tensor, SB_mask: torch.Tensor, port_mask: torch.Tensor):
    """
    Returns per-SB MSE: (B, SB)
    """
    # (B, SB, port, 1)
    mask = SB_mask[:, :, None, None] & port_mask[:, None, :, None]
    diff2 = (pred - target) ** 2
    diff2 = diff2 * mask
    # sum over port and 2
    num = diff2.sum(dim=(2, 3))  # (B, SB)
    denom = mask.sum(dim=(2, 3)) * pred.shape[-1]  # (B, SB)
    denom = torch.clamp(denom, min=1)
    return num / denom


@LOSS_REGISTRY.register("SGCSScore")
class SGCSScore(torch.nn.Module):
    def __init__(self, max_SB: int, max_port: int):
        super().__init__()
        self.impl = SGCS_score(max_SB=max_SB, max_port=max_port)

    def forward(self, *, outputs: dict, batch: dict, reduction: str = "mean"):
        pred = outputs["output"]
        target = batch["target"]
        SB_mask = batch["SB_mask"]
        port_mask = batch["port_mask"]
        return self.impl(Y_pred=pred, Y=target, SB_mask=SB_mask, port_mask=port_mask, reduction=reduction)


@LOSS_REGISTRY.register("GCSScore")
class GCSScore(torch.nn.Module):
    def __init__(self, max_SB: int, max_port: int):
        super().__init__()
        self.impl = GCS_score(max_SB=max_SB, max_port=max_port)

    def forward(self, *, outputs: dict, batch: dict, reduction: str = "mean"):
        pred = outputs["output"]
        target = batch["target"]
        SB_mask = batch["SB_mask"]
        port_mask = batch["port_mask"]
        return self.impl(Y_pred=pred, Y=target, SB_mask=SB_mask, port_mask=port_mask, reduction=reduction)

@LOSS_REGISTRY.register("MaskedMSE")
class MaskedMSE(torch.nn.Module):
    def __init__(self, pred_key: str = "output"):
        super().__init__()
        self.pred_key = str(pred_key)

    def forward(self, *, outputs: dict, batch: dict, reduction: str = "mean"):
        pred = outputs[self.pred_key]
        target = batch["target"]
        SB_mask = batch["SB_mask"]
        port_mask = batch["port_mask"]
        if reduction == "mean":
            return _masked_mse(pred, target, SB_mask, port_mask)
        if reduction == "none":
            return _masked_mse_per_sb(pred, target, SB_mask, port_mask)
        raise ValueError(f"Invalid reduction: {reduction}")


@LOSS_REGISTRY.register("WeightedSumLoss")
class WeightedSumLoss(torch.nn.Module):
    """
    Generic criterion:
      total_loss = sum_i weight_i * term_i(outputs, batch)
    Supports per-term transform:
      - transform: "identity" (default) or "one_minus"
    """

    def __init__(self, terms: List[dict]):
        super().__init__()
        if not terms:
            raise ValueError("terms must be non-empty")
        self.terms = terms
        self.modules_ = torch.nn.ModuleList()

        for term in terms:
            name = term.get("name")
            if not name:
                raise KeyError("Each term requires 'name'")
            # term module itself is built in build_loss() and injected via set_modules()
            self.modules_.append(torch.nn.Identity())

    def set_modules(self, modules: List[torch.nn.Module]):
        if len(modules) != len(self.modules_):
            raise ValueError("Module count mismatch")
        for i, m in enumerate(modules):
            self.modules_[i] = m

    def forward(self, *, outputs: dict, batch: dict, reduction: str = "mean") -> LossDict:
        pred = outputs["output"]
        total = pred.new_tensor(0.0)
        logs: Dict[str, torch.Tensor] = {}

        for i, term in enumerate(self.terms):
            weight = float(term.get("weight", 1.0))
            log_key = str(term.get("log_key") or term.get("name") or f"term_{i}")
            transform = str(term.get("transform", "identity"))

            val = self.modules_[i](outputs=outputs, batch=batch, reduction=reduction)
            val_scalar = torch.nanmean(val) if reduction == "none" else val

            logs[log_key] = val_scalar
            logs[f"weight_{log_key}"] = pred.new_tensor(weight)
            if transform == "identity":
                total = total + (pred.new_tensor(weight) * val_scalar)
            elif transform == "one_minus":
                total = total + (pred.new_tensor(weight) * (1.0 - val_scalar))
            else:
                raise ValueError(f"Invalid transform: {transform}")

        logs["total_loss"] = total
        return {"loss": total, "logs": logs}
