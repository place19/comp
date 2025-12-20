from __future__ import annotations

from typing import Dict, List, TypedDict

import torch

from src.loss.sgcs import GCS_score, SGCS_score
from src.loss.registry import LOSS_REGISTRY


class LossDict(TypedDict):
    loss: torch.Tensor
    logs: Dict[str, torch.Tensor]

def _tree_to_fp32(obj):
    if torch.is_tensor(obj):
        return obj.float() if obj.is_floating_point() and obj.dtype != torch.float32 else obj
    if isinstance(obj, dict):
        return {k: _tree_to_fp32(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        t = [_tree_to_fp32(v) for v in obj]
        return type(obj)(t)
    return obj

def _masked_mse(pred: torch.Tensor, target: torch.Tensor, SB_mask: torch.Tensor, port_mask: torch.Tensor):
    """
    pred/target: (B, SB, port, 2)
    SB_mask: (B, SB) bool
    port_mask: (B, port) bool
    """
    pred = pred.float()
    target = target.float()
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
    pred = pred.float()
    target = target.float()
    # (B, SB, port, 1)
    mask = SB_mask[:, :, None, None] & port_mask[:, None, :, None]
    diff2 = (pred - target) ** 2
    diff2 = diff2 * mask
    # sum over port and 2
    num = diff2.sum(dim=(2, 3))  # (B, SB)
    denom = mask.sum(dim=(2, 3)) * pred.shape[-1]  # (B, SB)
    denom = torch.clamp(denom, min=1)
    return num / denom

def phase_aligned_mse_loss(pred: torch.Tensor, target: torch.Tensor, sb_mask: torch.Tensor, port_mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Phase-aligned MSE.
    pred, target: (B, SB, P, 2)  [real, imag]
    sb_mask:            (B, SB) bool
    port_mask:          (B, P)  bool

    For each (B, SB), compute phi = arg(target^H pred) using only active ports,
    rotate pred by e^{-j phi}, then compute MSE over active (SB,port).
    """
    assert pred.shape == target.shape
    assert pred.dim() == 4 and pred.size(-1) == 2

    # work in float32 for stability
    pr = pred[..., 0].float()
    pi = pred[..., 1].float()
    tr = target[..., 0].float()
    ti = target[..., 1].float()

    B, SB, P = pr.shape

    m_bp = port_mask[:, None, :].to(torch.float32)   # (B, 1, P)
    m_temp = sb_mask[:, :, None] & port_mask[:, None, :]
    m_bsp = m_temp.to(dtype=torch.float32)       # (B, SB, P)

    # z = target^H pred = sum_p conj(t)*p
    # real(z) = sum( tr*pr + ti*pi )
    # imag(z) = sum( tr*pi - ti*pr )
    real_z = ((tr * pr + ti * pi) * m_bp).sum(dim=-1)  # (B, SB)
    imag_z = ((tr * pi - ti * pr) * m_bp).sum(dim=-1)  # (B, SB)

    phi = torch.atan2(imag_z, real_z).detach()  # (B, SB) ; atan2(0,0)=0 ok
    c = torch.cos(phi).unsqueeze(-1)   # (B, SB, 1)
    s = torch.sin(phi).unsqueeze(-1)   # (B, SB, 1)

    # rotate pred by e^{-jphi}:  (pr + j pi) * (c - j s)
    # pr_rot = pr*c + pi*s
    # pi_rot = pi*c - pr*s
    pr_rot = pr * c + pi * s
    pi_rot = pi * c - pr * s

    err2 = (pr_rot - tr).square() + (pi_rot - ti).square()  # (B, SB, P)
    err2 = err2 * m_bsp

    denom = m_bsp.sum().clamp_min(1.0)
    return err2.sum() / denom

def phase_aligned_mse_loss_per_sb(pred: torch.Tensor, target: torch.Tensor, sb_mask: torch.Tensor, port_mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Phase-aligned MSE.
    pred, target: (B, SB, P, 2)  [real, imag]
    sb_mask:            (B, SB) bool
    port_mask:          (B, P)  bool

    For each (B, SB), compute phi = arg(target^H pred) using only active ports,
    rotate pred by e^{-j phi}, then compute MSE over active (SB,port).
    """
    assert pred.shape == target.shape
    assert pred.dim() == 4 and pred.size(-1) == 2

    # work in float32 for stability
    pr = pred[..., 0].float()
    pi = pred[..., 1].float()
    tr = target[..., 0].float()
    ti = target[..., 1].float()

    B, SB, P = pr.shape

    m_bp = port_mask[:, None, :].to(torch.float32)   # (B, 1, P)
    m_temp = sb_mask[:, :, None] & port_mask[:, None, :]
    m_bsp = m_temp.to(dtype=torch.float32)       # (B, SB, P)

    # z = target^H pred = sum_p conj(t)*p
    # real(z) = sum( tr*pr + ti*pi )
    # imag(z) = sum( tr*pi - ti*pr )
    real_z = ((tr * pr + ti * pi) * m_bp).sum(dim=-1)  # (B, SB)
    imag_z = ((tr * pi - ti * pr) * m_bp).sum(dim=-1)  # (B, SB)

    phi = torch.atan2(imag_z, real_z).detach()  # (B, SB) ; atan2(0,0)=0 ok
    c = torch.cos(phi).unsqueeze(-1)   # (B, SB, 1)
    s = torch.sin(phi).unsqueeze(-1)   # (B, SB, 1)

    # rotate pred by e^{-jphi}:  (pr + j pi) * (c - j s)
    # pr_rot = pr*c + pi*s
    # pi_rot = pi*c - pr*s
    pr_rot = pr * c + pi * s
    pi_rot = pi * c - pr * s

    err2 = (pr_rot - tr).square() + (pi_rot - ti).square()  # (B, SB, P)
    err2 = err2 * m_bsp

    denom = m_bsp.sum(dim=2).clamp_min(1.0)
    out = err2.sum(dim=2) / denom
    return out.masked_fill(~sb_mask, torch.nan)

def sb_norm1_loss(pred: torch.Tensor, sb_mask: torch.Tensor, port_mask: torch.Tensor, target_norm: float = 1.0, eps: float = 1e-8) -> torch.Tensor:
    """
    Per-(B,SB) norm penalty, using only active ports.
    pred:  (B, SB, P, 2)
    sb_mask:  (B, SB) bool
    port_mask:(B, P)  bool

    norm(b,s) = sqrt( sum_{p active} |pred(b,s,p)|^2 )
    loss = mean_{active (b,s)} (norm - target_norm)^2
    """
    assert pred.dim() == 4 and pred.size(-1) == 2

    pr = pred[..., 0].float()
    pi = pred[..., 1].float()

    m_bp = port_mask[:, None, :].to(torch.float32)   # (B, 1, P)
    m_bs = sb_mask.to(torch.float32)                 # (B, SB)

    norm2 = ((pr.square() + pi.square()) * m_bp).sum(dim=-1)  # (B, SB)
    norm = torch.sqrt(norm2.clamp_min(eps))

    diff2 = (norm - float(target_norm)).square() * m_bs
    denom = m_bs.sum().clamp_min(1.0)
    return diff2.sum() / denom

def sb_norm1_loss_per_sb(pred: torch.Tensor, sb_mask: torch.Tensor, port_mask: torch.Tensor, target_norm: float = 1.0, eps: float = 1e-8) -> torch.Tensor:
    """
    Per-(B,SB) norm penalty, using only active ports.
    pred:  (B, SB, P, 2)
    sb_mask:  (B, SB) bool
    port_mask:(B, P)  bool

    norm(b,s) = sqrt( sum_{p active} |pred(b,s,p)|^2 )
    loss = mean_{active (b,s)} (norm - target_norm)^2
    """
    assert pred.dim() == 4 and pred.size(-1) == 2

    pr = pred[..., 0].float()
    pi = pred[..., 1].float()

    m_bp = port_mask[:, None, :].to(torch.float32)   # (B, 1, P)
    m_bs = sb_mask.to(torch.float32)                 # (B, SB)

    norm2 = ((pr.square() + pi.square()) * m_bp).sum(dim=-1)  # (B, SB)
    norm = torch.sqrt(norm2.clamp_min(eps))

    diff2 = (norm - float(target_norm)).square() * m_bs
    return diff2.masked_fill(~sb_mask, torch.nan)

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


@LOSS_REGISTRY.register("PhaseAlignedMSE")
class PhaseAlignedMSE(torch.nn.Module):
    def __init__(self, pred_key: str = "output"):
        super().__init__()
        self.pred_key = str(pred_key)

    def forward(self, *, outputs: dict, batch: dict, reduction: str = "mean"):
        pred = outputs[self.pred_key]
        target = batch["target"]
        SB_mask = batch["SB_mask"]
        port_mask = batch["port_mask"]
        if reduction == "mean":
            return phase_aligned_mse_loss(pred, target, SB_mask, port_mask)
        if reduction == "none":
            return phase_aligned_mse_loss_per_sb(pred, target, SB_mask, port_mask)
        raise ValueError(f"Invalid reduction: {reduction}")

@LOSS_REGISTRY.register("SBNormLoss")
class SBNormLoss(torch.nn.Module):
    def __init__(self, pred_key: str = "output"):
        super().__init__()
        self.pred_key = str(pred_key)

    def forward(self, *, outputs: dict, batch: dict, reduction: str = "mean"):
        pred = outputs[self.pred_key]
        target = batch["target"]
        SB_mask = batch["SB_mask"]
        port_mask = batch["port_mask"]
        if reduction == "mean":
            return sb_norm1_loss(pred, SB_mask, port_mask)
        if reduction == "none":
            return sb_norm1_loss_per_sb(pred, SB_mask, port_mask)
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
        with torch.cuda.amp.autocast(enabled=False):
            outputs_fp32 = _tree_to_fp32(outputs)
            batch_fp32 = _tree_to_fp32(batch)

            pred = outputs_fp32["output"]
            total = pred.new_tensor(0.0)
            logs: Dict[str, torch.Tensor] = {}

            for i, term in enumerate(self.terms):
                weight = float(term.get("weight", 1.0))
                log_key = str(term.get("log_key") or term.get("name") or f"term_{i}")
                transform = str(term.get("transform", "identity"))

                val = self.modules_[i](outputs=outputs_fp32, batch=batch_fp32, reduction=reduction)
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
