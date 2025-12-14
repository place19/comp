from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

from src.loss.sgcs import SGCS_score
from src.metrics.registry import METRIC_REGISTRY


@METRIC_REGISTRY.register("SGCSMetric")
class SGCSMetric:
    def __init__(self, max_SB: int, max_port: int, num_layers: int = 4, log_per_sb: bool = False):
        self.max_SB = int(max_SB)
        self.max_port = int(max_port)
        self.num_layers = int(num_layers)
        self.log_per_sb = bool(log_per_sb)
        self._sgcs = SGCS_score(max_SB=self.max_SB, max_port=self.max_port)

    @torch.no_grad()
    def __call__(self, *, pred, target, SB_mask, port_mask, sample_offset: int = 0) -> Dict[str, object]:
        # shape: (B, max_SB) with NaNs where invalid
        sgcs = self._sgcs(Y_pred=pred, Y=target, SB_mask=SB_mask, port_mask=port_mask, reduction="none")
        sgcs_np = sgcs.detach().cpu().numpy()
        valid_mask = ~np.isnan(sgcs_np)
        total_sum = float(np.nansum(sgcs_np))
        total_count = int(valid_mask.sum())

        # Dataset order cycles layer 0..(num_layers-1); use global sample index so batch boundaries don't break grouping.
        batch = sgcs_np.shape[0]
        global_idx = sample_offset + np.arange(batch)
        extras_sum: Dict[str, float] = {}
        extras_count: Dict[str, int] = {}
        for i in range(self.num_layers):
            idx = np.where((global_idx % self.num_layers) == i)[0]
            key = f"Layer {i} SGCS"
            if idx.size:
                sub = sgcs_np[idx, :]
                extras_sum[key] = float(np.nansum(sub))
                extras_count[key] = int((~np.isnan(sub)).sum())
            else:
                extras_sum[key] = 0.0
                extras_count[key] = 0

        if self.log_per_sb:
            for sb in range(self.max_SB):
                key = f"SB {sb} SGCS"
                col = sgcs_np[:, sb]
                extras_sum[key] = float(np.nansum(col))
                extras_count[key] = int((~np.isnan(col)).sum())

        return {
            "total_sum": total_sum,
            "total_count": total_count,
            "extras_sum": extras_sum,
            "extras_count": extras_count,
        }
