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
    def compute_scores(self, *, pred, target, SB_mask, port_mask, reduction: str = "none"):
        return self._sgcs(Y_pred=pred, Y=target, SB_mask=SB_mask, port_mask=port_mask, reduction=reduction)

    @torch.no_grad()
    def __call__(self, *, pred, target, SB_mask, port_mask, meta: Optional[dict] = None, sample_offset: int = 0) -> Dict[str, object]:
        # shape: (B, max_SB) with NaNs where invalid
        sgcs = self.compute_scores(pred=pred, target=target, SB_mask=SB_mask, port_mask=port_mask, reduction="none")
        sgcs_np = sgcs.detach().cpu().numpy()
        valid_mask = ~np.isnan(sgcs_np)
        total_sum = float(np.nansum(sgcs_np))
        total_count = int(valid_mask.sum())

        batch = sgcs_np.shape[0]
        extras_sum: Dict[str, float] = {}
        extras_count: Dict[str, int] = {}

        metric_name = self.__class__.__name__

        input_snr = None
        layer = None
        if isinstance(meta, dict):
            input_snr = meta.get("input_snr")
            layer = meta.get("layer")

        # Prefer explicit metadata; fall back to dataset-order cycling if not provided.
        if torch.is_tensor(input_snr):
            input_snr = input_snr.detach().cpu().numpy()
        if torch.is_tensor(layer):
            layer = layer.detach().cpu().numpy()

        if layer is None:
            global_idx = sample_offset + np.arange(batch)
            layer = (global_idx % self.num_layers).astype(np.int64)

        # (2) clean->clean slice: input_snr=35, layer-wise
        if input_snr is not None:
            input_snr_np = np.asarray(input_snr)
            clean_mask = input_snr_np == 35
            for i in range(self.num_layers):
                idx = np.where(clean_mask & (layer == i))[0]
                # MLflow metric name restrictions: avoid '=' and ','
                key = f"{metric_name}_by_layer/input_snr_35/layer_{i}"
                if idx.size:
                    sub = sgcs_np[idx, :]
                    extras_sum[key] = float(np.nansum(sub))
                    extras_count[key] = int((~np.isnan(sub)).sum())
                else:
                    extras_sum[key] = 0.0
                    extras_count[key] = 0

            # (3) per-input-snr mean
            for snr_val in sorted(set(int(x) for x in input_snr_np.tolist())):
                idx = np.where(input_snr_np == snr_val)[0]
                key = f"{metric_name}_by_input_snr/snr_{snr_val}"
                sub = sgcs_np[idx, :] if idx.size else np.empty((0, sgcs_np.shape[1]), dtype=sgcs_np.dtype)
                extras_sum[key] = float(np.nansum(sub))
                extras_count[key] = int((~np.isnan(sub)).sum())

        if self.log_per_sb:
            for sb in range(self.max_SB):
                key = f"{metric_name}_by_sb/sb_{sb}"
                col = sgcs_np[:, sb]
                extras_sum[key] = float(np.nansum(col))
                extras_count[key] = int((~np.isnan(col)).sum())

        return {
            "total_sum": total_sum,
            "total_count": total_count,
            "extras_sum": extras_sum,
            "extras_count": extras_count,
        }
