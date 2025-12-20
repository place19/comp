from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import torch


class Evaluator:
    def __init__(self, *, metrics: List[Any]):
        self.metrics = metrics

    @torch.no_grad()
    def evaluate(
        self,
        *,
        model: torch.nn.Module,
        dataloader,
        device: str,
        use_amp: bool,
        epoch: int,
    ) -> Dict[str, Any]:
        model.eval()

        metric_total_sum: Dict[str, float] = {}
        metric_total_count: Dict[str, int] = {}
        metric_extras_sum: Dict[str, Dict[str, float]] = {}
        metric_extras_count: Dict[str, Dict[str, int]] = {}

        for metric in self.metrics:
            name = metric.__class__.__name__
            metric_total_sum[name] = 0.0
            metric_total_count[name] = 0
            metric_extras_sum[name] = {}
            metric_extras_count[name] = {}

        sgcs_metric = next((m for m in self.metrics if hasattr(m, "compute_scores")), None)
        sgcs_detail_accum: Dict[tuple, list] = {}

        sample_offset = 0
        for data, target, SB_mask, port_mask, meta in dataloader:
            data = data.to(device)
            target = target.to(device)
            SB_mask = SB_mask.to(device)
            port_mask = port_mask.to(device)

            if use_amp:
                with torch.cuda.amp.autocast():
                    out = model(data, return_dict=True)["output"]
            else:
                out = model(data, return_dict=True)["output"]

            if sgcs_metric is not None:
                if not isinstance(meta, dict):
                    raise TypeError("Dataset must return meta dict for detailed SGCS report")

                sgcs = sgcs_metric.compute_scores(
                    pred=out,
                    target=target,
                    SB_mask=SB_mask,
                    port_mask=port_mask,
                    reduction="none",
                )
                sgcs_np = sgcs.detach().cpu().numpy()  # (B, max_SB)
                valid = ~np.isnan(sgcs_np)

                input_snr = meta.get("input_snr")
                ds = meta.get("ds")
                N1 = meta.get("N1")
                N2 = meta.get("N2")
                layer = meta.get("layer")
                type_list = meta.get("type")

                if torch.is_tensor(input_snr):
                    input_snr = input_snr.detach().cpu().numpy()
                if torch.is_tensor(ds):
                    ds = ds.detach().cpu().numpy()
                if torch.is_tensor(N1):
                    N1 = N1.detach().cpu().numpy()
                if torch.is_tensor(N2):
                    N2 = N2.detach().cpu().numpy()
                if torch.is_tensor(layer):
                    layer = layer.detach().cpu().numpy()

                if input_snr is None or ds is None or N1 is None or N2 is None or layer is None or type_list is None:
                    raise KeyError("meta must contain input_snr, ds, N1, N2, layer, type")

                bsz, sb_sz = sgcs_np.shape
                for b in range(bsz):
                    t = str(type_list[b])
                    snr_b = int(input_snr[b])
                    ds_b = int(ds[b])
                    N1_b = int(N1[b])
                    N2_b = int(N2[b])
                    layer_b = int(layer[b])

                    for sb in range(sb_sz):
                        if not valid[b, sb]:
                            continue
                        v = float(sgcs_np[b, sb])
                        k = (snr_b, N1_b, N2_b, t, ds_b, layer_b, int(sb))
                        acc = sgcs_detail_accum.get(k)
                        if acc is None:
                            sgcs_detail_accum[k] = [v, v * v, 1]
                        else:
                            acc[0] += v
                            acc[1] += v * v
                            acc[2] += 1

            for metric in self.metrics:
                result = metric(
                    pred=out,
                    target=target,
                    SB_mask=SB_mask,
                    port_mask=port_mask,
                    meta=meta,
                    sample_offset=sample_offset,
                )
                name = metric.__class__.__name__
                metric_total_sum[name] += float(result["total_sum"])
                metric_total_count[name] += int(result["total_count"])
                for k, s in result["extras_sum"].items():
                    metric_extras_sum[name][k] = metric_extras_sum[name].get(k, 0.0) + float(s)
                for k, c in result["extras_count"].items():
                    metric_extras_count[name][k] = metric_extras_count[name].get(k, 0) + int(c)
            sample_offset += int(data.shape[0])

        logs: Dict[str, float] = {}

        # Default main score = first metric's mean scalar.
        main_score = float("nan")
        main_metric = ""
        if self.metrics:
            main_name = self.metrics[0].__class__.__name__
            main_score = float(metric_total_sum[main_name] / max(1, metric_total_count[main_name]))
            main_metric = main_name

        for metric in self.metrics:
            name = metric.__class__.__name__
            mean_scalar = float(metric_total_sum[name] / max(1, metric_total_count[name]))
            logs[f"Validation/{name}"] = mean_scalar

            for k, s in metric_extras_sum[name].items():
                c = metric_extras_count[name].get(k, 0)
                logs[f"Validation/{k}"] = float(s / max(1, c))

        artifacts: Dict[str, Any] = {}
        if sgcs_detail_accum and sgcs_metric is not None:
            rows: List[Dict[str, Any]] = []
            for (snr_b, N1_b, N2_b, t, ds_b, layer_b, sb), (s, ss, n) in sorted(sgcs_detail_accum.items()):
                mean = float(s / n)
                var = float(max(0.0, (ss / n) - (mean * mean)))
                std = float(np.sqrt(var))
                rows.append(
                    {
                        "input_snr": int(snr_b),
                        "N1": int(N1_b),
                        "N2": int(N2_b),
                        "type": t,
                        "ds": int(ds_b),
                        "layer": int(layer_b),
                        "SB": int(sb),
                        "mean": mean,
                        "std": std,
                        "n": int(n),
                    }
                )
            artifacts[f"{sgcs_metric.__class__.__name__}_detail"] = rows

        return {"logs": logs, "main_score": main_score, "main_metric": main_metric, "artifacts": artifacts}
