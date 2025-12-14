from __future__ import annotations

from typing import Any, Dict, List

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

        sample_offset = 0
        for data, target, SB_mask, port_mask in dataloader:
            data = data.to(device)
            target = target.to(device)
            SB_mask = SB_mask.to(device)
            port_mask = port_mask.to(device)

            if use_amp:
                with torch.cuda.amp.autocast():
                    out = model(data, return_dict=True)["output"]
            else:
                out = model(data, return_dict=True)["output"]

            for metric in self.metrics:
                result = metric(
                    pred=out,
                    target=target,
                    SB_mask=SB_mask,
                    port_mask=port_mask,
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

        return {"logs": logs, "main_score": main_score, "main_metric": main_metric}
