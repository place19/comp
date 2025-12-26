from __future__ import annotations

import os
import csv
import io
from typing import Any, Dict, List, Optional

import torch

from src.data.dataloader import build_dataloaders
from src.core.registry import build as build_from_registry
from src.engine.callbacks import Callback, MLflowCallback, new_train_state
from src.engine.registry import CALLBACK_REGISTRY
from src.engine.evaluator import Evaluator
from src.loss.build import build_loss
from src.metrics.build import build_metrics
from src.model.model_build import CSI_Autoencoder
from src.optim.build import build_optimizer
from src.scheduler.build import build_scheduler
from src.utils.utils import set_seed


def _resolve_device(cfg: dict) -> str:
    train_cfg = cfg.get("train_cfg") or {}
    gpu_idx = int(train_cfg.get("gpu_idx", -1))
    if gpu_idx >= 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        if torch.cuda.is_available():
            return "cuda"
        else:
            return "cpu"
    else:
        return "cpu"


def _encoder_input_format(cfg: dict) -> str:
    encoder_cfg_root = cfg["model"]["encoder"]
    encoder_cfg = encoder_cfg_root.get("config", encoder_cfg_root)
    return encoder_cfg.get("input_format", encoder_cfg.get("type", "TF"))


def _make_callbacks(cfg: dict) -> List[Callback]:
    callback_specs = cfg.get("callbacks")
    if callback_specs is None:
        raise KeyError("Missing required config: cfg.callbacks")

    if not isinstance(callback_specs, list):
        raise TypeError("cfg.callbacks must be a list of callback specs")

    callbacks: List[Callback] = []
    for spec in callback_specs:
        callbacks.append(build_from_registry(spec, registry=CALLBACK_REGISTRY))
    return callbacks


def _checkpoint_payload(
    *,
    cfg: dict,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: Optional[torch.cuda.amp.GradScaler],
    state: Dict[str, Any],
) -> dict:
    # torch.compile wraps the original module and prefixes parameter keys with "_orig_mod."
    # For maximum compatibility (e.g., Torch 1.x / TorchScript export tools), save the
    # unwrapped/original module state_dict when available.
    state_dict_model = model
    if hasattr(state_dict_model, "_orig_mod"):
        state_dict_model = state_dict_model._orig_mod
    if hasattr(state_dict_model, "module"):
        try:
            if isinstance(state_dict_model.module, torch.nn.Module):
                state_dict_model = state_dict_model.module
        except Exception:
            pass

    return {
        "model_state_dict": state_dict_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": getattr(scheduler, "state_dict", lambda: {})(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "epoch": int(state.get("epoch", 0)),
        "global_step": int(state.get("global_step", 0)),
        "best_score": float(state.get("best_score", float("-inf"))),
        "best_epoch": int(state.get("best_epoch", 0)),
        "cfg": cfg,
    }


def train(cfg: dict):
    """
    High-level training entrypoint.

    This function builds:
      - model
      - optimizer (registry-driven)
      - scheduler (registry-driven)
      - criterion (registry-driven)
      - evaluator + metrics (registry-driven)
      - callbacks (MLflow + checkpoint by default)
    """
    device = _resolve_device(cfg)

    seed = int((cfg.get("train_cfg") or {}).get("seed", 42))
    set_seed(seed=seed)

    model = CSI_Autoencoder(cfg=cfg).to(device)
    optimizer = build_optimizer(cfg, model)
    if cfg.get('train_cfg').get('compile') is not None:
        print('D', cfg['train_cfg']['compile']['mode'])
        model = torch.compile(model, backend="inductor", mode=cfg['train_cfg']['compile']['mode'])
    else:
        pass
    criterion = build_loss(cfg).to(device)

    input_format = _encoder_input_format(cfg)
    max_SB = cfg["model"]["max_SB"]
    max_port = cfg["model"]["max_port"]
    train_loader = build_dataloaders(cfg=cfg, split="train", max_SB=max_SB, max_port=max_port, input_shape=input_format)
    valid_loader = build_dataloaders(cfg=cfg, split="valid", max_SB=max_SB, max_port=max_port, input_shape=input_format)

    train_cfg = cfg.get("train_cfg") or {}
    epochs = int(train_cfg.get("epoch", 1))
    iter_print = int(train_cfg.get("iter_print", 50))
    check_valid_epoch = int(train_cfg.get("check_valid_epoch", 1))
    use_amp_train = bool((train_cfg.get("use_amp") or {}).get("train", False))
    use_amp_eval = bool((train_cfg.get("use_amp") or {}).get("eval", False))

    total_steps = max(1, epochs * len(train_loader))
    scheduler = build_scheduler(cfg, optimizer, total_steps=total_steps)

    scaler = torch.cuda.amp.GradScaler() if use_amp_train and device == "cuda" else None

    callbacks = _make_callbacks(cfg)
    state = new_train_state()

    for cb in callbacks:
        cb.on_run_start(state=state, cfg=cfg, model=model)

    metrics = build_metrics(cfg)
    evaluator = Evaluator(metrics=metrics)

    mlflow_cb = next((c for c in callbacks if isinstance(c, MLflowCallback)), None)
    log_metrics = mlflow_cb.log_metrics if mlflow_cb is not None else (lambda *a, **k: None)

    for epoch in range(1, epochs + 1):
        state["epoch"] = int(epoch)
        model.train()

        accum: Dict[str, float] = {}
        accum_n = 0

        for i, batch in enumerate(train_loader):
            data, target, SB_mask, port_mask, _meta = batch
            data = data.to(device)
            target = target.to(device)
            SB_mask = SB_mask.to(device)
            port_mask = port_mask.to(device)

            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    outputs = model(data, return_dict=True)
                    batch = {"target": target, "SB_mask": SB_mask, "port_mask": port_mask}
                    loss_out = criterion(outputs=outputs, batch=batch, reduction="mean")
                scaler.scale(loss_out["loss"]).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(data, return_dict=True)
                batch = {"target": target, "SB_mask": SB_mask, "port_mask": port_mask}
                loss_out = criterion(outputs=outputs, batch=batch, reduction="mean")
                loss_out["loss"].backward()
                optimizer.step()

            scheduler.step()

            bsz = int(data.shape[0])
            accum_n += bsz
            for k, v in (loss_out.get("logs") or {}).items():
                try:
                    accum.setdefault(k, 0.0)
                    accum[k] += float(v.detach().cpu().item()) * bsz
                except Exception:
                    pass

            if int(state["global_step"]) % iter_print == 0:
                logs: Dict[str, float] = {}
                for k, v in accum.items():
                    logs[f"Train/{k}"] = v / max(1, accum_n)
                logs["Train/lr"] = float(optimizer.param_groups[0]["lr"])
                log_metrics(logs, step=int(state["global_step"]))
                if "Train/total_loss" in logs:
                    print(f"Ep: {epoch}, Loss: {logs['Train/total_loss']}, Step : ({i}/{len(train_loader)})")
                accum = {}
                accum_n = 0

            step_logs = {"Train/step_loss": float(loss_out["loss"].detach().cpu().item())}
            for cb in callbacks:
                cb.on_step_end(state=state, cfg=cfg, model=model, logs=step_logs)

            state["global_step"] = int(state["global_step"]) + 1

        epoch_logs: Dict[str, Any] = {}

        if epoch % check_valid_epoch == 0:
            result = evaluator.evaluate(
                model=model,
                dataloader=valid_loader,
                device=device,
                use_amp=use_amp_eval and device == "cuda",
                epoch=epoch,
            )
            epoch_logs.update(result["logs"])
            epoch_logs["_main_score"] = result.get("main_score")
            epoch_logs["_main_metric"] = result.get("main_metric")
            log_metrics(result["logs"], step=epoch)

            artifacts = result.get("artifacts") or {}
            if mlflow_cb is not None and artifacts:
                for artifact_name, artifact_obj in artifacts.items():
                    try:
                        rows = artifact_obj
                        if not (isinstance(rows, list) and rows and isinstance(rows[0], dict)):
                            raise TypeError(f"artifact {artifact_name} must be a list[dict]")

                        # Avoid CRLF/CR translation issues when MLflow writes text on Windows.
                        buf = io.StringIO(newline="")
                        fieldnames = list(rows[0].keys())
                        writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
                        writer.writeheader()
                        writer.writerows(rows)
                        mlflow_cb.log_text(
                            buf.getvalue(),
                            artifact_file=f"metrics/epoch_{epoch:04d}/{artifact_name}.csv",
                        )
                    except Exception:
                        pass

            if result.get("main_metric"):
                print(f"Validation EP:{epoch:04d} {result['main_metric']}: {result.get('main_score')}")

        epoch_logs["_checkpoint_payload"] = _checkpoint_payload(
            cfg=cfg,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            state=state,
        )

        for cb in callbacks:
            cb.on_epoch_end(state=state, cfg=cfg, model=model, logs=epoch_logs)

    for cb in callbacks:
        cb.on_run_end(state=state, cfg=cfg, model=model)

    return state
