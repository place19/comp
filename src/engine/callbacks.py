from __future__ import annotations

import os
import json
from contextlib import nullcontext
from datetime import datetime
from typing import Any, Dict, Optional

import torch

from src.utils.mlflow_utils import (
    cfg_to_markdown,
    flops_dict_to_markdown,
    make_compact_flops_dict,
    profile_totals,
    yaml_dump_pretty,
)
from src.engine.registry import CALLBACK_REGISTRY


def new_train_state() -> Dict[str, Any]:
    return {
        "epoch": 0,
        "global_step": 0,
        "best_score": float("-inf"),
        "best_epoch": 0,
        "run_name": "",
        "run_dir": "",
    }


class Callback:
    def on_run_start(self, *, state: Dict[str, Any], cfg: dict, model: torch.nn.Module):
        pass

    def on_run_end(self, *, state: Dict[str, Any], cfg: dict, model: torch.nn.Module):
        pass

    def on_epoch_end(self, *, state: Dict[str, Any], cfg: dict, model: torch.nn.Module, logs: Dict[str, Any]):
        pass

    def on_step_end(self, *, state: Dict[str, Any], cfg: dict, model: torch.nn.Module, logs: Dict[str, Any]):
        pass


@CALLBACK_REGISTRY.register("MLflowCallback")
class MLflowCallback(Callback):
    def __init__(self):
        self._enabled = False
        self._run_ctx = nullcontext()
        self._log_params = lambda *args, **kwargs: None
        self._log_metrics = lambda *args, **kwargs: None
        self._log_text = lambda *args, **kwargs: None

    @property
    def log_metrics(self):
        return self._log_metrics

    @property
    def log_text(self):
        return self._log_text

    def on_run_start(self, *, state: Dict[str, Any], cfg: dict, model: torch.nn.Module):
        self._enabled = bool((cfg.get("mlflow") or {}).get("enable", False))
        if not self._enabled:
            return

        import mlflow

        date_tag = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        state["run_name"] = str(cfg["mlflow"]["run_name"]) + "_" + date_tag

        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_url"])
        mlflow.set_experiment(cfg["mlflow"]["experiement_name"])
        self._run_ctx = mlflow.start_run(run_name=state["run_name"])
        self._log_params = mlflow.log_params
        self._log_metrics = mlflow.log_metrics
        self._log_text = mlflow.log_text

        FLOPs_Params_dict = model.get_flops_params(cfg=cfg)
        prof_total = profile_totals(FLOPs_Params_dict)
        prof_encoder = profile_totals({"Encoder": FLOPs_Params_dict.get("Encoder", {})})
        prof_decoder = profile_totals({"Decoder": FLOPs_Params_dict.get("Decoder", {})})

        param_total = sum(p.numel() for p in model.parameters())
        param_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        encoder_param_total = sum(p.numel() for p in model.encoder.parameters())
        encoder_param_trainable = sum(p.numel() for p in model.encoder.parameters() if p.requires_grad)
        decoder_param_total = sum(p.numel() for p in model.decoder.parameters())
        decoder_param_trainable = sum(p.numel() for p in model.decoder.parameters() if p.requires_grad)

        mlflow.log_text(yaml_dump_pretty(cfg), artifact_file="config/config.yaml")
        mlflow.log_text(yaml_dump_pretty(FLOPs_Params_dict), artifact_file="profile/profile_raw.yaml")
        compact_profile = make_compact_flops_dict(FLOPs_Params_dict)
        mlflow.log_text(yaml_dump_pretty(compact_profile), artifact_file="profile/profile_compact.yaml")

        profile_str = flops_dict_to_markdown(FLOPs_Params_dict)
        summary_str = cfg_to_markdown(cfg)
        mlflow.set_tag("mlflow.note.content", profile_str + "\n\n" + summary_str)

        self._log_params(
            {
                "model_param_total_actual": param_total,
                "model_param_trainable_actual": param_trainable,
                "encoder_param_total_actual": encoder_param_total,
                "encoder_param_trainable_actual": encoder_param_trainable,
                "decoder_param_total_actual": decoder_param_total,
                "decoder_param_trainable_actual": decoder_param_trainable,
                "profile_mul": prof_total["Mul"],
                "profile_add": prof_total["Add"],
                "profile_flops": prof_total["FLOPs"],
                "profile_param": prof_total["Param"],
                "encoder_profile_mul": prof_encoder["Mul"],
                "encoder_profile_add": prof_encoder["Add"],
                "encoder_profile_flops": prof_encoder["FLOPs"],
                "encoder_profile_param": prof_encoder["Param"],
                "decoder_profile_mul": prof_decoder["Mul"],
                "decoder_profile_add": prof_decoder["Add"],
                "decoder_profile_flops": prof_decoder["FLOPs"],
                "decoder_profile_param": prof_decoder["Param"],
            }
        )

    def on_run_end(self, *, state: Dict[str, Any], cfg: dict, model: torch.nn.Module):
        if not self._enabled:
            return
        self._run_ctx.__exit__(None, None, None)


@CALLBACK_REGISTRY.register("CheckpointCallback")
class CheckpointCallback(Callback):
    def __init__(self, *, save_root_dir: str, save_dir_name: Optional[str] = None, keep_last: int = 1):
        self.save_root_dir = save_root_dir
        self.save_dir_name = save_dir_name
        self.keep_last = int(keep_last)
        self._prev_last: list[str] = []
        self._prev_best: Optional[str] = None

    def on_run_start(self, *, state: Dict[str, Any], cfg: dict, model: torch.nn.Module):
        if self.save_dir_name is None:
            state["run_dir"] = os.path.join(self.save_root_dir, state.get("run_name") or "run")
        else:
            state["run_dir"] = os.path.join(self.save_root_dir, self.save_dir_name)
        os.makedirs(state["run_dir"], exist_ok=True)

    def save_checkpoint(self, path: str, payload: dict):
        torch.save(payload, path)

    def _write_pointer_json(self, *, run_dir: str, name: str, ckpt_filename: str, meta: Dict[str, Any]):
        pointer_path = os.path.join(run_dir, f"{name}.json")
        tmp_path = pointer_path + ".tmp"
        data = {"path": ckpt_filename}
        data.update(meta or {})
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, pointer_path)

    def on_epoch_end(self, *, state: Dict[str, Any], cfg: dict, model: torch.nn.Module, logs: Dict[str, Any]):
        save_dict = logs.get("_checkpoint_payload")
        if not isinstance(save_dict, dict):
            return

        score = logs.get("_main_score")
        metric_name = str(logs.get("_main_metric") or "score")
        if score is None:
            last_name = f"last_ep{int(state['epoch']):04d}.pt"
        else:
            last_name = f"last_ep{int(state['epoch']):04d}_{metric_name}_{float(score):.4f}.pt"

        last_path = os.path.join(state["run_dir"], last_name)
        self.save_checkpoint(last_path, save_dict)
        self._write_pointer_json(
            run_dir=state["run_dir"],
            name="last",
            ckpt_filename=last_name,
            meta={"epoch": int(state["epoch"]), "metric": metric_name, "score": score},
        )
        self._prev_last.append(last_path)
        while len(self._prev_last) > self.keep_last:
            old = self._prev_last.pop(0)
            if os.path.exists(old):
                os.remove(old)

        if score is not None and float(score) > float(state.get("best_score", float("-inf"))):
            state["best_score"] = float(score)
            state["best_epoch"] = int(state["epoch"])
            best_name = f"best_ep{int(state['epoch']):04d}_{metric_name}_{float(score):.4f}.pt"
            best_path = os.path.join(state["run_dir"], best_name)
            self.save_checkpoint(best_path, save_dict)
            self._write_pointer_json(
                run_dir=state["run_dir"],
                name="best",
                ckpt_filename=best_name,
                meta={"epoch": int(state["epoch"]), "metric": metric_name, "score": float(score)},
            )
            if self._prev_best and os.path.exists(self._prev_best):
                os.remove(self._prev_best)
            self._prev_best = best_path
