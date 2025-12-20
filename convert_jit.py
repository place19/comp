from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch

from src.model.model_build import CSI_Autoencoder


@dataclass(frozen=True)
class CheckpointRef:
    ckpt_path: str
    json_path: Optional[str] = None
    json_data: Optional[Dict[str, Any]] = None


class CSI_AutoencoderInference(torch.nn.Module):
    """
    TorchScript-friendly inference wrapper.

    CSI_Autoencoder.forward returns either Tensor or Dict depending on return_dict,
    which breaks torch.jit.script(). This wrapper exposes a single, stable output:
    Tensor (the reconstructed CSI).
    """

    def __init__(self, core: CSI_Autoencoder):
        super().__init__()
        self.encoder = core.encoder
        self.quantization_layer = core.quantization_layer
        self.decoder = core.decoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z_pre_q = self.encoder(x)
        z = self.quantization_layer(z_pre_q)
        y = self.decoder(z)
        return y


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_checkpoint(model_dir: Optional[str], ckpt_path: Optional[str], tag: str) -> CheckpointRef:
    if ckpt_path:
        ckpt_path = os.path.abspath(ckpt_path)
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(ckpt_path)
        return CheckpointRef(ckpt_path=ckpt_path)

    if not model_dir:
        raise ValueError("Either --ckpt-path or --model-dir must be provided.")

    model_dir = os.path.abspath(model_dir)
    if not os.path.isdir(model_dir):
        raise NotADirectoryError(model_dir)

    json_name = f"{tag}.json"
    json_path = os.path.join(model_dir, json_name)
    json_data = _load_json(json_path)
    rel = json_data.get("path")
    if not rel:
        raise KeyError(f"{json_path} missing 'path'")
    ckpt_path = os.path.join(model_dir, str(rel))
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(ckpt_path)
    return CheckpointRef(ckpt_path=os.path.abspath(ckpt_path), json_path=json_path, json_data=json_data)


def _safe_torch_load(path: str, map_location: str = "cpu") -> Dict[str, Any]:
    try:
        # return torch.load(path, map_location=map_location, weights_only=True)  # type: ignore[call-arg]
        return torch.load(path, map_location=map_location, weights_only=False)  # type: ignore[call-arg]
    except TypeError:
        return torch.load(path, map_location=map_location)


def _encoder_input_format(cfg: dict) -> str:
    enc_root = cfg["model"]["encoder"]
    enc_cfg = enc_root.get("config", enc_root) or {}
    return str(enc_cfg.get("input_format", enc_cfg.get("type", "TF")))


def _example_input(cfg: dict, *, batch_size: int, device: torch.device) -> torch.Tensor:
    max_sb = int(cfg["model"]["max_SB"])
    max_port = int(cfg["model"]["max_port"])
    input_format = _encoder_input_format(cfg).upper()
    if input_format == "CNN":
        shape = (batch_size, 2, max_sb, max_port)
    else:
        shape = (batch_size, max_sb, max_port * 2)
    return torch.randn(shape, dtype=torch.float32, device=device)


def _default_out_path(ref: CheckpointRef, method: str) -> str:
    ckpt_dir = os.path.dirname(ref.ckpt_path)
    base = os.path.splitext(os.path.basename(ref.ckpt_path))[0]
    suffix = f".torchscript.{method}.pt"
    return os.path.join(ckpt_dir, base + suffix)


def _maybe_optimize(ts: torch.jit.ScriptModule) -> torch.jit.ScriptModule:
    try:
        ts = torch.jit.freeze(ts)
    except Exception:
        pass
    try:
        ts = torch.jit.optimize_for_inference(ts)
    except Exception:
        pass
    return ts


def _save_meta(out_path: str, *, ref: CheckpointRef, method: str, input_format: str) -> None:
    meta = {
        "torch_version": getattr(torch, "__version__", None),
        "method": method,
        "checkpoint_path": ref.ckpt_path,
        "checkpoint_ref_json": ref.json_path,
        "checkpoint_ref": ref.json_data,
        "input_format": input_format,
    }
    meta_path = out_path + ".json"
    with open(meta_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def convert(
    *,
    ref: CheckpointRef,
    out_path: Optional[str],
    method: str,
    batch_size: int,
    device: str,
    trace_strict: bool,
    validate: bool,
) -> str:
    ckpt = _safe_torch_load(ref.ckpt_path, map_location="cpu")
    cfg = ckpt["cfg"]

    core = CSI_Autoencoder(cfg=cfg)
    core.load_state_dict(ckpt["model_state_dict"])
    core.eval()

    infer = CSI_AutoencoderInference(core).eval()

    device_t = torch.device(device)
    infer = infer.to(device_t)

    method = method.lower()
    if method not in {"auto", "script", "trace"}:
        raise ValueError("--method must be one of: auto, script, trace")

    if out_path is None:
        out_path = _default_out_path(ref, "auto" if method == "auto" else method)
    out_path = os.path.abspath(out_path)

    input_format = _encoder_input_format(cfg)

    example = _example_input(cfg, batch_size=batch_size, device=device_t)

    with torch.no_grad():
        ts: Optional[torch.jit.ScriptModule] = None
        last_err: Optional[BaseException] = None

        if method in {"auto", "script"}:
            try:
                ts = torch.jit.script(infer)
                ts = _maybe_optimize(ts)
                method_used = "script"
            except BaseException as e:
                last_err = e
                ts = None

        if ts is None:
            try:
                ts = torch.jit.trace(infer, example, strict=trace_strict)
                ts = _maybe_optimize(ts)
                method_used = "trace"
            except BaseException as e:
                if last_err is not None:
                    raise RuntimeError(
                        "TorchScript conversion failed.\n"
                        f"- script() error: {last_err}\n"
                        f"- trace()  error: {e}\n"
                        "Tip: this project model forward returns Tensor/Dict depending on flags; "
                        "trace tends to be the most robust path for inference export."
                    ) from e
                raise

        if validate:
            y_eager = infer(example)
            y_jit = ts(example)
            diff = (y_eager - y_jit).abs()
            max_abs = float(diff.max().item())
            mean_abs = float(diff.mean().item())
            max_rel = float((diff / y_eager.abs().clamp_min(1e-12)).max().item())
            ok = bool(torch.allclose(y_eager, y_jit, atol=1e-4, rtol=1e-4))
            print(
                f"[validate] allclose={ok} atol=1e-4 rtol=1e-4 "
                f"max_abs={max_abs:.6g} mean_abs={mean_abs:.6g} max_rel={max_rel:.6g}"
            )
            if not ok:
                raise RuntimeError(f"Validation failed: max_abs={max_abs} mean_abs={mean_abs} max_rel={max_rel}")

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        torch.jit.save(ts, out_path)
        _save_meta(out_path, ref=ref, method=method_used, input_format=input_format)

    return out_path


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Convert a training checkpoint to a TorchScript .pt for inference.")

    src = p.add_argument_group("Checkpoint")
    src.add_argument("--model-dir", type=str, default=None, help="Directory containing best.json/last.json and .pt.")
    src.add_argument("--tag", type=str, default="best", choices=["best", "last"], help="Which json to use under --model-dir.")
    src.add_argument("--ckpt-path", type=str, default=None, help="Direct path to a .pt checkpoint (overrides --model-dir).")

    out = p.add_argument_group("Output")
    out.add_argument("--out", type=str, default=None, help="Output TorchScript path. Default: next to checkpoint.")
    out.add_argument("--method", type=str, default="auto", choices=["auto", "script", "trace"], help="TorchScript conversion method.")

    run = p.add_argument_group("Run")
    run.add_argument("--device", type=str, default="cpu", help="cpu or cuda (e.g. cuda:0).")
    run.add_argument("--batch-size", type=int, default=1, help="Example input batch size (for tracing/validation).")
    run.add_argument("--trace-strict", action="store_true", help="Use strict trace (more constraints).")
    run.add_argument("--validate", action="store_true", help="Compare eager vs TorchScript output on the example input.")

    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    ref = _resolve_checkpoint(args.model_dir, args.ckpt_path, args.tag)
    out_path = convert(
        ref=ref,
        out_path=args.out,
        method=args.method,
        batch_size=int(args.batch_size),
        device=str(args.device),
        trace_strict=bool(args.trace_strict),
        validate=bool(args.validate),
    )
    print(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
