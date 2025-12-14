import yaml
import os
import torch
import numpy as np
import random

def _get(cfg: dict, key: str, default: any) -> any:
    try:
        val = cfg[key]
    except:
        val = default
    return val

def set_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """
    overrides: ["model.d_model=512", "train.lr=3e-4", "data.batch_size=128"]
    """
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override (no '='): {item}")

        key_str, value_str = item.split("=", 1)
        keys = key_str.split(".")

        # nested dict 찾아 들어가기
        # keys에서 마지막 element (key[-1]) 은 leaf key
        # depth 마지막 직전 element을 d 변수로
        # d에 leaf key를 넣고 value로 값을 덮어 씌움
        d = cfg
        for k in keys[:-1]:
            if k not in d:
                raise KeyError(f"Key '{k}' not found in config while resolving '{item}'")
            d = d[k]

        leaf_key = keys[-1]

        # 값은 yaml.safe_load로 타입 자동 변환
        # "3e-4" -> float, "true" -> bool, "[1,2]" -> list 등
        try:
            value = yaml.safe_load(value_str)
        except Exception:
            # 잘 안되면 그냥 문자열로
            value = value_str

        d[leaf_key] = value

    return cfg

def pack_train_dict(model, optimizer, scheduler, scaler, epoch, global_iter, cfg):
    return {
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "scaler": scaler,
        "epoch": epoch,
        "global_iter": global_iter,
        "cfg": cfg
    }