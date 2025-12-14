from __future__ import annotations

import math
from typing import Optional

import torch

from src.scheduler.registry import SCHED_REGISTRY


@SCHED_REGISTRY.register("WarmupCosine")
class WarmupCosine(torch.optim.lr_scheduler._LRScheduler):
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr: float = 0.0,
        last_epoch: int = -1,
    ):
        self.warmup = max(1, int(warmup_steps))
        self.total = max(self.warmup + 1, int(total_steps))
        self.min_lr = float(min_lr)
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = self.last_epoch + 1
        lrs = []
        for base_lr in self.base_lrs:
            if step <= self.warmup:
                lr = base_lr * step / self.warmup
            else:
                t = (step - self.warmup) / max(1, self.total - self.warmup)
                lr = self.min_lr + 0.5 * (base_lr - self.min_lr) * (1 + math.cos(math.pi * t))
            lrs.append(lr)
        return lrs


@SCHED_REGISTRY.register("None")
class NoScheduler:
    def __init__(self):
        pass

    def step(self):
        return None

    def state_dict(self):
        return {}

    def load_state_dict(self, state_dict):
        return None

