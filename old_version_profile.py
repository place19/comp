import argparse
import os
import random
import statistics
import time
from dataclasses import dataclass
from typing import Optional

import lmdb
import numpy as np
import torch

from src.scheduler.schedulers import WarmupCosine


def set_seed(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_torch_backends(*, deterministic: bool, benchmark: bool, tf32: bool):
    deterministic = bool(deterministic)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = bool(benchmark) if not deterministic else False
    # TF32 can improve speed on Ampere+ at minimal numeric impact for many models.
    try:
        torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
        torch.backends.cudnn.allow_tf32 = bool(tf32)
    except Exception:
        pass


@dataclass
class StepTimes:
    data_wait_s: float
    h2d_ms: float
    compute_ms: float
    step_wall_s: float
    max_mem_alloc_mb: Optional[float] = None


class CSIDataset(torch.utils.data.Dataset):
    def __init__(self, lmdb_path, key_list, max_SB=19, max_port=32, input_shape='TF'):
        self.lmdb_path = lmdb_path
        self.env = None
        self.max_SB = max_SB
        self.max_port = max_port
        self.input_shape = input_shape
        self.key_list = key_list
        # self._load_key_()

    def _ensure_env(self):
        if self.env is None:
            self.env = lmdb.open(
                self.lmdb_path,
                subdir=os.path.isdir(self.lmdb_path),
                readonly=True,
                lock=False,
                readahead=False,
                max_readers=2048,
                meminit=False
            )

    def __len__(self):
        return len(self.key_list)

    def __getstate__(self):
        state = self.__dict__.copy()
        state['env'] = None
        return state

    def _load_key_(self):
        self._ensure_env()
        key = []
        with self.env.begin(write=False) as txn:
            with txn.cursor() as cur:
                for k, _ in cur:
                    if k.startswith(b"__"):
                        continue
                    key.append(k)

    def __getitem__(self, idx):
        self._ensure_env()
        key = self.key_list[idx]
        key_split = key.split('|')
        target_key = key_split[0] + '|35|' + key_split[2] + '|' + key_split[3] + '|' + key_split[4] + '|' + key_split[5]

        key = key.encode('ascii')
        target_key = target_key.encode('ascii')
        with self.env.begin(write=False, buffers=True) as txn:
            buf = txn.get(key)
            target_buf = txn.get(target_key)

            if buf is None:
                raise KeyError(f'missing key {key!r}')
            if target_buf is None:
                raise KeyError(f'missing key {target_key!r}')
            
            arr = np.frombuffer(buf, dtype='<i2').reshape([18, 32, 2])
            arr = arr.copy()
            arr_normalized = np.floor(arr.astype(np.float32) / 4) / 128

            arr_target = np.frombuffer(target_buf, dtype='<i2').reshape([18, 32, 2])
            arr_target = arr_target.copy()
            arr_target_normalized = np.floor(arr_target.astype(np.float32) / 4) / 128

            arr_target_pad = np.zeros([self.max_SB, self.max_port, 2], dtype=np.float32)
            arr_target_pad[:18, :32, :] = arr_target_normalized

            sel_SB = np.arange(18)
            sel_port = np.arange(32)
            ### For TF ###
            if self.input_shape == 'TF':
                arr_sel = arr_normalized[sel_SB[:, None], sel_port[None, :], :]
                input_pad = np.zeros([self.max_SB, self.max_port, 2], dtype=np.float32)
                input_pad[sel_SB[:, None], sel_port[None, :], :] = arr_sel

                input_real = input_pad[:, :, 0]
                input_imag = input_pad[:, :, 1]
                input_concat = np.concatenate([input_imag, input_real], axis=1)

                # port_mask = torch.reshape(port_mask, [-1])

            ### For CNN ###
            if self.input_shape == 'CNN':
                arr_input = np.transpose(arr_normalized, [2, 0, 1]) # Shape: (2, 18, 32)
                input_concat = np.zeros([2, 19, 32], dtype=np.float32)
                input_concat[0, :18, :] = arr_input[1, :, :]
                input_concat[1, :18, :] = arr_input[0, :, :]

            SB_mask = torch.zeros(self.max_SB, dtype=torch.bool)
            SB_mask[sel_SB] = True

            port_mask = torch.zeros(self.max_port, dtype=torch.bool)
            port_mask[sel_port] = True

            data = torch.from_numpy(input_concat)
            target = torch.from_numpy(arr_target_pad)

        return data, target


class SGCS_score(torch.nn.Module):
    def __init__(self, max_SB=19, max_port=32):
        super().__init__()
        self.max_SB = max_SB
        self.max_port = max_port

    def forward(self, Y_pred, Y, mode='mean'):
        Y_pred = Y_pred.float()
        Y = Y.float()
        orig_real = Y[:, :18, :, 0]  # (batch, SB, port, real/imag)
        orig_imag = Y[:, :18, :, 1]
        esti_real = Y_pred[:, :18, :, 0]
        esti_imag = Y_pred[:, :18, :, 1]

        inner_real = orig_real * esti_real + orig_imag * esti_imag
        inner_imag = orig_real * esti_imag - orig_imag * esti_real

        inner_prod_real = torch.sum(inner_real, dim=2)
        inner_prod_imag = torch.sum(inner_imag, dim=2)
        inner_prod = inner_prod_real**2 + inner_prod_imag**2

        orig_norm = torch.sum(orig_real**2 + orig_imag**2, dim=2)
        esti_norm = torch.sum(esti_real**2 + esti_imag**2, dim=2)
        div_min = torch.clamp(orig_norm * esti_norm, min=1e-5)

        sgcs = inner_prod / div_min
        sgcs = torch.clamp(sgcs, max=1)
        if mode=='mean':
            valid_sgcs = torch.mean(sgcs)
        else:
            valid_sgcs = sgcs
        return valid_sgcs


class CNN_Encoder(torch.nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.latent_dim = latent_dim

        self.conv1 = torch.nn.Conv2d(in_channels=2, out_channels=32, kernel_size=3, padding=1, stride=1)
        self.bn1 = torch.nn.BatchNorm2d(32)

        self.conv2 = torch.nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1, stride=1)
        self.bn2 = torch.nn.BatchNorm2d(32)

        self.res1_conv1 = torch.nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1, stride=1)
        self.res1_bn1 = torch.nn.BatchNorm2d(32)
        self.res1_conv2 = torch.nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1, stride=1)
        self.res1_bn2 = torch.nn.BatchNorm2d(32)

        self.res2_conv1 = torch.nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1, stride=1)
        self.res2_bn1 = torch.nn.BatchNorm2d(32)
        self.res2_conv2 = torch.nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1, stride=1)
        self.res2_bn2 = torch.nn.BatchNorm2d(32)

        self.conv3 = torch.nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1, stride=2)
        self.bn3 = torch.nn.BatchNorm2d(64)

        self.res3_conv1 = torch.nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1, stride=1)
        self.res3_bn1 = torch.nn.BatchNorm2d(64)
        self.res3_conv2 = torch.nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1, stride=1)
        self.res3_bn2 = torch.nn.BatchNorm2d(64)

        self.res4_conv1 = torch.nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1, stride=1)
        self.res4_bn1 = torch.nn.BatchNorm2d(64)
        self.res4_conv2 = torch.nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1, stride=1)
        self.res4_bn2 = torch.nn.BatchNorm2d(64)

        self.conv4 = torch.nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1, stride=2)
        self.bn4 = torch.nn.BatchNorm2d(128)

        self.res5_conv1 = torch.nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1, stride=1)
        self.res5_bn1 = torch.nn.BatchNorm2d(128)
        self.res5_conv2 = torch.nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1, stride=1)
        self.res5_bn2 = torch.nn.BatchNorm2d(128)

        self.res6_conv1 = torch.nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1, stride=1)
        self.res6_bn1 = torch.nn.BatchNorm2d(128)
        self.res6_conv2 = torch.nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1, stride=1)
        self.res6_bn2 = torch.nn.BatchNorm2d(128)

        self.dil_res_conv1 = torch.nn.Conv2d(in_channels=128, out_channels=192, kernel_size=3, padding=[1,2], stride=1, dilation=[1,2])
        self.dil_res_bn1 = torch.nn.BatchNorm2d(192)
        self.dil_res_conv2 = torch.nn.Conv2d(in_channels=192, out_channels=192, kernel_size=3, padding=[1,4], stride=1, dilation=[1,4])
        self.dil_res_bn2 = torch.nn.BatchNorm2d(192)
        self.dil_skip_conv = torch.nn.Conv2d(in_channels=128, out_channels=192, kernel_size=1)
        self.dil_skip_bn = torch.nn.BatchNorm2d(192)

        self.pool = torch.nn.AvgPool2d(kernel_size=[5,8])

        self.lin1 = torch.nn.Linear(192, 1024)
        self.lin2 = torch.nn.Linear(1024, self.latent_dim)

    def forward(self, x):
        x = self.conv1(x)
        x = torch.nn.SiLU()(x)
        x = self.bn1(x)

        x = self.conv2(x)
        x = torch.nn.SiLU()(x)
        x_skip = self.bn2(x)

        x = self.res1_conv1(x_skip)
        x = torch.nn.SiLU()(x)
        x = self.res1_bn1(x)
        x = self.res1_conv2(x)
        x = torch.nn.SiLU()(x)
        x = self.res1_bn2(x)
        x_skip = x + x_skip

        x = self.res2_conv1(x_skip)
        x = torch.nn.SiLU()(x)
        x = self.res2_bn1(x)
        x = self.res2_conv2(x)
        x = torch.nn.SiLU()(x)
        x = self.res2_bn2(x)
        x_skip = x + x_skip

        x = self.conv3(x_skip)
        x = torch.nn.SiLU()(x)
        x_skip = self.bn3(x)

        x = self.res3_conv1(x_skip)
        x = torch.nn.SiLU()(x)
        x = self.res3_bn1(x)
        x = self.res3_conv2(x)
        x = torch.nn.SiLU()(x)
        x = self.res3_bn2(x)
        x_skip = x + x_skip

        x = self.res4_conv1(x_skip)
        x = torch.nn.SiLU()(x)
        x = self.res4_bn1(x)
        x = self.res4_conv2(x)
        x = torch.nn.SiLU()(x)
        x = self.res4_bn2(x)
        x_skip = x + x_skip

        x = self.conv4(x_skip)
        x = torch.nn.SiLU()(x)
        x_skip = self.bn4(x)

        x = self.res5_conv1(x_skip)
        x = torch.nn.SiLU()(x)
        x = self.res5_bn1(x)
        x = self.res5_conv2(x)
        x = torch.nn.SiLU()(x)
        x = self.res5_bn2(x)
        x_skip = x + x_skip

        x = self.res6_conv1(x_skip)
        x = torch.nn.SiLU()(x)
        x = self.res6_bn1(x)
        x = self.res6_conv2(x)
        x = torch.nn.SiLU()(x)
        x = self.res6_bn2(x)
        x_skip = x + x_skip

        x = self.dil_res_conv1(x_skip)
        x = torch.nn.SiLU()(x)
        x = self.dil_res_bn1(x)
        x = self.dil_res_conv2(x)
        x = torch.nn.SiLU()(x)
        x = self.dil_res_bn2(x)
        x_skip = self.dil_skip_conv(x_skip)
        x_skip = self.dil_skip_bn(x_skip)
        x_skip = x + x_skip

        x = self.pool(x_skip)
        x = torch.reshape(x, [-1, 192])
        x = self.lin1(x)
        x = torch.nn.SiLU()(x)
        x = self.lin2(x)
        x = torch.tanh(x)
        return x

class TF_Decoder(torch.nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.latent_dim = latent_dim
        self.d_embed = 256
        self.seq_length = 19
        self.ffn_dim = 1024
        self.scale = 32 ** -0.5

        self.lin_embed = torch.nn.Linear(latent_dim, self.d_embed*self.seq_length, bias=False)

        pe = self.sin_cos_pe(d_embed=self.d_embed, seq_len=self.seq_length)
        self.pos_embed = torch.nn.Parameter(pe)

        self.ln1_1 = torch.nn.LayerNorm(self.d_embed)
        self.Q1 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.K1 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.V1 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.O1 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.ln1_2 = torch.nn.LayerNorm(self.d_embed)
        self.ffn1_1 = torch.nn.Linear(self.d_embed, self.ffn_dim)
        self.ffn1_2 = torch.nn.Linear(self.ffn_dim, self.d_embed)

        self.ln2_1 = torch.nn.LayerNorm(self.d_embed)
        self.Q2 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.K2 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.V2 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.O2 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.ln2_2 = torch.nn.LayerNorm(self.d_embed)
        self.ffn2_1 = torch.nn.Linear(self.d_embed, self.ffn_dim)
        self.ffn2_2 = torch.nn.Linear(self.ffn_dim, self.d_embed)

        self.ln3_1 = torch.nn.LayerNorm(self.d_embed)
        self.Q3 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.K3 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.V3 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.O3 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.ln3_2 = torch.nn.LayerNorm(self.d_embed)
        self.ffn3_1 = torch.nn.Linear(self.d_embed, self.ffn_dim)
        self.ffn3_2 = torch.nn.Linear(self.ffn_dim, self.d_embed)

        self.lin_out = torch.nn.Linear(self.d_embed*self.seq_length, 19*32*2, bias=False)

    def forward(self, x):

        x = self.lin_embed(x)
        x = torch.reshape(x, [-1, self.seq_length, self.d_embed])
        x_skip = x + self.pos_embed

        x = self.ln1_1(x_skip)
        x = self.MHA(x, self.Q1, self.K1, self.V1, self.O1, head_num=8, head_dim=32)
        x_skip = x + x_skip

        x = self.ln1_2(x_skip)
        x = self.ffn1_1(x)
        x = torch.nn.ReLU()(x)
        x = self.ffn1_2(x)
        x_skip = x + x_skip

        x = self.ln2_1(x_skip)
        x = self.MHA(x, self.Q2, self.K2, self.V2, self.O2, head_num=8, head_dim=32)
        x_skip = x + x_skip

        x = self.ln2_2(x_skip)
        x = self.ffn2_1(x)
        x = torch.nn.ReLU()(x)
        x = self.ffn2_2(x)
        x_skip = x + x_skip
        
        x = self.ln3_1(x_skip)
        x = self.MHA(x, self.Q3, self.K3, self.V3, self.O3, head_num=8, head_dim=32)
        x_skip = x + x_skip

        x = self.ln3_2(x_skip)
        x = self.ffn3_1(x)
        x = torch.nn.ReLU()(x)
        x = self.ffn3_2(x)
        x_skip = x + x_skip

        x = torch.reshape(x_skip, [-1, self.seq_length*self.d_embed])
        x = self.lin_out(x)

        x = torch.reshape(x, [-1, self.seq_length, 32, 2])
        x = torch.tanh(x)
        return x
    
    def MHA(self, x, Q, K, V, O, head_num, head_dim):
        q = Q(x)
        k = K(x)
        v = V(x)
        q = torch.reshape(q, [-1, self.seq_length, head_num, head_dim])
        k = torch.reshape(k, [-1, self.seq_length, head_num, head_dim])
        v = torch.reshape(v, [-1, self.seq_length, head_num, head_dim])
        q = torch.permute(q, [0, 2, 1, 3])
        k = torch.permute(k, [0, 2, 3, 1])
        v = torch.permute(v, [0, 2, 1, 3])
        attn_logits = torch.matmul(q, k) * self.scale
        with torch.cuda.amp.autocast(enabled=False):
            attn_score = torch.softmax(attn_logits, dim=-1, dtype=torch.float32).to(attn_logits.dtype)
        attn_out = torch.matmul(attn_score, v)
        attn_out = torch.permute(attn_out, [0, 2, 1, 3]) # B, head_num, seq_len, head_dim -> B, seq_len, head_num, head_dim
        attn_out = torch.reshape(attn_out, [-1, self.seq_length, head_num * head_dim])
        out = O(attn_out)
        return out

    def sin_cos_pe(self, d_embed: int, seq_len: int):
        position = torch.arange(seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_embed, 2, dtype=torch.float) * (-torch.log(torch.tensor(10000.0)) / d_embed))
        pe = torch.zeros(seq_len, d_embed)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe
    
class Autoencoder(torch.nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.encoder = CNN_Encoder(latent_dim=latent_dim)
        self.decoder = TF_Decoder(latent_dim=latent_dim)

    def forward(self, x):
        z = self.encoder(x)
        quant_z = self.quant_layer(z)
        x_hat = self.decoder(quant_z)
        return x_hat
    
    def quant_layer(self, z):
        x = torch.clamp(z, min=-1.0, max=1.0)
        x_q = (torch.round((x + 1) * 3 / 2)) / 3 * 2 - 1
        return x + (x_q - x).detach()
    

def _build_key_list(
    *,
    slots: int,
    layers: int,
    channel: str,
    input_snr: int,
    ds: int,
    n1: int,
    n2: int,
) -> list[str]:
    keys: list[str] = []
    for slot_idx in range(int(slots)):
        for ly in range(int(layers)):
            keys.append(f"{channel}|{int(input_snr)}|{int(ds)}|{int(n1)},{int(n2)}|{slot_idx:06d}|{ly}")
    return keys


def _fmt_stats(values: list[float], unit: str) -> str:
    if not values:
        return f"(no samples)"

    values_sorted = sorted(values)
    mean = statistics.fmean(values_sorted)

    def pct(p: float) -> float:
        if len(values_sorted) == 1:
            return values_sorted[0]
        k = (len(values_sorted) - 1) * (p / 100.0)
        f = int(k)
        c = min(f + 1, len(values_sorted) - 1)
        if f == c:
            return values_sorted[f]
        return values_sorted[f] + (values_sorted[c] - values_sorted[f]) * (k - f)

    return (
        f"mean={mean:.4f}{unit}, p50={pct(50):.4f}{unit}, p90={pct(90):.4f}{unit}, "
        f"p95={pct(95):.4f}{unit}, min={values_sorted[0]:.4f}{unit}, max={values_sorted[-1]:.4f}{unit}"
    )


def main():
    parser = argparse.ArgumentParser(description="old_version.py + per-step profiling (data wait / H2D / compute)")
    parser.add_argument("--gpu", type=str, default=None, help="CUDA_VISIBLE_DEVICES value (e.g. '0'); default: unchanged")
    parser.add_argument("--seed", type=int, default=9999)
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="cuDNN deterministic mode (slower, reproducible)",
    )
    parser.add_argument(
        "--benchmark",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="cuDNN benchmark mode (faster, nondeterministic)",
    )
    parser.add_argument(
        "--tf32",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable TF32 matmul/conv where supported",
    )

    parser.add_argument("--train_lmdb", type=str, default="D:/cdl_lmdb/CDL_train")
    parser.add_argument("--valid_lmdb", type=str, default="D:/cdl_lmdb/CDL_valid")
    parser.add_argument("--channel", type=str, default="A")
    parser.add_argument("--input_snr", type=int, default=35)
    parser.add_argument("--ds", type=int, default=100)
    parser.add_argument("--n1", type=int, default=8)
    parser.add_argument("--n2", type=int, default=2)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--train_slots", type=int, default=80000, help="Slot count per layer (old default: 80000)")
    parser.add_argument("--valid_slots", type=int, default=10000)
    parser.add_argument("--max_SB", type=int, default=19)
    parser.add_argument("--max_port", type=int, default=32)

    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--pin_memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--persistent_workers", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--non_blocking", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--min_lr", type=float, default=1.0e-6)

    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use torch.compile(model) to speed up compute (PyTorch 2.x)",
    )
    parser.add_argument(
        "--compile_mode",
        type=str,
        default="default",
        choices=["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"],
        help="torch.compile mode",
    )
    parser.add_argument(
        "--compile_backend",
        type=str,
        default="inductor",
        help="torch.compile backend (default: inductor)",
    )
    parser.add_argument(
        "--compile_fullgraph",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="torch.compile(fullgraph=...)",
    )
    parser.add_argument(
        "--compile_dynamic",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="torch.compile(dynamic=...) (may help if shapes vary)",
    )

    parser.add_argument("--steps", type=int, default=200, help="Measured steps (after warmup)")
    parser.add_argument("--warmup_iters", type=int, default=20, help="Warmup iterations before measurement")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--log_every", type=int, default=0, help="0 disables per-step prints")

    args = parser.parse_args()

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    if args.persistent_workers and int(args.num_workers) <= 0:
        raise ValueError("--persistent_workers requires --num_workers > 0")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(args.seed)
    configure_torch_backends(deterministic=args.deterministic, benchmark=args.benchmark, tf32=args.tf32)

    base_model = Autoencoder(latent_dim=args.latent_dim).to(device)

    train_key_list = _build_key_list(
        slots=args.train_slots,
        layers=args.layers,
        channel=args.channel,
        input_snr=args.input_snr,
        ds=args.ds,
        n1=args.n1,
        n2=args.n2,
    )
    valid_key_list = _build_key_list(
        slots=args.valid_slots,
        layers=args.layers,
        channel=args.channel,
        input_snr=args.input_snr,
        ds=args.ds,
        n1=args.n1,
        n2=args.n2,
    )

    train_dataset = CSIDataset(lmdb_path=args.train_lmdb, key_list=train_key_list, max_SB=args.max_SB, max_port=args.max_port, input_shape="CNN")
    valid_dataset = CSIDataset(lmdb_path=args.valid_lmdb, key_list=valid_key_list, max_SB=args.max_SB, max_port=args.max_port, input_shape="CNN")

    train_dataloader = torch.utils.data.DataLoader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=bool(args.pin_memory),
        persistent_workers=bool(args.persistent_workers),
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        drop_last=False,
    )
    valid_dataloader = torch.utils.data.DataLoader(
        dataset=valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=bool(args.pin_memory),
        persistent_workers=bool(args.persistent_workers),
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        drop_last=False,
    )

    step_per_epoch = len(train_dataloader)

    no_decay_keywords = ["bias", "ln", "pe", "pos_embed"]
    decay = []
    no_decay = []
    for name, param in base_model.named_parameters():
        if not param.requires_grad:
            continue
        if any(k in name for k in no_decay_keywords):
            no_decay.append(param)
        else:
            decay.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.01},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=[0.9, 0.999],
        eps=1.0e-8,
    )

    total_steps = max(1, int(args.epochs) * int(step_per_epoch))
    scheduler = WarmupCosine(
        optimizer=optimizer,
        warmup_steps=int(args.warmup_steps),
        total_steps=total_steps,
        min_lr=float(args.min_lr),
    )

    SGCS_loss = SGCS_score()
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp) and device == "cuda")

    model = base_model
    compile_time_s: Optional[float] = None
    if bool(args.compile):
        if not hasattr(torch, "compile"):
            raise RuntimeError(f"--compile requires torch.compile (PyTorch 2.x); torch={torch.__version__}")

        # Ensure we don't accidentally include first-iteration compile cost in measured steps.
        if int(args.warmup_iters) <= 0:
            args.warmup_iters = 10

        t_compile0 = time.perf_counter()
        mode = None if str(args.compile_mode) == "default" else str(args.compile_mode)
        model = torch.compile(
            base_model,
            backend=str(args.compile_backend),
            mode=mode,
            fullgraph=bool(args.compile_fullgraph),
            dynamic=bool(args.compile_dynamic),
        )
        t_compile1 = time.perf_counter()
        compile_time_s = float(t_compile1 - t_compile0)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    model.train()
    it = iter(train_dataloader)

    # Warmup (stabilize kernels/caches)
    for _ in range(int(args.warmup_iters)):
        try:
            data, target = next(it)
        except StopIteration:
            it = iter(train_dataloader)
            data, target = next(it)

        if device == "cuda":
            data = data.to(device, non_blocking=bool(args.non_blocking))
            target = target.to(device, non_blocking=bool(args.non_blocking))
        else:
            data = data.to(device)
            target = target.to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
            output = model(data)
            loss = 1 - SGCS_loss(Y_pred=output, Y=target)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    times: list[StepTimes] = []
    for step_idx in range(int(args.steps)):
        t_fetch0 = time.perf_counter()
        try:
            data, target = next(it)
        except StopIteration:
            it = iter(train_dataloader)
            data, target = next(it)
        t_fetch1 = time.perf_counter()
        data_wait_s = t_fetch1 - t_fetch0

        optimizer.zero_grad(set_to_none=True)
        t_step0 = time.perf_counter()

        if device == "cuda":
            h2d_s = torch.cuda.Event(enable_timing=True)
            h2d_e = torch.cuda.Event(enable_timing=True)
            comp_s = torch.cuda.Event(enable_timing=True)
            comp_e = torch.cuda.Event(enable_timing=True)

            h2d_s.record()
            data = data.to(device, non_blocking=bool(args.non_blocking))
            target = target.to(device, non_blocking=bool(args.non_blocking))
            h2d_e.record()

            comp_s.record()
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                output = model(data)
                loss = 1 - SGCS_loss(Y_pred=output, Y=target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            comp_e.record()

            torch.cuda.synchronize()
            h2d_ms = float(h2d_s.elapsed_time(h2d_e))
            compute_ms = float(comp_s.elapsed_time(comp_e))
            max_mem_alloc_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
        else:
            data = data.to(device)
            target = target.to(device)
            h2d_ms = 0.0
            t_comp0 = time.perf_counter()
            with torch.cuda.amp.autocast(enabled=False):
                output = model(data)
                loss = 1 - SGCS_loss(Y_pred=output, Y=target)
            loss.backward()
            optimizer.step()
            scheduler.step()
            t_comp1 = time.perf_counter()
            compute_ms = (t_comp1 - t_comp0) * 1000.0
            max_mem_alloc_mb = None

        t_step1 = time.perf_counter()
        step_wall_s = t_step1 - t_step0

        times.append(
            StepTimes(
                data_wait_s=float(data_wait_s),
                h2d_ms=float(h2d_ms),
                compute_ms=float(compute_ms),
                step_wall_s=float(step_wall_s),
                max_mem_alloc_mb=max_mem_alloc_mb,
            )
        )

        if args.log_every and (step_idx % int(args.log_every) == 0):
            print(
                f"step={step_idx:04d} "
                f"data_wait={data_wait_s:.4f}s "
                f"h2d={h2d_ms:.2f}ms "
                f"compute={compute_ms:.2f}ms "
                f"step_wall={step_wall_s:.4f}s"
                + (f" max_mem={max_mem_alloc_mb:.1f}MB" if max_mem_alloc_mb is not None else "")
            )

    data_wait = [t.data_wait_s for t in times]
    h2d = [t.h2d_ms for t in times]
    compute = [t.compute_ms for t in times]
    wall = [t.step_wall_s for t in times]

    print("\n=== Profiling summary (train steps) ===")
    print(
        f"torch={torch.__version__}, device={device}, batch_size={args.batch_size}, num_workers={args.num_workers}, "
        f"amp={bool(args.amp)}, compile={bool(args.compile)}"
    )
    if bool(args.compile):
        print(
            f"compile_backend={args.compile_backend}, compile_mode={args.compile_mode}, "
            f"fullgraph={bool(args.compile_fullgraph)}, dynamic={bool(args.compile_dynamic)}"
            + (f", compile_wrap_time={compile_time_s:.3f}s" if compile_time_s is not None else "")
        )
    print(f"data_wait: {_fmt_stats(data_wait, 's')}")
    print(f"h2d:      {_fmt_stats(h2d, 'ms')}")
    print(f"compute:  {_fmt_stats(compute, 'ms')}")
    print(f"step_wall:{_fmt_stats(wall, 's')}")
    if device == "cuda":
        print(f"peak max_memory_allocated={torch.cuda.max_memory_allocated()/(1024*1024):.1f} MB")

    # Optional: quick validation pass (no timing)
    if len(valid_dataloader) > 0:
        model.eval()
        with torch.no_grad():
            for _step, (data, target) in enumerate(valid_dataloader):
                data = data.to(device, non_blocking=bool(args.non_blocking)) if device == "cuda" else data.to(device)
                target = target.to(device, non_blocking=bool(args.non_blocking)) if device == "cuda" else target.to(device)
                _ = model(data)
                break


if __name__ == "__main__":
    main()
