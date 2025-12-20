import torch
from src.utils.profile_utils import (
    linear_profile,
    add_layer_profile,
    layer_norm_profile,
    matmul_profile,
    QK_normal_profile,
    add_profile,
    activation_profile,
)
from src.model.registry import MODEL_REGISTRY
from typing import Tuple

@MODEL_REGISTRY.register("PositionalEncoding")
class PositionalEncoding(torch.nn.Module):
    def __init__(self, d_embed: int, seq_len: int, mode: str):
        super(PositionalEncoding, self).__init__()
        self.d_embed = d_embed
        self.seq_len = seq_len
        self.mode = mode
        if mode == 'sin_cos_pe':
            self.pos_embed = self.sin_cos_pe(d_embed=d_embed, seq_len=seq_len)
        elif mode == 'sin_cos_learnable':
            pe = self.sin_cos_pe(d_embed=d_embed, seq_len=seq_len)
            self.pos_embed = torch.nn.Parameter(pe)
        elif mode == 'learnable_randn':
            self.pos_embed = torch.nn.Parameter(torch.zeros(1, seq_len, d_embed))
            torch.nn.init.trunc_normal_(self.pos_embed, std=0.02)
        elif mode == 'None':
            self.pos_embed = 0
        else:
            raise RuntimeError("Invalid positional encoding mode")

    def sin_cos_pe(self, d_embed: int, seq_len: int):
        position = torch.arange(seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_embed, 2, dtype=torch.float) * (-torch.log(torch.tensor(10000.0)) / d_embed))
        pe = torch.zeros(seq_len, d_embed)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe

    def forward(self, x):
        return x + self.pos_embed

    @torch.jit.unused
    def get_flops_params(self, input_shape: Tuple[int, int]) -> dict:
        block_flops_param_dict = {}
        if self.mode == 'sin_cos_pe':
            pe_flops_param_dict = add_profile(self.seq_len, self.d_embed)
            block_flops_param_dict = {'Add': pe_flops_param_dict}
            return block_flops_param_dict
        elif (self.mode == 'sin_cos_learnable') or (self.mode == 'learnable_randn'):
            pe_flops_param_dict = add_layer_profile(self.seq_len, self.d_embed)
            block_flops_param_dict.update({'Add_layer': pe_flops_param_dict})
            return block_flops_param_dict
        elif self.mode == 'None':
            return {}
        return {}

    @torch.jit.unused
    def infer_output_shape(self, input_shape: Tuple[int, int]) -> Tuple[int, int]:
        return input_shape


# Backward-compat alias
positional_encoding = PositionalEncoding

@MODEL_REGISTRY.register("MultiHeadAttention")
class MultiHeadAttention(torch.nn.Module):
    def __init__(self, d_embed: int, seq_len: int, head_num: int = 4,
                 bias_Q: bool = True, bias_K: bool = True, bias_V: bool = True, bias_O: bool = True):
        super(MultiHeadAttention, self).__init__()
        self.seq_len = seq_len
        self.head_num = head_num
        self.d_embed = d_embed
        # Q/K/V are computed via separate Linear layers (no fused qkv projection).
        self.Q = torch.nn.Linear(d_embed, d_embed, bias=bias_Q)
        self.K = torch.nn.Linear(d_embed, d_embed, bias=bias_K)
        self.V = torch.nn.Linear(d_embed, d_embed, bias=bias_V)
        self.O = torch.nn.Linear(d_embed, d_embed, bias=bias_O)
        self.head_dim = d_embed // head_num
        self.scale = self.head_dim ** -0.5
        if (d_embed % head_num) != 0:
            raise RuntimeError("Multi head attention head_dim mismatch")

    def forward(self, x):
        q = self.Q(x)
        k = self.K(x)
        v = self.V(x)
        q = torch.reshape(q, [-1, self.seq_len, self.head_num, self.head_dim])
        k = torch.reshape(k, [-1, self.seq_len, self.head_num, self.head_dim])
        v = torch.reshape(v, [-1, self.seq_len, self.head_num, self.head_dim])
        q = torch.permute(q, [0, 2, 1, 3])
        k = torch.permute(k, [0, 2, 3, 1])
        v = torch.permute(v, [0, 2, 1, 3])
        attn_logits = torch.matmul(q, k) * self.scale
        with torch.cuda.amp.autocast(enabled=False):
            attn_score = torch.softmax(attn_logits, dim=-1, dtype=torch.float32).to(attn_logits.dtype)
        attn_out = torch.matmul(attn_score, v)
        attn_out = torch.permute(attn_out, [0, 2, 1, 3]) # B, head_num, seq_len, head_dim -> B, seq_len, head_num, head_dim
        attn_out = torch.reshape(attn_out, [-1, self.seq_len, self.head_num * self.head_dim])
        out = self.O(attn_out)
        return out

    @torch.jit.unused
    def get_flops_params(self, input_shape: Tuple[int, int]) -> dict:
        MHA_flops_param_dict = {}
        Q_flop_param_dict = linear_profile(self.seq_len, self.d_embed, self.d_embed, bias=self.Q.bias is not None)
        K_flop_param_dict = linear_profile(self.seq_len, self.d_embed, self.d_embed, bias=self.K.bias is not None)
        V_flop_param_dict = linear_profile(self.seq_len, self.d_embed, self.d_embed, bias=self.V.bias is not None)
        MHA_flops_param_dict.update({'Q_linear': Q_flop_param_dict,
                                     'K_linear': K_flop_param_dict,
                                     'V_linear': V_flop_param_dict})
        QK_mul_flops_param_dict = matmul_profile(batch=self.head_num, M=self.seq_len, K=self.head_dim, N=self.seq_len)
        MHA_flops_param_dict.update({'QK_mul': QK_mul_flops_param_dict})
        QK_normalization_flops_param_dict = QK_normal_profile(batch=self.head_num, L=self.seq_len, D=self.seq_len)
        MHA_flops_param_dict.update({'QK_normalization': QK_normalization_flops_param_dict})
        Atten_out_flops_param_dict = matmul_profile(batch=self.head_num, M=self.seq_len, K=self.seq_len, N=self.head_dim)
        MHA_flops_param_dict.update({'Atten_mul_V': Atten_out_flops_param_dict})
        MHA_out_flops_params_dict = linear_profile(self.seq_len, self.d_embed, self.d_embed, bias=self.O.bias is not None)
        MHA_flops_param_dict.update({'MHA_out': MHA_out_flops_params_dict})

        return MHA_flops_param_dict


@MODEL_REGISTRY.register("FeedForward")
class FeedForward(torch.nn.Module):
    def __init__(self, d_embed: int, seq_len: int, ffn_dim: int,
                 bias_1: bool = True, bias_2: bool = True,
                 activate: str = "ReLU"):
        super(FeedForward, self).__init__()
        self.d_embed = d_embed
        self.seq_len = seq_len
        self.lin1 = torch.nn.Linear(d_embed, ffn_dim, bias=bias_1)
        self.lin2 = torch.nn.Linear(ffn_dim, d_embed, bias=bias_2)
        if activate == 'ReLU':
            self.activate = torch.nn.ReLU()
        elif activate == 'LeakyReLU':
            self.activate = torch.nn.LeakyReLU()
        elif activate == 'GELU':
            self.activate = torch.nn.GELU()
        elif activate == 'SiLU':
            self.activate = torch.nn.SiLU()
        else:
            raise RuntimeError("Invalid activation function")

    def forward(self, x):
        x = self.lin1(x)
        x = self.activate(x)
        x = self.lin2(x)
        return x

    @torch.jit.unused
    def get_flops_params(self, input_shape: Tuple[int, int]) -> dict:
        FFN_flops_param_dict = {}
        ffn_dim = self.lin1.out_features
        L0_flop_param_dict = linear_profile(self.seq_len, self.d_embed, ffn_dim, bias=self.lin1.bias is not None)
        FFN_flops_param_dict.update({'Linear_0': L0_flop_param_dict})
        activation_flops_param_dict = activation_profile(self.seq_len, ffn_dim)
        FFN_flops_param_dict.update({'Act': activation_flops_param_dict})
        L1_flop_param_dict = linear_profile(self.seq_len, ffn_dim, self.d_embed, bias=self.lin2.bias is not None)
        FFN_flops_param_dict.update({'Linear_1': L1_flop_param_dict})
        return FFN_flops_param_dict

@MODEL_REGISTRY.register("TransformerLayer")
class TransformerLayer(torch.nn.Module):
    def __init__(
        self,
        d_embed: int,
        seq_len: int,
        mode: str = "pre-norm",
        head_num: int = 4,
        bias_Q: bool = True,
        bias_K: bool = True,
        bias_V: bool = True,
        bias_O: bool = True,
        ffn_dim: int = 256,
        bias_1: bool = True,
        bias_2: bool = True,
        activate: str = "ReLU",
    ):
        super(TransformerLayer, self).__init__()
        self.d_embed = d_embed
        self.seq_len = seq_len
        self.mode = mode
        self.ln_1 = torch.nn.LayerNorm(d_embed)
        self.ln_2 = torch.nn.LayerNorm(d_embed)
        self.MHA = MultiHeadAttention(d_embed=d_embed, seq_len=seq_len, head_num=head_num,
                                      bias_Q=bias_Q, bias_K=bias_K, bias_V=bias_V, bias_O=bias_O)
        self.FFN = FeedForward(d_embed=d_embed, seq_len=seq_len, ffn_dim=ffn_dim,
                               bias_1=bias_1, bias_2=bias_2, activate=activate)

    def forward(self, x):
        if self.mode == 'pre-norm':
            x_skip = self.ln_1(x)
            x_skip = self.MHA(x_skip)
        else:
            x_skip = self.MHA(x)
            x_skip = self.ln_1(x_skip)
        x = x + x_skip
        if self.mode == 'pre-norm':
            x_skip = self.ln_2(x)
            x_skip = self.FFN(x_skip)
        else:
            x_skip = self.FFN(x)
            x_skip = self.ln_2(x_skip)
        x = x + x_skip
        return x

    @torch.jit.unused
    def get_flops_params(self, input_shape: Tuple[int, int]) -> dict:
        TF_flops_param_dict = {}
        Layernom0_flops_param_dict = layer_norm_profile(self.seq_len, self.d_embed)
        MHA_flops_param_dict = self.MHA.get_flops_params(input_shape)
        if self.mode == 'pre-norm':
            TF_flops_param_dict.update({'Layer_norm0': Layernom0_flops_param_dict})
            TF_flops_param_dict.update(MHA_flops_param_dict)
        else:
            TF_flops_param_dict.update(MHA_flops_param_dict)
            TF_flops_param_dict.update({'Layer_norm0': Layernom0_flops_param_dict})
        residual_add_flops = add_profile(self.seq_len, self.d_embed)
        TF_flops_param_dict.update({'Residual_add_0': residual_add_flops})
        Layernom1_flops_param_dict = layer_norm_profile(self.seq_len, self.d_embed)
        FFN_flops_param_dict = self.FFN.get_flops_params(input_shape)
        if self.mode == 'pre-norm':
            TF_flops_param_dict.update({'Layer_norm1': Layernom1_flops_param_dict})
            TF_flops_param_dict.update(FFN_flops_param_dict)
        else:
            TF_flops_param_dict.update(FFN_flops_param_dict)
            TF_flops_param_dict.update({'Layer_norm1': Layernom1_flops_param_dict})
        residual_add_flops = add_profile(self.seq_len, self.d_embed)
        TF_flops_param_dict.update({'Residual_add_1': residual_add_flops})

        return TF_flops_param_dict

    @torch.jit.unused
    def infer_output_shape(self, input_shape: Tuple[int, int]) -> Tuple[int, int]:
        return input_shape


# Backward-compat alias
Transformer = TransformerLayer
