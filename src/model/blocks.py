import torch
from src.utils.profile_utils import activation_profile, linear_profile
from src.model.registry import MODEL_REGISTRY
from typing import Optional, Dict, Any, Tuple


@MODEL_REGISTRY.register("Linear_Act")
class Linear_Act(torch.nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        bias: bool = True,
        activation: str = 'None',
    ):
        super(Linear_Act, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.bias = bias
        self.activation = activation
        self.lin = torch.nn.Linear(in_dim, out_dim, bias=bias)

        if activation == 'None':
            self.act = torch.nn.Identity()
        elif activation == 'ReLU':
            self.act = torch.nn.ReLU()
        elif activation == 'LeakyReLU':
            self.act = torch.nn.LeakyReLU()
        elif activation == 'SiLU':
            self.act = torch.nn.SiLU()
        else:
            raise RuntimeError("Invalid activation function")
        

    def forward(self, x):
        x = self.lin(x)
        x = self.act(x)
        return x

    @torch.jit.unused
    def get_flops_params(self, input_shape: Tuple[int]) -> dict:
        block_flops_params_dict = {}
        lin_flops_param_dict = linear_profile(batch_elems=1, in_features=self.in_dim, out_features=self.out_dim, bias=self.bias)
        block_flops_params_dict.update({'Linear': lin_flops_param_dict})
        if self.activation == 'None':
            pass
        else:
            activation_flops_params_dict = activation_profile(batch_elems=1, out_features=self.out_dim)
            block_flops_params_dict.update({'Act': activation_flops_params_dict})
        return block_flops_params_dict

    @torch.jit.unused
    def infer_output_shape(self, input_shape: Tuple[int]) -> Tuple[int]:
        return (self.out_dim,)


@MODEL_REGISTRY.register("Reshape")
class Reshape(torch.nn.Module):
    def __init__(
        self,
        in_shape: Optional[Any] = None,
        out_shape: Optional[Any] = None,
    ):
        super(Reshape, self).__init__()
        if out_shape is None:
            raise ValueError("Reshape requires out_shape")

        def _to_tuple(x) -> Tuple[int, ...]:
            if x is None:
                return tuple()
            if isinstance(x, int):
                return (x,)
            if isinstance(x, (list, tuple)):
                return tuple(int(v) for v in x)
            raise TypeError(f"Invalid shape type: {type(x)}")

        self.in_shape = _to_tuple(in_shape) if in_shape is not None else None
        self.out_shape = _to_tuple(out_shape)

        if sum(1 for d in self.out_shape if d == -1) > 1:
            raise ValueError("Reshape out_shape can include at most one -1 (excluding batch)")

    def forward(self, x):
        # Keep batch dim, reshape remaining dims according to out_shape.
        x = x.reshape((x.shape[0],) + self.out_shape)
        return x

    @torch.jit.unused
    def infer_output_shape(self, input_shape: Tuple[int, ...]) -> Tuple[int, ...]:
        if self.in_shape is not None and tuple(input_shape) != self.in_shape:
            raise ValueError(f"Reshape expected input_shape={self.in_shape}, got {tuple(input_shape)}")

        in_elems = 1
        for d in input_shape:
            in_elems *= int(d)

        out = []
        unknown_idx = None
        known_elems = 1
        for i, d in enumerate(self.out_shape):
            d = int(d)
            if d == -1:
                if unknown_idx is not None:
                    raise ValueError("Reshape out_shape can include at most one -1")
                unknown_idx = i
                out.append(-1)
            else:
                if d <= 0:
                    raise ValueError(f"Reshape out_shape must be positive or -1, got {d}")
                out.append(d)
                known_elems *= d

        if unknown_idx is not None:
            if known_elems == 0 or in_elems % known_elems != 0:
                raise ValueError(f"Reshape cannot infer -1: in_elems={in_elems}, known_elems={known_elems}")
            out[unknown_idx] = in_elems // known_elems

        out_shape = tuple(int(d) for d in out)
        out_elems = 1
        for d in out_shape:
            out_elems *= d
        if out_elems != in_elems:
            raise ValueError(f"Reshape element mismatch: in={in_elems}, out={out_elems}, out_shape={out_shape}")

        return out_shape

    @torch.jit.unused
    def get_flops_params(self, input_shape: Tuple[int, ...]) -> dict:
        return {'Reshape': {'Mul': 0, 'Add': 0, 'Param': 0}}

@MODEL_REGISTRY.register("Seq_Linear_Act")
class Seq_Linear_Act(torch.nn.Module):
    def __init__(
        self,
        seq_length: int,
        in_dim: int,
        out_dim: int,
        bias: bool = True,
        activation: str = 'None',
    ):
        super(Seq_Linear_Act, self).__init__()
        self.seq_length = seq_length
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.bias = bias
        self.activation = activation
        self.lin = torch.nn.Linear(in_dim, out_dim, bias=bias)

        if activation == 'None':
            self.act = torch.nn.Identity()
        elif activation == 'ReLU':
            self.act = torch.nn.ReLU()
        elif activation == 'LeakyReLU':
            self.act = torch.nn.LeakyReLU()
        elif activation == 'SiLU':
            self.act = torch.nn.SiLU()
        else:
            raise RuntimeError("Invalid activation function")
        

    def forward(self, x):
        x = self.lin(x)
        x = self.act(x)
        return x

    @torch.jit.unused
    def get_flops_params(self, input_shape: Tuple[int, int]) -> dict:
        block_flops_params_dict = {}
        lin_flops_param_dict = linear_profile(batch_elems=self.seq_length, in_features=self.in_dim, out_features=self.out_dim, bias=self.bias)
        block_flops_params_dict.update({'Linear': lin_flops_param_dict})
        if self.activation == 'None':
            pass
        else:
            activation_flops_params_dict = activation_profile(batch_elems=self.seq_length, out_features=self.out_dim)
            block_flops_params_dict.update({'Act': activation_flops_params_dict})
        return block_flops_params_dict

    @torch.jit.unused
    def infer_output_shape(self, input_shape: Tuple[int, int]) -> Tuple[int, int]:
        return (self.seq_length, self.out_dim)