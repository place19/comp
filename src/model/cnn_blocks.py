import torch
from src.utils.profile_utils import conv2d_profile, avgpool2d_profile, activation_profile, linear_profile
from src.model.registry import MODEL_REGISTRY
from typing import Optional, Dict, Any, Tuple

def _to_pair(x):
    if isinstance(x, (list, tuple)):
        return tuple(x)
    return x

@MODEL_REGISTRY.register("ConvBNAct2d")
class ConvBNAct2d(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size=1,
        stride=1,
        padding=0,
        dilation=1,
        groups: int = 1,
        bias: bool = True,
        activation: str = 'None',
        bn_affine: bool = True,
        bn_track_running_stats: bool = True,
    ):
        super(ConvBNAct2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _to_pair(kernel_size)
        self.stride = _to_pair(stride)
        self.padding = _to_pair(padding)
        self.dilation = _to_pair(dilation)
        self.groups = groups
        self.bias = bias
        self.activation = activation
        self.cnn2d = torch.nn.Conv2d(in_channels=in_channels,
                                     out_channels=out_channels,
                                     kernel_size=kernel_size,
                                     stride=stride,
                                     padding=padding,
                                     dilation=dilation,
                                     groups=groups,
                                     bias=bias)
        self.bn = torch.nn.BatchNorm2d(
            out_channels,
            affine=bn_affine,
            track_running_stats=bn_track_running_stats,
        )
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
        x = self.cnn2d(x)
        x = self.bn(x)
        x = self.act(x)
        return x

    @torch.jit.unused
    def infer_output_shape(self, input_shape: Tuple[int, int, int]) -> Tuple[int, int, int]:
        c_in, h_in, w_in = input_shape
        _, out_shape = conv2d_profile(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            input_h=h_in,
            input_w=w_in,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )
        return out_shape

    @torch.jit.unused
    def get_flops_params(self, input_shape: Tuple[int, int, int]) -> dict:
        c_in, h_in, w_in = input_shape
        block_flops_params_layer_dict = {}
        # Profile assumes Conv+BN can be fused for inference, so Conv is treated as having bias
        # and BN itself contributes 0 FLOPs/Params in the profile.
        conv2d_flops_params_dict, (out_channels, H_out, W_out) = conv2d_profile(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            input_h=h_in,
            input_w=w_in,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            bias=True,
        )

        block_flops_params_layer_dict.update({'Conv2D_layer': conv2d_flops_params_dict})
        block_flops_params_layer_dict.update({'BatchNorm2d': {"Mul": 0, "Add": 0, "Param": 0}})
        if self.activation == 'None':
            pass
        else:
            activation_flops_params_dict = activation_profile(batch_elems=out_channels, out_features=H_out*W_out)
            block_flops_params_layer_dict.update({'Act': activation_flops_params_dict})
        return block_flops_params_layer_dict

@MODEL_REGISTRY.register("ConvActBN2d")
class ConvActBN2d(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size=1,
        stride=1,
        padding=0,
        dilation=1,
        groups: int = 1,
        bias: bool = True,
        activation: str = 'None',
        bn_affine: bool = True,
        bn_track_running_stats: bool = True,
    ):
        super(ConvActBN2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _to_pair(kernel_size)
        self.stride = _to_pair(stride)
        self.padding = _to_pair(padding)
        self.dilation = _to_pair(dilation)
        self.groups = groups
        self.bias = bias
        self.activation = activation
        self.cnn2d = torch.nn.Conv2d(in_channels=in_channels,
                                     out_channels=out_channels,
                                     kernel_size=kernel_size,
                                     stride=stride,
                                     padding=padding,
                                     dilation=dilation,
                                     groups=groups,
                                     bias=bias)
        self.bn = torch.nn.BatchNorm2d(
            out_channels,
            affine=bn_affine,
            track_running_stats=bn_track_running_stats,
        )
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
        x = self.cnn2d(x)
        x = self.act(x)
        x = self.bn(x)
        return x

    @torch.jit.unused
    def infer_output_shape(self, input_shape: Tuple[int, int, int]) -> Tuple[int, int, int]:
        c_in, h_in, w_in = input_shape
        _, out_shape = conv2d_profile(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            input_h=h_in,
            input_w=w_in,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )
        return out_shape

    @torch.jit.unused
    def get_flops_params(self, input_shape: Tuple[int, int, int]) -> dict:
        c_in, h_in, w_in = input_shape
        block_flops_params_layer_dict = {}
        # Profile assumes Conv+BN can be fused for inference, so Conv is treated as having bias
        # and BN itself contributes 0 FLOPs/Params in the profile.
        conv2d_flops_params_dict, (out_channels, H_out, W_out) = conv2d_profile(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            input_h=h_in,
            input_w=w_in,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            bias=True,
        )

        block_flops_params_layer_dict.update({'Conv2D_layer': conv2d_flops_params_dict})
        if self.activation == 'None':
            pass
        else:
            activation_flops_params_dict = activation_profile(batch_elems=out_channels, out_features=H_out*W_out)
            block_flops_params_layer_dict.update({'Act': activation_flops_params_dict})
        block_flops_params_layer_dict.update({'BatchNorm2d': {"Mul": 0, "Add": 0, "Param": 0}})
        return block_flops_params_layer_dict

@MODEL_REGISTRY.register("AvgPool2d")
class AvgPool2d(torch.nn.Module):
    def __init__(
        self,
        kernel_size,
        stride=None,
        padding=0,
        ceil_mode: bool = False,
        count_include_pad: bool = True,
    ):
        super().__init__()
        self.kernel_size = _to_pair(kernel_size)
        self.stride = _to_pair(stride) if stride is not None else None
        self.padding = _to_pair(padding)
        self.ceil_mode = ceil_mode
        self.count_include_pad = count_include_pad
        self.pool = torch.nn.AvgPool2d(
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            ceil_mode=ceil_mode,
            count_include_pad=count_include_pad,
        )

    def forward(self, x):
        return self.pool(x)

    @torch.jit.unused
    def infer_output_shape(self, input_shape: Tuple[int, int, int]) -> Tuple[int, int, int]:
        c, h, w = input_shape
        _, out_shape = avgpool2d_profile(
            channels=c,
            input_h=h,
            input_w=w,
            kernel_size=self.kernel_size,
            stride=self.stride if self.stride is not None else self.kernel_size,
            padding=self.padding,
            ceil_mode=self.ceil_mode,
        )
        return out_shape

    @torch.jit.unused
    def get_flops_params(self, input_shape: Tuple[int, int, int]) -> dict:
        c, h, w = input_shape
        flops_dict, _ = avgpool2d_profile(
            channels=c,
            input_h=h,
            input_w=w,
            kernel_size=self.kernel_size,
            stride=self.stride if self.stride is not None else self.kernel_size,
            padding=self.padding,
            ceil_mode=self.ceil_mode,
        )
        return {"AvgPool2d": flops_dict}


@MODEL_REGISTRY.register("ResNetBlock2dV1")
class ResNetBlock2dV1(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        conv1: Optional[Dict[str, Any]] = None,
        conv2: Optional[Dict[str, Any]] = None,
        skip: Optional[Dict[str, Any]] = None,
        activation: str = "ReLU",
    ):
        super(ResNetBlock2dV1, self).__init__()
        conv1 = conv1 or {}
        conv2 = conv2 or {}

        self.conv1 = ConvBNAct2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=conv1.get("kernel_size", 3),
            stride=conv1.get("stride", 1),
            padding=conv1.get("padding", 1),
            dilation=conv1.get("dilation", 1),
            groups=conv1.get("groups", 1),
            bias=conv1.get("bias", True),
            activation=conv1.get("activation", activation),
        )

        self.conv2 = ConvBNAct2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=conv2.get("kernel_size", 3),
            stride=conv2.get("stride", 1),
            padding=conv2.get("padding", 1),
            dilation=conv2.get("dilation", 1),
            groups=conv2.get("groups", 1),
            bias=conv2.get("bias", True),
            activation=conv2.get("activation", "None"),
        )

        stride1 = _to_pair(conv1.get("stride", 1))
        stride_is_one = (stride1 == 1) or (stride1 == (1, 1))
        needs_proj = (in_channels != out_channels) or (not stride_is_one)
        if skip is None and not needs_proj:
            self.skip = torch.nn.Identity()
        else:
            skip = skip or {}
            self.skip = torch.nn.Sequential(
                torch.nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=skip.get("kernel_size", 1),
                    stride=skip.get("stride", conv1.get("stride", 1)),
                    padding=skip.get("padding", 0),
                    dilation=skip.get("dilation", 1),
                    groups=skip.get("groups", 1),
                    bias=skip.get("bias", True),
                ),
                torch.nn.BatchNorm2d(out_channels),
            )

        if activation == "None":
            self.out_act = torch.nn.Identity()
        elif activation == "ReLU":
            self.out_act = torch.nn.ReLU()
        elif activation == "LeakyReLU":
            self.out_act = torch.nn.LeakyReLU()
        elif activation == "SiLU":
            self.out_act = torch.nn.SiLU()
        else:
            raise RuntimeError("Invalid activation function")

    def forward(self, x):
        identity = self.skip(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out = out + identity
        out = self.out_act(out)
        return out

    @torch.jit.unused
    def infer_output_shape(self, input_shape: Tuple[int, int, int]) -> Tuple[int, int, int]:
        c, h, w = input_shape
        c1, h1, w1 = self.conv1.infer_output_shape((c, h, w))
        c2, h2, w2 = self.conv2.infer_output_shape((c1, h1, w1))
        return c2, h2, w2

    @torch.jit.unused
    def get_flops_params(self, input_shape: Tuple[int, int, int]) -> dict:
        c_in, h_in, w_in = input_shape
        flat: dict = {}

        conv1_dict = self.conv1.get_flops_params((c_in, h_in, w_in))
        c1, h1, w1 = self.conv1.infer_output_shape((c_in, h_in, w_in))
        for k, v in conv1_dict.items():
            flat[f"Conv1/{k}"] = v

        conv2_dict = self.conv2.get_flops_params((c1, h1, w1))
        c2, h2, w2 = self.conv2.infer_output_shape((c1, h1, w1))
        for k, v in conv2_dict.items():
            flat[f"Conv2/{k}"] = v

        # Skip projection
        if not isinstance(self.skip, torch.nn.Identity):
            conv = self.skip[0]
            conv_dict, (c_skip, h_skip, w_skip) = conv2d_profile(
                in_channels=conv.in_channels,
                out_channels=conv.out_channels,
                input_h=h_in,
                input_w=w_in,
                kernel_size=_to_pair(conv.kernel_size),
                stride=_to_pair(conv.stride),
                padding=_to_pair(conv.padding),
                dilation=_to_pair(conv.dilation),
                groups=conv.groups,
                bias=conv.bias is not None,
            )
            flat["Skip/Conv2D_layer"] = conv_dict
            flat["Skip/BatchNorm2d"] = {"Mul": 0, "Add": 0, "Param": 2 * c_skip}

        # Residual add + output activation
        out_elems = c2 * h2 * w2
        flat["ResidualAdd"] = {"Mul": 0, "Add": out_elems, "Param": 0}
        if not isinstance(self.out_act, torch.nn.Identity):
            flat["OutAct"] = activation_profile(batch_elems=c2, out_features=h2 * w2)

        return flat

@MODEL_REGISTRY.register("ResNetBlock2dV2")
class ResNetBlock2dV2(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        conv1: Optional[Dict[str, Any]] = None,
        conv2: Optional[Dict[str, Any]] = None,
        skip: Optional[Dict[str, Any]] = None
    ):
        super(ResNetBlock2dV2, self).__init__()
        conv1 = conv1 or {}
        conv2 = conv2 or {}

        self.conv1 = ConvActBN2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=conv1.get("kernel_size", 3),
            stride=conv1.get("stride", 1),
            padding=conv1.get("padding", 1),
            dilation=conv1.get("dilation", 1),
            groups=conv1.get("groups", 1),
            bias=conv1.get("bias", True),
            activation=conv1.get("activation", "None"),
        )

        self.conv2 = ConvActBN2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=conv2.get("kernel_size", 3),
            stride=conv2.get("stride", 1),
            padding=conv2.get("padding", 1),
            dilation=conv2.get("dilation", 1),
            groups=conv2.get("groups", 1),
            bias=conv2.get("bias", True),
            activation=conv2.get("activation", "None"),
        )

        stride1 = _to_pair(conv1.get("stride", 1))
        stride_is_one = (stride1 == 1) or (stride1 == (1, 1))
        needs_proj = (in_channels != out_channels) or (not stride_is_one)
        if skip is None and not needs_proj:
            self.skip = torch.nn.Identity()
        else:
            skip = skip or {}
            self.skip = torch.nn.Sequential(
                torch.nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=skip.get("kernel_size", 1),
                    stride=skip.get("stride", conv1.get("stride", 1)),
                    padding=skip.get("padding", 0),
                    dilation=skip.get("dilation", 1),
                    groups=skip.get("groups", 1),
                    bias=skip.get("bias", True),
                ),
                torch.nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        identity = self.skip(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out = out + identity
        return out

    @torch.jit.unused
    def infer_output_shape(self, input_shape: Tuple[int, int, int]) -> Tuple[int, int, int]:
        c, h, w = input_shape
        c1, h1, w1 = self.conv1.infer_output_shape((c, h, w))
        c2, h2, w2 = self.conv2.infer_output_shape((c1, h1, w1))
        return c2, h2, w2

    @torch.jit.unused
    def get_flops_params(self, input_shape: Tuple[int, int, int]) -> dict:
        c_in, h_in, w_in = input_shape
        flat: dict = {}

        conv1_dict = self.conv1.get_flops_params((c_in, h_in, w_in))
        c1, h1, w1 = self.conv1.infer_output_shape((c_in, h_in, w_in))
        for k, v in conv1_dict.items():
            flat[f"Conv1/{k}"] = v

        conv2_dict = self.conv2.get_flops_params((c1, h1, w1))
        c2, h2, w2 = self.conv2.infer_output_shape((c1, h1, w1))
        for k, v in conv2_dict.items():
            flat[f"Conv2/{k}"] = v

        # Skip projection
        if not isinstance(self.skip, torch.nn.Identity):
            conv = self.skip[0]
            conv_dict, (c_skip, h_skip, w_skip) = conv2d_profile(
                in_channels=conv.in_channels,
                out_channels=conv.out_channels,
                input_h=h_in,
                input_w=w_in,
                kernel_size=_to_pair(conv.kernel_size),
                stride=_to_pair(conv.stride),
                padding=_to_pair(conv.padding),
                dilation=_to_pair(conv.dilation),
                groups=conv.groups,
                bias=conv.bias is not None,
            )
            flat["Skip/Conv2D_layer"] = conv_dict
            flat["Skip/BatchNorm2d"] = {"Mul": 0, "Add": 0, "Param": 2 * c_skip}

        # Residual add + output activation
        out_elems = c2 * h2 * w2
        flat["ResidualAdd"] = {"Mul": 0, "Add": out_elems, "Param": 0}

        return flat

@MODEL_REGISTRY.register("DepthwiseSeparableConv2d")
class DepthwiseSeparableConv2d(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size=3,
        stride=1,
        padding=1,
        dilation=1,
        depth_multiplier: int = 1,
        bias: bool = True,
        activation_dw: str = "ReLU",
        activation_pw: str = "ReLU",
        bn_affine: bool = True,
        bn_track_running_stats: bool = True,
    ):
        super().__init__()
        if int(depth_multiplier) < 1:
            raise ValueError("depth_multiplier must be >= 1")

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.depth_multiplier = int(depth_multiplier)

        self.kernel_size = _to_pair(kernel_size)
        self.stride = _to_pair(stride)
        self.padding = _to_pair(padding)
        self.dilation = _to_pair(dilation)

        dw_out_channels = self.in_channels * self.depth_multiplier

        self.dw = torch.nn.Conv2d(
            in_channels=self.in_channels,
            out_channels=dw_out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=self.in_channels,
            bias=bias,
        )
        self.dw_bn = torch.nn.BatchNorm2d(
            dw_out_channels,
            affine=bn_affine,
            track_running_stats=bn_track_running_stats,
        )

        self.pw = torch.nn.Conv2d(
            in_channels=dw_out_channels,
            out_channels=self.out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            dilation=1,
            groups=1,
            bias=bias,
        )
        self.pw_bn = torch.nn.BatchNorm2d(
            self.out_channels,
            affine=bn_affine,
            track_running_stats=bn_track_running_stats,
        )

        self.activation_dw = str(activation_dw)
        self.activation_pw = str(activation_pw)
        self.dw_act = self._build_activation(self.activation_dw)
        self.pw_act = self._build_activation(self.activation_pw)

    @staticmethod
    def _build_activation(name: str) -> torch.nn.Module:
        if name == "None":
            return torch.nn.Identity()
        if name == "ReLU":
            return torch.nn.ReLU()
        if name == "LeakyReLU":
            return torch.nn.LeakyReLU()
        if name == "SiLU":
            return torch.nn.SiLU()
        raise RuntimeError("Invalid activation function")

    def forward(self, x):
        x = self.dw(x)
        x = self.dw_bn(x)
        x = self.dw_act(x)
        x = self.pw(x)
        x = self.pw_bn(x)
        x = self.pw_act(x)
        return x

    @torch.jit.unused
    def infer_output_shape(self, input_shape: Tuple[int, int, int]) -> Tuple[int, int, int]:
        c_in, h_in, w_in = input_shape
        dw_out_channels = self.in_channels * self.depth_multiplier
        _, (c_dw, h_dw, w_dw) = conv2d_profile(
            in_channels=self.in_channels,
            out_channels=dw_out_channels,
            input_h=h_in,
            input_w=w_in,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.in_channels,
        )
        _, out_shape = conv2d_profile(
            in_channels=c_dw,
            out_channels=self.out_channels,
            input_h=h_dw,
            input_w=w_dw,
            kernel_size=(1, 1),
            stride=(1, 1),
            padding=(0, 0),
            dilation=(1, 1),
            groups=1,
        )
        return out_shape

    @torch.jit.unused
    def get_flops_params(self, input_shape: Tuple[int, int, int]) -> dict:
        _, h_in, w_in = input_shape
        flat: dict = {}
        dw_out_channels = self.in_channels * self.depth_multiplier

        # Profile assumes Conv+BN can be fused for inference, so Conv is treated as having bias
        # and BN itself contributes 0 FLOPs/Params in the profile.
        dw_dict, (c_dw, h_dw, w_dw) = conv2d_profile(
            in_channels=self.in_channels,
            out_channels=dw_out_channels,
            input_h=h_in,
            input_w=w_in,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.in_channels,
            bias=True,
        )
        flat["Depthwise/Conv2D_layer"] = dw_dict
        flat["Depthwise/BatchNorm2d"] = {"Mul": 0, "Add": 0, "Param": 0}
        if not isinstance(self.dw_act, torch.nn.Identity):
            flat["Depthwise/Act"] = activation_profile(batch_elems=c_dw, out_features=h_dw * w_dw)

        pw_dict, (c_pw, h_pw, w_pw) = conv2d_profile(
            in_channels=c_dw,
            out_channels=self.out_channels,
            input_h=h_dw,
            input_w=w_dw,
            kernel_size=(1, 1),
            stride=(1, 1),
            padding=(0, 0),
            dilation=(1, 1),
            groups=1,
            bias=True,
        )
        flat["Pointwise/Conv2D_layer"] = pw_dict
        flat["Pointwise/BatchNorm2d"] = {"Mul": 0, "Add": 0, "Param": 0}
        if not isinstance(self.pw_act, torch.nn.Identity):
            flat["Pointwise/Act"] = activation_profile(batch_elems=c_pw, out_features=h_pw * w_pw)

        return flat



# Backward-compat aliases
CNN_BN_Act_block = ConvBNAct2d
