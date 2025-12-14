
### Calculate Layers Profiles (Mul/Add/Param) ###
def linear_profile(batch_elems: int, in_features: int, out_features: int, bias: bool) -> dict:
    muls = batch_elems * in_features * out_features
    adds = batch_elems * out_features * (in_features - 1)
    if bias:
        adds += batch_elems * out_features
        params = in_features * out_features + out_features
    else:
        params = in_features * out_features
    return {'Mul': muls, 'Add': adds, 'Param': params}


def add_layer_profile(batch_elems: int, out_features: int) -> dict:
    params = batch_elems * out_features
    adds = batch_elems * out_features
    return {'Mul': 0, 'Add': adds, 'Param': params}


def layer_norm_profile(sequence_length: int, out_features: int) -> dict:
    params = 2 * out_features
    muls_mean_per_seq = 1
    adds_mean_per_seq = out_features - 1
    muls_var_per_seq = out_features + 2
    adds_var_per_seq = out_features
    muls_denom_per_seq = muls_var_per_seq + 1
    adds_denom_per_seq = adds_var_per_seq + 1
    muls_coeff_per_seq = muls_mean_per_seq + muls_denom_per_seq
    adds_coeff_per_seq = adds_mean_per_seq + adds_denom_per_seq
    muls_coeff = sequence_length * muls_coeff_per_seq
    adds_coeff = sequence_length * adds_coeff_per_seq

    muls_element_standardzation = sequence_length * out_features
    adds_element_standardzation = sequence_length * out_features

    muls_affine = sequence_length * out_features
    adds_affine = sequence_length * out_features
    muls = muls_coeff + muls_element_standardzation + muls_affine
    adds = adds_coeff + adds_element_standardzation + adds_affine
    return {'Mul': muls, 'Add': adds, 'Param': params}


def conv2d_profile(
    in_channels: int,
    out_channels: int,
    input_h: int,
    input_w: int,
    kernel_size,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
    bias=True,
    batch_size: int = 1,
):
    """
    Returns (profile_dict, (C_out, H_out, W_out)).
    """
    def _to_pair(x):
        if isinstance(x, tuple):
            return x
        return (x, x)

    kH, kW = _to_pair(kernel_size)
    sH, sW = _to_pair(stride)
    pH, pW = _to_pair(padding)
    dH, dW = _to_pair(dilation)

    H_out = ((input_h + 2 * pH - dH * (kH - 1) - 1) // sH) + 1
    W_out = ((input_w + 2 * pW - dW * (kW - 1) - 1) // sW) + 1

    cin_per_group = in_channels // groups

    weight_params = out_channels * cin_per_group * kH * kW
    bias_params = out_channels if bias else 0
    params = weight_params + bias_params

    kernel_elems = cin_per_group * kH * kW
    mul_per_out = kernel_elems
    add_per_out = (kernel_elems - 1) + (1 if bias else 0)

    num_out_elems = batch_size * out_channels * H_out * W_out
    total_mul = num_out_elems * mul_per_out
    total_add = num_out_elems * add_per_out

    return {
        "Mul": total_mul,
        "Add": total_add,
        "Param": params,
    }, (out_channels, H_out, W_out)


def avgpool2d_profile(
    channels: int,
    input_h: int,
    input_w: int,
    kernel_size,
    stride=None,
    padding=0,
    batch_size: int = 1,
    ceil_mode: bool = False,
) -> (dict, tuple):
    """
    Returns (profile_dict, (C_out, H_out, W_out)).
    Params are always 0.
    """
    import math

    def _to_pair(x):
        if isinstance(x, tuple):
            return x
        return (x, x)

    kH, kW = _to_pair(kernel_size)
    if stride is None:
        stride = kernel_size
    sH, sW = _to_pair(stride)
    pH, pW = _to_pair(padding)

    if ceil_mode:
        H_out = math.floor((input_h + 2 * pH - kH + sH - 1) / sH) + 1
        W_out = math.floor((input_w + 2 * pW - kW + sW - 1) / sW) + 1
    else:
        H_out = ((input_h + 2 * pH - kH) // sH) + 1
        W_out = ((input_w + 2 * pW - kW) // sW) + 1

    kernel_elems = kH * kW
    mul_per_out = 1
    add_per_out = max(kernel_elems - 1, 0)
    num_out_elems = batch_size * channels * H_out * W_out

    total_mul = num_out_elems * mul_per_out
    total_add = num_out_elems * add_per_out
    return {"Mul": total_mul, "Add": total_add, "Param": 0}, (channels, H_out, W_out)


### Calculate Profiles (Mul/Add only) ###
def matmul_profile(batch: int, M: int, K: int, N: int) -> dict:
    muls = batch * M * N * K
    adds = batch * M * N * (K - 1)
    return {'Mul': muls, 'Add': adds, 'Param': 0}


def QK_normal_profile(batch: int, L: int, D: int) -> dict:
    muls = batch * D * L
    return {'Mul': muls, 'Add': 0, 'Param': 0}


def add_profile(batch_elems: int, out_features: int) -> dict:
    adds = batch_elems * out_features
    return {'Mul': 0, 'Add': adds, 'Param': 0}


def activation_profile(batch_elems: int, out_features: int) -> dict:
    muls = batch_elems * out_features
    return {'Mul': muls, 'Add': 0, 'Param': 0}

