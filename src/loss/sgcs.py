import torch


class SGCS_score(torch.nn.Module):
    def __init__(self, max_SB=19, max_port=32):
        super().__init__()
        self.max_SB = max_SB
        self.max_port = max_port

    def forward(self, Y_pred, Y, SB_mask, port_mask, reduction: str = "mean"):
        Y_pred = Y_pred.float()
        Y = Y.float()
        mask = torch.reshape(SB_mask, [-1, self.max_SB, 1, 1]) * torch.reshape(
            port_mask, [-1, 1, self.max_port, 1]
        )
        masked_Y = Y * mask
        masked_Y_pred = Y_pred * mask

        orig_real = masked_Y[:, :, :, 0]  # (batch, SB, port, real/imag)
        orig_imag = masked_Y[:, :, :, 1]
        esti_real = masked_Y_pred[:, :, :, 0]
        esti_imag = masked_Y_pred[:, :, :, 1]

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

        valid_sgcs = sgcs.masked_fill(~SB_mask, torch.nan)
        if reduction == "none":
            return valid_sgcs
        if reduction == "mean":
            return torch.nanmean(valid_sgcs)
        raise ValueError(f"Invalid reduction: {reduction}")


class GCS_score(torch.nn.Module):
    def __init__(self, max_SB=19, max_port=32):
        super().__init__()
        self.max_SB = max_SB
        self.max_port = max_port

    def forward(self, Y_pred, Y, SB_mask, port_mask, reduction: str = "mean"):
        Y_pred = Y_pred.float()
        Y = Y.float()
        mask = torch.reshape(SB_mask, [-1, self.max_SB, 1, 1]) * torch.reshape(
            port_mask, [-1, 1, self.max_port, 1]
        )
        masked_Y = Y * mask
        masked_Y_pred = Y_pred * mask

        orig_real = masked_Y[:, :, :, 0]
        orig_imag = masked_Y[:, :, :, 1]
        esti_real = masked_Y_pred[:, :, :, 0]
        esti_imag = masked_Y_pred[:, :, :, 1]

        inner_real = orig_real * esti_real + orig_imag * esti_imag
        inner_imag = orig_real * esti_imag - orig_imag * esti_real

        inner_prod_real = torch.sum(inner_real, dim=2)
        inner_prod_imag = torch.sum(inner_imag, dim=2)
        inner_prod = torch.sqrt(inner_prod_real**2 + inner_prod_imag**2 + 1e-5)

        orig_norm = torch.sqrt(torch.sum(orig_real**2 + orig_imag**2, dim=2) + 1e-5)
        esti_norm = torch.sqrt(torch.sum(esti_real**2 + esti_imag**2, dim=2) + 1e-5)
        div_min = torch.clamp(orig_norm * esti_norm, min=1e-5)

        gcs = inner_prod / div_min
        gcs = torch.clamp(gcs, max=1)

        valid_gcs = gcs.masked_fill(~SB_mask, torch.nan)
        if reduction == "none":
            return valid_gcs
        if reduction == "mean":
            return torch.nanmean(valid_gcs)
        raise ValueError(f"Invalid reduction: {reduction}")

