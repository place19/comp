import torch
from src.model.registry import MODEL_REGISTRY, build

# Populate registry via side-effect imports (encoders/decoders/blocks register themselves).
from src.model import encoder as _encoder  # noqa: F401
from src.model import decoder as _decoder  # noqa: F401
from src.model import cnn_blocks as _cnn_blocks  # noqa: F401
from src.model import transformer_block as _transformer_block  # noqa: F401
from src.model import blocks as _blocks  # noqa: F401

@MODEL_REGISTRY.register("CSI_Autoencoder")
class CSI_Autoencoder(torch.nn.Module):
    def __init__(self, cfg: dict):
        super(CSI_Autoencoder, self).__init__()
        encoder_cfg_root = cfg['model']['encoder']
        encoder_cfg = encoder_cfg_root.get("config", encoder_cfg_root)
        encoder_name = encoder_cfg.get("name")
        if not encoder_name:
            # legacy fallback
            encoder_type = encoder_cfg.get("type", "TF")
            encoder_name = "TransformerEncoder" if encoder_type == "TF" else "CNNEncoder"
        self.encoder = build(encoder_name, extra_kwargs={"cfg": cfg})

        self.quantization_layer = Scalar_quantization_layer()

        decoder_cfg_root = cfg['model']['decoder']
        decoder_cfg = decoder_cfg_root.get("config", decoder_cfg_root)
        decoder_name = decoder_cfg.get("name", "TransformerDecoder")
        self.decoder = build(decoder_name, extra_kwargs={"cfg": cfg})

    def forward(self, x, return_dict: bool = False):
        z_pre_q = self.encoder(x)
        z = self.quantization_layer(z_pre_q)
        y = self.decoder(z)
        if return_dict:
            return {
                "output": y,
                "latent": z,
                "latent_pre_q": z_pre_q,
            }
        return y

    @torch.jit.unused
    def get_flops_params(self, cfg: dict):
        Model_flops_param_dict = {}
        encoder_flops_param_dict = self.encoder.get_flops_params(cfg=cfg)
        Model_flops_param_dict.update({'Encoder': encoder_flops_param_dict})
        decoder_flops_param_dict = self.decoder.get_flops_params(cfg=cfg)
        Model_flops_param_dict.update({'Decoder': decoder_flops_param_dict})
        return Model_flops_param_dict

class Scalar_quantization_layer(torch.nn.Module):
    def __init__(self):
        super(Scalar_quantization_layer, self).__init__()

    def forward(self, x):
        x = torch.clamp(x, min=-1.0, max=1.0)
        x_q = (torch.round((x + 1) * 3 / 2)) / 3 * 2 - 1
        return x + (x_q - x).detach()
