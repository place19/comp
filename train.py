import argparse
from omegaconf import OmegaConf

from src.engine.trainer import train

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, required=True)
parser.add_argument("--set", nargs="*", default=[],
                    help="Override config: key=value in dotted format")
args = parser.parse_args()

# OmegaConf Resolve
OmegaConf.register_new_resolver("mul", lambda a, b: int(a) * int(b), replace=True)
cfg = OmegaConf.load(args.config)
if args.set:
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.set))
cfg = OmegaConf.to_container(cfg, resolve=True)

# Run training (builds model/optimizer/scheduler/loss/metrics internally)
train(cfg=cfg)
