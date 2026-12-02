"""Check whether 4-bit weights run on this GPU. No training step."""

import sys

import torch
import bitsandbytes as bnb


def main() -> None:
    print("bitsandbytes", bnb.__version__)
    layer = bnb.nn.Linear4bit(32, 32, bias=False)
    layer.cuda()
    values = torch.randn(2, 32, dtype=torch.float16, device="cuda")
    result = layer(values)
    print("4bit output", tuple(result.shape))
    print("4bit device", result.device.type)


if __name__ == "__main__":
    sys.exit(main())
