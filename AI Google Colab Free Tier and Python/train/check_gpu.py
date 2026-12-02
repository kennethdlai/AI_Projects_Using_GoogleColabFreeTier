"""Print the torch build and confirm one tensor lands on the GPU."""

import platform
import sys

import torch


def main() -> None:
    print("os", platform.platform())
    print("python", platform.python_version())
    print("torch", torch.__version__)
    print("cuda available", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise SystemExit("cuda is not available")
    print("gpu", torch.cuda.get_device_name(0))
    major, minor = torch.cuda.get_device_capability(0)
    print("capability", f"{major}.{minor}")
    print("gpu bytes", torch.cuda.get_device_properties(0).total_memory)
    value = torch.zeros(1, device="cuda")
    print("tensor device", value.device.type)
    if value.device.type != "cuda":
        raise SystemExit("tensor did not land on cuda")


if __name__ == "__main__":
    sys.exit(main())
