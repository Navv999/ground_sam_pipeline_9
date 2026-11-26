from __future__ import annotations

import argparse

import torch

from src.config_parser import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    requested_device = config.models.device

    print(f"PyTorch version: {torch.__version__}")
    print(f"Requested device: {requested_device}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "The configuration requests CUDA, but PyTorch cannot access a GPU."
        )

    if torch.cuda.is_available():
        device_index = torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(device_index)

        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU index: {device_index}")
        print(f"GPU name: {device_name}")

        tensor = torch.rand((1024, 1024), device=requested_device)
        result = tensor @ tensor
        torch.cuda.synchronize()

        print(f"GPU tensor test passed: {result.shape}")
        print(
            "Allocated GPU memory: "
            f"{torch.cuda.memory_allocated() / (1024 * 1024):.1f} MB"
        )
    else:
        tensor = torch.rand((1024, 1024))
        result = tensor @ tensor
        print(f"CPU tensor test passed: {result.shape}")


if __name__ == "__main__":
    main()