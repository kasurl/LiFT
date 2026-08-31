"""Validate that a LiFT checkpoint contains the configured conditioning modules."""

import argparse
from pathlib import Path
from typing import Any

import torch


def get_value(container: Any, key: str, default: Any = None) -> Any:
    if isinstance(container, dict):
        return container.get(key, default)
    return getattr(container, key, default)


def find_checkpoint(path: Path) -> Path:
    if path.is_file():
        return path
    checkpoints = sorted(path.rglob("*.ckpt"), key=lambda item: item.stat().st_mtime)
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint found under {path}")
    return checkpoints[-1]


def validate_checkpoint(checkpoint_path: Path) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", {})
    hparams = checkpoint.get("hyper_parameters", {})
    predictor = get_value(hparams, "predictor_params", {})
    train = get_value(hparams, "train_params", {})

    adaln_keys = [key for key in state_dict if "adaln" in key.lower()]
    if not adaln_keys:
        raise ValueError("Checkpoint does not contain AdaLN parameters")

    projector_keys = [
        key for key in adaln_keys if "projector" in key and key.endswith("weight")
    ]
    nonzero_projectors = [
        key for key in projector_keys if torch.count_nonzero(state_dict[key]).item() > 0
    ]
    gvp_keys = [
        key for key in state_dict if "net.layers" in key or "net.node_in" in key
    ]

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"Global step: {checkpoint.get('global_step', 'unknown')}")
    print(f"AdaLN tensors: {len(adaln_keys)}")
    print(f"Nonzero AdaLN projectors: {len(nonzero_projectors)}/{len(projector_keys)}")
    print(f"GVP tensors: {len(gvp_keys)}")
    print(f"use_smiles_adaln: {get_value(predictor, 'use_smiles_adaln')}")
    print(f"smiles_dim: {get_value(predictor, 'smiles_dim')}")
    print(f"smiles_embeddings_path: {get_value(train, 'smiles_embeddings_path')}")

    if get_value(predictor, "use_smiles_adaln") is not True:
        raise ValueError("Checkpoint configuration does not enable SMILES AdaLN")
    if not gvp_keys:
        raise ValueError("Checkpoint does not contain the GVP backbone")
    if not projector_keys:
        raise ValueError("Checkpoint does not contain AdaLN projector weights")
    if not nonzero_projectors:
        raise ValueError("All AdaLN projector weights are zero")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "path",
        type=Path,
        nargs="?",
        default=Path("./runs"),
        help="Checkpoint file or directory containing checkpoints",
    )
    args = parser.parse_args()
    validate_checkpoint(find_checkpoint(args.path))


if __name__ == "__main__":
    main()
