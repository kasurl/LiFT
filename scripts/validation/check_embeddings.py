"""Validate LiFT test embedding dictionaries."""

import argparse
from pathlib import Path

import torch


FILENAMES = {
    "GT": "smiles_features_test_GT.pt",
    "LiFT": "smiles_features_test_LLM.pt",
    "Zero": "smiles_features_test_Zero.pt",
}


def load_embeddings(path: Path) -> dict:
    data = torch.load(path, map_location="cpu")
    if not isinstance(data, dict) or not data:
        raise ValueError(f"Expected a non-empty embedding dictionary: {path}")
    return data


def validate_directory(directory: Path, expected_count: int | None = None) -> None:
    dictionaries = {name: load_embeddings(directory / filename) for name, filename in FILENAMES.items()}
    key_sets = {name: set(data) for name, data in dictionaries.items()}
    if len({frozenset(keys) for keys in key_sets.values()}) != 1:
        raise ValueError("GT, LiFT, and Zero embedding keys do not match")

    target_count = len(next(iter(key_sets.values())))
    if expected_count is not None and target_count != expected_count:
        raise ValueError(f"Expected {expected_count} targets, found {target_count}")

    dimensions = set()
    for name, data in dictionaries.items():
        zero_count = 0
        for target, vector in data.items():
            if not torch.is_tensor(vector) or vector.ndim != 1:
                raise ValueError(f"Invalid vector for {target} in {name}")
            dimensions.add(vector.shape[0])
            zero_count += int(torch.count_nonzero(vector).item() == 0)
        print(f"{name}: targets={len(data)}, zero_vectors={zero_count}")

    if len(dimensions) != 1:
        raise ValueError(f"Inconsistent embedding dimensions: {sorted(dimensions)}")
    if any(torch.count_nonzero(vector).item() for vector in dictionaries["Zero"].values()):
        raise ValueError("Zero-control dictionary contains nonzero vectors")
    print(f"Embedding dimension: {dimensions.pop()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "directory",
        type=Path,
        nargs="?",
        default=Path("./artifacts/embeddings/balanced-noref"),
    )
    parser.add_argument("--expected-count", type=int)
    args = parser.parse_args()
    validate_directory(args.directory, args.expected_count)


if __name__ == "__main__":
    main()
