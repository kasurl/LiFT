"""Validate released/generated condition JSON files against the test targets."""

import argparse
import json
from pathlib import Path

import pandas as pd
from rdkit import Chem


def load_expected_targets(csv_path: Path) -> set[str]:
    frame = pd.read_csv(csv_path)
    return {
        Path(path).stem.replace("_", "-")
        for path in frame["pocket_path"].astype(str)
    }


def extract_generated(record) -> list[str]:
    if not isinstance(record, dict):
        return []
    values = record.get(
        "generated",
        record.get("generated_smiles_list", record.get("generated_smiles", [])),
    )
    if isinstance(values, str):
        values = [values]
    if values is None:
        return []
    return [value.strip() for value in values if isinstance(value, str) and value.strip()]


def is_valid_smiles(smiles: str) -> bool:
    return Chem.MolFromSmiles(smiles) is not None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-dir", type=Path, default=Path("./stage1"))
    parser.add_argument("--csv", type=Path, default=Path("test_smiles.csv"))
    args = parser.parse_args()

    expected = load_expected_targets(args.csv)
    json_files = sorted(args.json_dir.glob("*.json"))
    if not json_files:
        raise SystemExit(f"No JSON files found in {args.json_dir}")

    had_error = False
    for path in json_files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            print(f"[FAIL] {path.name}: {error}")
            had_error = True
            continue

        if not isinstance(payload, dict):
            print(f"[FAIL] {path.name}: top-level JSON must be an object")
            had_error = True
            continue

        present = set(payload)
        missing = expected - present
        extra = present - expected
        failed_targets = []
        invalid_candidates = 0
        total_candidates = 0

        for target in expected & present:
            generated = extract_generated(payload[target])
            total_candidates += len(generated)
            valid = [smiles for smiles in generated if is_valid_smiles(smiles)]
            invalid_candidates += len(generated) - len(valid)
            if not valid:
                failed_targets.append(target)

        ok = not missing and not failed_targets and invalid_candidates == 0
        tag = "OK" if ok else "FAIL"
        print(
            f"[{tag}] {path.name}: "
            f"{len(expected & present)}/{len(expected)} targets, "
            f"{total_candidates} candidates, "
            f"{invalid_candidates} invalid SMILES"
        )
        if missing:
            print("  Missing:", ", ".join(sorted(missing)))
        if failed_targets:
            print("  No valid candidate:", ", ".join(sorted(failed_targets)))
        if extra:
            print(f"  Extra targets not in CSV: {len(extra)}")
        if not ok:
            had_error = True

    if had_error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
