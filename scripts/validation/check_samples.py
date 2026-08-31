"""Validate the directory layout used by LiFT/DrugFlow sample evaluation.

Each target directory should contain pairs named ``N_ligand.sdf`` and
``N_pocket.pdb``. Indices do not need to be contiguous, which makes interrupted
or sharded sampling safe to inspect before publishing an archive.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rdkit import Chem


def validate(root: Path) -> dict:
    targets = 0
    ligand_files = 0
    valid_ligands = 0
    missing_pockets: list[str] = []
    invalid_ligands: list[str] = []
    empty_targets: list[str] = []

    for target in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        targets += 1
        ligands = sorted(target.glob("*_ligand.sdf"))
        if not ligands:
            empty_targets.append(target.name)
            continue
        for ligand in ligands:
            ligand_files += 1
            prefix = ligand.name.split("_", 1)[0]
            pocket = target / f"{prefix}_pocket.pdb"
            if not pocket.exists():
                missing_pockets.append(str(ligand.relative_to(root)))
            supplier = Chem.SDMolSupplier(str(ligand), sanitize=False, removeHs=False)
            mol = next(iter(supplier), None)
            # Explicitly release the supplier before moving to another file;
            # RDKit keeps an open file handle on some platform builds.
            del supplier
            if mol is None or mol.GetNumAtoms() == 0:
                invalid_ligands.append(str(ligand.relative_to(root)))
            else:
                valid_ligands += 1

    return {
        "root": str(root),
        "targets": targets,
        "ligand_files": ligand_files,
        "valid_ligands": valid_ligands,
        "missing_pockets": missing_pockets,
        "invalid_ligands": invalid_ligands,
        "empty_targets": empty_targets,
        "ok": not (missing_pockets or invalid_ligands),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("samples_dir", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if not args.samples_dir.is_dir():
        raise SystemExit(f"Sample directory does not exist: {args.samples_dir}")
    report = validate(args.samples_dir)
    print(json.dumps(report, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
