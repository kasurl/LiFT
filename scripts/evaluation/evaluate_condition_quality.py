#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Evaluate 1D SMILES condition quality for multiple condition-source JSON files.

Expected JSON format:
{
  "target_id": {
    "reference": "...",
    "generated": ["SMILES1", "SMILES2", "SMILES3"],
    "pot_reasoning": "...",
    "perception_log": "..."
  },
  ...
}

Example:
python scripts/evaluation/evaluate_condition_quality.py \
  --inputs \
    C0_random=outputs/conditions/ablations/smilesv3_random-noref.json \
    C1_retrieved=outputs/conditions/ablations/smilesv3_retrieved-noref.json \
    C2_direct=outputs/conditions/ablations/smilesv3_balanced-noref-direct.json \
    C3_wo_sense=outputs/conditions/ablations/smilesv3_balanced-noref-nosense.json \
    C4_wo_pot=outputs/conditions/ablations/smilesv3_balanced-noref-nopot.json \
    C5_full=outputs/conditions/balanced-noref.json \
  --train_smiles train_smiles.csv \
  --out_dir smiles_eval_results
"""

import os
import sys
import json
import argparse
import warnings
from typing import Dict, List, Optional, Tuple, Set

import numpy as np
import pandas as pd
from tqdm import tqdm

from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

warnings.filterwarnings("ignore")


# ============================================================
# 0. Import real SA scorer
# ============================================================

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    from src.sbdd_metrics import sascorer
except ImportError as e:
    raise ImportError(
        "Cannot import src.sbdd_metrics.sascorer. Run this script from the "
        "repository checkout and keep src/sbdd_metrics/fpscores.pkl.gz present."
    ) from e


def calculate_sa_score(mol):
    """
    Calculate real synthetic accessibility score using local sascorer.py.
    Lower is better.
    """
    try:
        return float(sascorer.calculateScore(mol))
    except Exception as e:
        print(f"⚠️ SA score failed: {e}")
        return np.nan


# ============================================================
# 1. Basic utilities
# ============================================================

def canonicalize_smiles(smi: Optional[str]) -> Optional[str]:
    if smi is None or not isinstance(smi, str):
        return None
    smi = smi.strip()
    if not smi:
        return None

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None

    try:
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


def get_mol(smi: Optional[str]):
    if smi is None or not isinstance(smi, str):
        return None
    try:
        return Chem.MolFromSmiles(smi)
    except Exception:
        return None


def get_scaffold_smiles(smi: Optional[str]) -> Optional[str]:
    mol = get_mol(smi)
    if mol is None:
        return None
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        if scaffold is None or scaffold.GetNumAtoms() == 0:
            return None
        return Chem.MolToSmiles(scaffold, canonical=True)
    except Exception:
        return None


def extract_smiles_list(entry) -> List[str]:
    if not isinstance(entry, dict):
        return []

    for key in ["generated", "smiles", "candidates", "gen_smiles"]:
        if key in entry:
            val = entry[key]
            if isinstance(val, list):
                return [str(x).strip() for x in val if isinstance(x, str) and x.strip()]
            if isinstance(val, str) and val.strip():
                return [val.strip()]

    return []


def find_smiles_column(df: pd.DataFrame) -> str:
    candidates = ["smiles", "SMILES", "ligand_smiles", "mol_smiles", "canonical_smiles"]
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Cannot find SMILES column in {list(df.columns)}")


def load_smiles_set_from_csv(path: Optional[str]) -> Set[str]:
    if path is None or not os.path.exists(path):
        return set()

    df = pd.read_csv(path)
    smi_col = find_smiles_column(df)

    smiles_set = set()
    for smi in df[smi_col].tolist():
        can = canonicalize_smiles(smi)
        if can:
            smiles_set.add(can)

    return smiles_set


# ============================================================
# 2. Molecular descriptors
# ============================================================

def calculate_descriptors(raw_smi: str) -> Dict:
    mol = get_mol(raw_smi)
    can = canonicalize_smiles(raw_smi)

    result = {
        "raw_smiles": raw_smi,
        "canonical_smiles": can,
        "valid": int(mol is not None and can is not None),
        "qed": np.nan,
        "sa_score": np.nan,
        "logp": np.nan,
        "mol_wt": np.nan,
        "heavy_atoms": np.nan,
        "rot_bonds": np.nan,
        "hbd": np.nan,
        "hba": np.nan,
        "tpsa": np.nan,
        "rings": np.nan,
        "aromatic_rings": np.nan,
        "hetero_atoms": np.nan,
        "n_atoms": np.nan,
        "o_atoms": np.nan,
        "s_atoms": np.nan,
        "halogens": np.nan,
        "formal_charge": np.nan,
        "murcko_scaffold": None,
        "has_ring": np.nan,
        "has_aromatic_ring": np.nan,
        "lead_like_lipinski": np.nan,
    }

    if mol is None or can is None:
        return result

    try:
        atoms = mol.GetAtoms()
        n_atoms = sum(1 for a in atoms if a.GetSymbol() == "N")
        o_atoms = sum(1 for a in atoms if a.GetSymbol() == "O")
        s_atoms = sum(1 for a in atoms if a.GetSymbol() == "S")
        halogens = sum(1 for a in atoms if a.GetSymbol() in {"F", "Cl", "Br", "I"})
        hetero_atoms = sum(1 for a in atoms if a.GetSymbol() not in {"C", "H"})
        formal_charge = sum(a.GetFormalCharge() for a in atoms)

        rings = mol.GetRingInfo().NumRings()
        aromatic_rings = rdMolDescriptors.CalcNumAromaticRings(mol)

        mol_wt = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        hbd = Lipinski.NumHDonors(mol)
        hba = Lipinski.NumHAcceptors(mol)
        rot_bonds = Lipinski.NumRotatableBonds(mol)
        tpsa = rdMolDescriptors.CalcTPSA(mol)
        heavy_atoms = mol.GetNumHeavyAtoms()
        sa_score = calculate_sa_score(mol)

        lipinski_pass = int(
            mol_wt <= 500
            and logp <= 5
            and hbd <= 5
            and hba <= 10
            and rot_bonds <= 10
        )

        result.update({
            "qed": Descriptors.qed(mol),
            "sa_score": sa_score,
            "logp": logp,
            "mol_wt": mol_wt,
            "heavy_atoms": heavy_atoms,
            "rot_bonds": rot_bonds,
            "hbd": hbd,
            "hba": hba,
            "tpsa": tpsa,
            "rings": rings,
            "aromatic_rings": aromatic_rings,
            "hetero_atoms": hetero_atoms,
            "n_atoms": n_atoms,
            "o_atoms": o_atoms,
            "s_atoms": s_atoms,
            "halogens": halogens,
            "formal_charge": formal_charge,
            "murcko_scaffold": get_scaffold_smiles(can),
            "has_ring": int(rings > 0),
            "has_aromatic_ring": int(aromatic_rings > 0),
            "lead_like_lipinski": lipinski_pass,
        })

    except Exception:
        pass

    return result


# ============================================================
# 3. Load multiple condition JSON files
# ============================================================

def parse_input_mapping(items: List[str]) -> List[Tuple[str, str]]:
    parsed = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid input format: {item}. Use name=path.json")
        name, path = item.split("=", 1)
        name = name.strip()
        path = path.strip()

        if not name:
            raise ValueError(f"Empty condition name in: {item}")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Cannot find JSON file: {path}")

        parsed.append((name, path))

    return parsed


def load_condition_json(condition_name: str, path: str) -> pd.DataFrame:
    with open(path, "r") as f:
        data = json.load(f)

    rows = []

    for target_id, entry in data.items():
        reference = None
        pot_reasoning = None
        perception_log = None

        if isinstance(entry, dict):
            reference = entry.get("reference", None)
            pot_reasoning = entry.get("pot_reasoning", None)
            perception_log = entry.get("perception_log", None)

        generated = extract_smiles_list(entry)

        for rank, smi in enumerate(generated):
            rows.append({
                "condition": condition_name,
                "target_id": target_id,
                "rank": rank,
                "raw_smiles": smi,
                "reference_smiles": reference,
                "reference_canonical": canonicalize_smiles(reference),
                "pot_reasoning": pot_reasoning,
                "perception_log": perception_log,
                "source_file": path,
            })

    return pd.DataFrame(rows)


# ============================================================
# 4. Evaluation
# ============================================================

def evaluate_conditions(
    input_pairs: List[Tuple[str, str]],
    train_smiles_path: Optional[str],
    out_dir: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    os.makedirs(out_dir, exist_ok=True)

    train_smiles_set = load_smiles_set_from_csv(train_smiles_path)
    train_scaffold_set = set()
    for smi in train_smiles_set:
        scaf = get_scaffold_smiles(smi)
        if scaf:
            train_scaffold_set.add(scaf)

    print(f"Training SMILES set size: {len(train_smiles_set)}")
    print(f"Training scaffold set size: {len(train_scaffold_set)}")

    all_meta = []
    for condition_name, path in input_pairs:
        print(f"Loading {condition_name}: {path}")
        df = load_condition_json(condition_name, path)
        all_meta.append(df)

    meta_df = pd.concat(all_meta, ignore_index=True)
    print(f"Total raw SMILES entries: {len(meta_df)}")

    desc_rows = []
    for _, row in tqdm(meta_df.iterrows(), total=len(meta_df), desc="Calculating descriptors"):
        desc = calculate_descriptors(row["raw_smiles"])
        merged = row.to_dict()
        merged.update(desc)

        can = merged.get("canonical_smiles")
        ref_can = merged.get("reference_canonical")
        scaf = merged.get("murcko_scaffold")

        merged["exact_reference_match"] = int(can is not None and ref_can is not None and can == ref_can)
        merged["in_train_exact"] = int(can is not None and can in train_smiles_set) if train_smiles_set else np.nan
        merged["novel_exact_vs_train"] = int(can is not None and can not in train_smiles_set) if train_smiles_set else np.nan

        merged["scaffold_in_train"] = int(scaf is not None and scaf in train_scaffold_set) if train_scaffold_set else np.nan
        merged["novel_scaffold_vs_train"] = int(scaf is not None and scaf not in train_scaffold_set) if train_scaffold_set else np.nan

        desc_rows.append(merged)

    all_df = pd.DataFrame(desc_rows)

    all_df["duplicate_within_condition"] = 0
    for cond, sub in all_df.groupby("condition"):
        duplicated = sub["canonical_smiles"].duplicated(keep="first")
        all_df.loc[sub.index, "duplicate_within_condition"] = duplicated.astype(int).values

    all_csv = os.path.join(out_dir, "all_conditions_per_smiles.csv")
    all_df.to_csv(all_csv, index=False)
    print(f"Saved per-SMILES table: {all_csv}")

    summary_df = summarize_by_condition(all_df)
    summary_csv = os.path.join(out_dir, "summary_by_condition.csv")
    summary_df.to_csv(summary_csv, index=False)
    print(f"Saved summary table: {summary_csv}")

    latex_path = os.path.join(out_dir, "condition_comparison_latex.txt")
    with open(latex_path, "w") as f:
        f.write(make_latex_table(summary_df))
    print(f"Saved LaTeX table: {latex_path}")

    return all_df, summary_df


def safe_mean(x):
    x = pd.to_numeric(x, errors="coerce")
    if x.dropna().empty:
        return np.nan
    return float(x.mean())


def safe_std(x):
    x = pd.to_numeric(x, errors="coerce")
    if x.dropna().empty:
        return np.nan
    return float(x.std())


def summarize_by_condition(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for cond, sub in df.groupby("condition"):
        valid_sub = sub[sub["valid"] == 1].copy()

        n_total = len(sub)
        n_valid = len(valid_sub)

        unique_valid = valid_sub["canonical_smiles"].dropna().nunique()
        unique_rate = unique_valid / n_valid if n_valid > 0 else np.nan

        scaffold_unique = valid_sub["murcko_scaffold"].dropna().nunique()
        scaffold_unique_rate = scaffold_unique / n_valid if n_valid > 0 else np.nan

        row = {
            "condition": cond,
            "n_total": n_total,
            "n_valid": n_valid,
            "validity": n_valid / n_total if n_total > 0 else np.nan,
            "unique_rate_valid": unique_rate,
            "scaffold_unique_rate_valid": scaffold_unique_rate,
            "exact_reference_match_rate": safe_mean(valid_sub["exact_reference_match"]) if n_valid > 0 else np.nan,
            "qed_mean": safe_mean(valid_sub["qed"]),
            "qed_std": safe_std(valid_sub["qed"]),
            "sa_score_mean": safe_mean(valid_sub["sa_score"]),
            "sa_score_std": safe_std(valid_sub["sa_score"]),
            "logp_mean": safe_mean(valid_sub["logp"]),
            "logp_std": safe_std(valid_sub["logp"]),
            "heavy_atoms_mean": safe_mean(valid_sub["heavy_atoms"]),
            "rot_bonds_mean": safe_mean(valid_sub["rot_bonds"]),
            "rings_mean": safe_mean(valid_sub["rings"]),
            "ring_gt0_rate": safe_mean(valid_sub["has_ring"]),
            "aromatic_ring_rate": safe_mean(valid_sub["has_aromatic_ring"]),
            "lead_like_lipinski_rate": safe_mean(valid_sub["lead_like_lipinski"]),
            "duplicate_rate_within_condition": safe_mean(sub["duplicate_within_condition"]),
        }

        if "novel_exact_vs_train" in sub.columns:
            row["novel_exact_vs_train_rate"] = safe_mean(valid_sub["novel_exact_vs_train"])
        if "novel_scaffold_vs_train" in sub.columns:
            row["novel_scaffold_vs_train_rate"] = safe_mean(valid_sub["novel_scaffold_vs_train"])

        rows.append(row)

    summary = pd.DataFrame(rows)
    summary = summary.sort_values("condition").reset_index(drop=True)
    return summary


def fmt(x, digits=3):
    if pd.isna(x):
        return "-"
    return f"{x:.{digits}f}"


def make_latex_table(summary: pd.DataFrame) -> str:
    lines = []
    lines.append("\\begin{tabular}{lcccccccc}")
    lines.append("\\toprule")
    lines.append(
        "Source & Valid. $\\uparrow$ & Unique $\\uparrow$ & Novel $\\uparrow$ "
        "& QED $\\uparrow$ & SA $\\downarrow$ & LogP & Ring $>0$ $\\uparrow$ & Lipinski $\\uparrow$ \\\\"
    )
    lines.append("\\midrule")

    for _, row in summary.iterrows():
        values = [
            str(row["condition"]),
            fmt(row.get("validity")),
            fmt(row.get("unique_rate_valid")),
            fmt(row.get("novel_exact_vs_train_rate")),
            fmt(row.get("qed_mean")),
            fmt(row.get("sa_score_mean")),
            fmt(row.get("logp_mean")),
            fmt(row.get("ring_gt0_rate")),
            fmt(row.get("lead_like_lipinski_rate")),
        ]
        lines.append(" & ".join(values) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines)


# ============================================================
# 5. CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="List of condition_name=path.json, e.g., C0_random=outputs/conditions/a.json",
    )
    parser.add_argument(
        "--train_smiles",
        type=str,
        default=None,
        help="Optional CSV file containing training SMILES for novelty checking.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="smiles_eval_results",
        help="Output directory.",
    )

    args = parser.parse_args()

    input_pairs = parse_input_mapping(args.inputs)

    evaluate_conditions(
        input_pairs=input_pairs,
        train_smiles_path=args.train_smiles,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
