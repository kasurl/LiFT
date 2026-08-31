import os
import json
import random
import warnings
import numpy as np
import pandas as pd
from tqdm import tqdm

from Bio.PDB import PDBParser
from sklearn.decomposition import PCA

from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors

warnings.filterwarnings("ignore")


# ============================================================
# 0. Config
# ============================================================

SEED = 2026
random.seed(SEED)
np.random.seed(SEED)

BASE_TEST_DIR = os.environ.get("LIFT_TEST_DIR", "./processed_crossdocked/test")
RAW_DIR = os.environ.get("CROSSDOCKED_RAW_DIR", "./crossdocked_raw")
RAW_CROSSDOCKED_DIR = os.environ.get("CROSSDOCKED_DATA", "./crossdocked_pocket10")
SPLIT_PT_PATH = os.environ.get("CROSSDOCKED_SPLIT", "./split_by_name.pt")

TEST_CSV = os.environ.get("LIFT_TEST_SMILES_CSV", "test_smiles.csv")



TRAIN_CSV_CANDIDATES = [
    "train_smiles.csv",
    "./processed_crossdocked/train_smiles.csv",
    "./processed_crossdocked/train.csv",
]

CONDITIONS_DIR = os.environ.get("LIFT_CONDITIONS_DIR", "./outputs/conditions/ablations")
CACHE_TRAIN_POOL = os.path.join(CONDITIONS_DIR, "train_pool_smiles_cache.csv")

OUT_RANDOM = os.path.join(CONDITIONS_DIR, "smilesv3_random-noref.json")
OUT_RETRIEVED = os.path.join(CONDITIONS_DIR, "smilesv3_retrieved-noref.json")

N_CONDITIONS = 3


# ============================================================
# 1. Basic SMILES utilities
# ============================================================

def canonicalize_smiles(smi):
    if not isinstance(smi, str):
        return None
    smi = smi.strip()
    if not smi:
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def is_valid_smiles(smi):
    return canonicalize_smiles(smi) is not None


def safe_descriptor_row(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None

    try:
        ring_info = mol.GetRingInfo()
        num_rings = ring_info.NumRings()

        atoms = mol.GetAtoms()
        n_count = sum(1 for a in atoms if a.GetSymbol() == "N")
        o_count = sum(1 for a in atoms if a.GetSymbol() == "O")
        s_count = sum(1 for a in atoms if a.GetSymbol() == "S")
        hetero_count = n_count + o_count + s_count

        aromatic_rings = rdMolDescriptors.CalcNumAromaticRings(mol)

        return {
            "smiles": smi,
            "qed": Descriptors.qed(mol),
            "logp": Descriptors.MolLogP(mol),
            "heavy_atoms": mol.GetNumHeavyAtoms(),
            "rot_bonds": Lipinski.NumRotatableBonds(mol),
            "hbd": Lipinski.NumHDonors(mol),
            "hba": Lipinski.NumHAcceptors(mol),
            "rings": num_rings,
            "aromatic_rings": aromatic_rings,
            "n_count": n_count,
            "o_count": o_count,
            "s_count": s_count,
            "hetero_count": hetero_count,
        }
    except Exception:
        return None


# ============================================================
# 2. Pocket perception, copied in style from your balanced-no-ref
# ============================================================

def analyze_pocket_and_ligand(pdb_path, ref_smiles=None, output_dir="analysis_results"):
    """
    Same perception idea as your balanced-no-ref script:
    shape, charge, metals, anchors within 8.0A shell.
    """
    parser = PDBParser(QUIET=True)

    try:
        target_id = os.path.basename(pdb_path).replace(".pdb", "")
        structure = parser.get_structure(target_id, pdb_path)
    except Exception as e:
        return None

    all_coords = np.array([atom.get_coord() for atom in structure.get_atoms()])
    if len(all_coords) == 0:
        return None

    center = np.mean(all_coords, axis=0)

    try:
        pca = PCA(n_components=3)
        pca.fit(all_coords)
        dims = np.sqrt(pca.explained_variance_)
        aspect_ratio = max(dims) / max(min(dims), 1e-6)
    except Exception:
        aspect_ratio = 1.0

    shape_desc = "tunnel-like" if aspect_ratio > 2.0 else "oval" if aspect_ratio > 1.4 else "globular"

    hydrophobic_res = {"ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TYR", "TRP", "PRO"}
    acidic_res = {"ASP", "GLU"}
    basic_res = {"ARG", "LYS", "HIS"}
    metal_elements = {"ZN", "MG", "CA", "FE", "MN", "CU"}

    anchors = {
        "acidic": [],
        "basic": [],
        "aromatic": [],
        "hydrophobic": [],
    }

    metals_found = []
    net_charge = 0
    seen_residues = set()

    for atom in structure.get_atoms():
        if atom.element in metal_elements:
            if np.linalg.norm(atom.get_coord() - center) <= 8.0:
                metals_found.append(atom.element)

    for residue in structure.get_residues():
        res_name = residue.get_resname()
        res_id = residue.get_id()[1]

        try:
            res_coords = np.array([a.get_coord() for a in residue.get_atoms()])
            if len(res_coords) == 0:
                continue
            min_dist = np.min(np.linalg.norm(res_coords - center, axis=1))
        except Exception:
            continue

        if min_dist <= 8.0:
            res_key = f"{res_name}{res_id}"
            if res_key in seen_residues:
                continue
            seen_residues.add(res_key)

            if res_name in acidic_res:
                anchors["acidic"].append(res_key)
                net_charge -= 1
            elif res_name in basic_res:
                anchors["basic"].append(res_key)
                net_charge += 1
            elif res_name in {"PHE", "TYR", "TRP"}:
                anchors["aromatic"].append(res_key)
            elif res_name in hydrophobic_res:
                anchors["hydrophobic"].append(res_key)

    charge_state = (
        "positively charged" if net_charge > 1
        else "negatively charged" if net_charge < -1
        else "relatively neutral"
    )

    metal_info = (
        f"Metals in site: {', '.join(sorted(set(metals_found)))}."
        if metals_found else "No catalytic metals."
    )

    env_desc = (
        f"The binding pocket is {shape_desc} and {charge_state}. {metal_info} "
        f"CRITICAL: Within a 8.0 Angstrom local interaction shell, the following anchors are present: "
        f"Acidic (Asp/Glu): {anchors['acidic'][:3]}; "
        f"Basic (Arg/Lys/His): {anchors['basic'][:3]}; "
        f"Aromatic (Phe/Tyr/Trp): {anchors['aromatic'][:3]}."
    )

    flat_results = {
        "env_desc": env_desc,
        "target_id": target_id,
        "shape_desc": shape_desc,
        "charge_state": charge_state,
        "metals_found": sorted(set(metals_found)),
        "anchors": anchors,
        "net_charge": net_charge,
        "aspect_ratio": float(aspect_ratio),
    }

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, f"{target_id}_detail.json"), "w") as f:
            json.dump(
                {
                    "perception": flat_results,
                    "raw_anchors": anchors,
                    "charge": net_charge,
                },
                f,
                indent=4,
            )

    return flat_results


# ============================================================
# 3. Load training SMILES pool
# ============================================================

def find_smiles_column(df):
    candidates = ["smiles", "SMILES", "ligand_smiles", "mol_smiles"]
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Cannot find SMILES column. Existing columns: {list(df.columns)}")


def load_train_pool_from_csv():
    for path in TRAIN_CSV_CANDIDATES:
        if os.path.exists(path):
            print(f"✅ Loading training SMILES from CSV: {path}")
            df = pd.read_csv(path)
            smi_col = find_smiles_column(df)
            smiles = []
            for smi in df[smi_col].tolist():
                can = canonicalize_smiles(smi)
                if can:
                    smiles.append(can)
            smiles = sorted(set(smiles))
            return smiles

    return None


def extract_sdf_smiles(sdf_path):
    try:
        suppl = Chem.SDMolSupplier(sdf_path, sanitize=True)
        mols = [m for m in suppl if m is not None]
        if len(mols) == 0:
            return None
        return Chem.MolToSmiles(mols[0], canonical=True)
    except Exception:
        return None


def flatten_split_items(obj):
    items = []

    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.lower() in ["train", "training", "train_set"]:
                items.extend(flatten_split_items(v))
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            items.extend(flatten_split_items(x))
    elif isinstance(obj, str):
        items.append(obj)

    return items


def load_train_pool_from_raw_split():
    """
    Fallback:
    Try loading the configured CROSSDOCKED_SPLIT file,
    then extract ligand sdf paths from raw/crossdocked_pocket10.
    """
    if not os.path.exists(SPLIT_PT_PATH):
        return None

    print(f"⚠️ No train_smiles.csv found. Trying raw split: {SPLIT_PT_PATH}")

    try:
        import torch
        split_obj = torch.load(SPLIT_PT_PATH, map_location="cpu")
    except Exception as e:
        print(f"❌ Failed to load split_by_name.pt: {e}")
        return None

    candidate_paths = flatten_split_items(split_obj)
    sdf_paths = []

    for p in candidate_paths:
        if not isinstance(p, str):
            continue
        if p.endswith(".sdf"):
            full_path = p if os.path.isabs(p) else os.path.join(RAW_CROSSDOCKED_DIR, p)
            if os.path.exists(full_path):
                sdf_paths.append(full_path)

    sdf_paths = sorted(set(sdf_paths))
    print(f"Found {len(sdf_paths)} candidate SDF files from split.")

    smiles = []
    for sdf in tqdm(sdf_paths, desc="Extracting train SMILES from SDF"):
        smi = extract_sdf_smiles(sdf)
        can = canonicalize_smiles(smi)
        if can:
            smiles.append(can)

    smiles = sorted(set(smiles))
    return smiles


def load_or_build_train_pool():
    os.makedirs(CONDITIONS_DIR, exist_ok=True)

    if os.path.exists(CACHE_TRAIN_POOL):
        print(f"✅ Loading cached train pool: {CACHE_TRAIN_POOL}")
        df = pd.read_csv(CACHE_TRAIN_POOL)
        smi_col = find_smiles_column(df)
        smiles = [canonicalize_smiles(x) for x in df[smi_col].tolist()]
        smiles = sorted(set([x for x in smiles if x]))
        return smiles

    smiles = load_train_pool_from_csv()

    if smiles is None:
        smiles = load_train_pool_from_raw_split()

    if smiles is None or len(smiles) == 0:
        raise RuntimeError(
            "Cannot build training SMILES pool. "
            "Please provide train_smiles.csv or check split_by_name.pt / raw SDF paths."
        )

    pd.DataFrame({"smiles": smiles}).to_csv(CACHE_TRAIN_POOL, index=False)
    print(f"✅ Saved train pool cache: {CACHE_TRAIN_POOL}, size={len(smiles)}")
    return smiles


# ============================================================
# 4. Random-SMILES baseline
# ============================================================

def random_smiles_baseline(train_pool, reference_smiles=None, n=3):
    ref_can = canonicalize_smiles(reference_smiles)
    candidates = [s for s in train_pool if s != ref_can]

    if len(candidates) <= n:
        return candidates

    return random.sample(candidates, n)


# ============================================================
# 5. Retrieved-SMILES baseline
# ============================================================

def build_pool_descriptor_table(train_pool):
    rows = []
    for smi in tqdm(train_pool, desc="Computing train-pool descriptors"):
        row = safe_descriptor_row(smi)
        if row is not None:
            rows.append(row)

    df = pd.DataFrame(rows)
    if len(df) == 0:
        raise RuntimeError("No valid descriptor rows in training pool.")

    return df


def pocket_to_retrieval_profile(pocket_features):
    """
    Reference-free retrieval profile.
    It uses only pocket-derived features, not test ligand information.
    """
    shape = pocket_features.get("shape_desc", "oval")
    charge_state = pocket_features.get("charge_state", "relatively neutral")
    metals = pocket_features.get("metals_found", [])
    anchors = pocket_features.get("anchors", {})

    acidic_n = len(anchors.get("acidic", []))
    basic_n = len(anchors.get("basic", []))
    aromatic_n = len(anchors.get("aromatic", []))
    hydrophobic_n = len(anchors.get("hydrophobic", []))

    if shape == "tunnel-like":
        heavy_atoms = 28
        rot_bonds = 5
    elif shape == "globular":
        heavy_atoms = 20
        rot_bonds = 3
    else:
        heavy_atoms = 24
        rot_bonds = 4

    aromatic_rings = 2 if aromatic_n > 0 else 1
    rings = 2 if shape in ["tunnel-like", "oval"] else 1

    # Metal or polar anchors prefer more hetero atoms.
    hetero_count = 4 if len(metals) > 0 or acidic_n + basic_n > 0 else 3

    # Negatively charged pocket often benefits from N-containing / donor groups.
    n_count = 1 if charge_state == "negatively charged" or acidic_n > 0 else 0

    # Positively charged/basic-rich pocket often benefits from acceptors.
    hba = 4 if charge_state == "positively charged" or basic_n > 0 else 3
    hbd = 1 if acidic_n > 0 else 0

    # Balanced no-ref setting.
    target = {
        "qed": 0.65,
        "logp": 2.5 if hydrophobic_n < 3 else 3.0,
        "heavy_atoms": heavy_atoms,
        "rot_bonds": rot_bonds,
        "rings": rings,
        "aromatic_rings": aromatic_rings,
        "hetero_count": hetero_count,
        "n_count": n_count,
        "hba": hba,
        "hbd": hbd,
    }

    return target


def zscore_distance(series, target_value):
    std = float(series.std())
    if std < 1e-6:
        std = 1.0
    return np.abs(series - target_value) / std


def retrieved_smiles_baseline(pool_df, pocket_features, reference_smiles=None, n=3):
    ref_can = canonicalize_smiles(reference_smiles)
    df = pool_df.copy()

    if ref_can is not None:
        df = df[df["smiles"] != ref_can].copy()

    target = pocket_to_retrieval_profile(pocket_features)

    # Weighted descriptor distance.
    score = np.zeros(len(df), dtype=float)

    weights = {
        "qed": 1.0,
        "logp": 0.8,
        "heavy_atoms": 1.0,
        "rot_bonds": 0.8,
        "rings": 0.7,
        "aromatic_rings": 0.8,
        "hetero_count": 0.8,
        "n_count": 0.5,
        "hba": 0.5,
        "hbd": 0.5,
    }

    for key, w in weights.items():
        if key in df.columns and key in target:
            score += w * zscore_distance(df[key], target[key]).values

    # Mild drug-likeness penalties for extreme molecules.
    score += np.where(df["heavy_atoms"].values < 10, 2.0, 0.0)
    score += np.where(df["heavy_atoms"].values > 38, 2.0, 0.0)
    score += np.where(df["qed"].values < 0.35, 1.0, 0.0)
    score += np.where(df["logp"].values > 5.5, 1.0, 0.0)

    df["retrieval_score"] = score
    df = df.sort_values("retrieval_score", ascending=True)

    return df["smiles"].head(n).tolist(), target


# ============================================================
# 6. Main pipeline
# ============================================================

def resolve_pocket_path(row):
    original_filename = row["pocket_path"].split("/")[-1]
    fixed_filename = original_filename.replace("_", "-")
    pocket_pdb_path = os.path.join(BASE_TEST_DIR, fixed_filename)
    target_id = fixed_filename.replace(".pdb", "")
    return pocket_pdb_path, target_id


def run_random_and_retrieved():
    os.makedirs(CONDITIONS_DIR, exist_ok=True)

    print("📌 Loading test set...")
    test_df = pd.read_csv(TEST_CSV)

    print("📌 Building training SMILES pool...")
    train_pool = load_or_build_train_pool()
    print(f"Training pool size: {len(train_pool)}")

    print("📌 Building descriptor table for retrieved baseline...")
    pool_df = build_pool_descriptor_table(train_pool)

    random_results = {}
    retrieved_results = {}

    print(f"🔥 Running Random-SMILES and Retrieved-SMILES baselines on {len(test_df)} targets...")

    for _, row in tqdm(test_df.iterrows(), total=len(test_df)):
        pocket_pdb_path, target_id = resolve_pocket_path(row)

        reference = row["smiles"] if "smiles" in row else None

        pocket_features = analyze_pocket_and_ligand(
            pdb_path=pocket_pdb_path,
            ref_smiles=None,
            output_dir="analysis_results",
        )

        if not pocket_features:
            continue

        # -------------------------
        # 1. Random-SMILES
        # -------------------------
        random_gen = random_smiles_baseline(
            train_pool=train_pool,
            reference_smiles=reference,
            n=N_CONDITIONS,
        )

        random_results[target_id] = {
            "reference": reference,
            "generated": random_gen,
            "pot_reasoning": (
                "Random-SMILES baseline. "
                "This condition source randomly samples valid training-set SMILES. "
                "It does not use pocket information, LLM reasoning, PoT, or KGD. "
                "It controls whether injecting any chemically valid SMILES prior is sufficient."
            ),
            "perception_log": pocket_features["env_desc"],
        }

        # -------------------------
        # 2. Retrieved-SMILES
        # -------------------------
        retrieved_gen, retrieval_profile = retrieved_smiles_baseline(
            pool_df=pool_df,
            pocket_features=pocket_features,
            reference_smiles=reference,
            n=N_CONDITIONS,
        )

        retrieved_results[target_id] = {
            "reference": reference,
            "generated": retrieved_gen,
            "pot_reasoning": (
                "Retrieved-SMILES baseline. "
                "This condition source retrieves training-set SMILES according to a reference-free "
                "pocket-derived descriptor profile. It uses the Sense module's pocket features "
                "but does not use LLM generation, PoT reasoning, or KGD. "
                f"Retrieval profile: {json.dumps(retrieval_profile)}"
            ),
            "perception_log": pocket_features["env_desc"],
        }

        # incremental save, same style as your original script
        with open(OUT_RANDOM, "w") as f:
            json.dump(random_results, f, indent=4)

        with open(OUT_RETRIEVED, "w") as f:
            json.dump(retrieved_results, f, indent=4)

    print(f"\n✅ Random-SMILES saved to: {OUT_RANDOM}")
    print(f"✅ Retrieved-SMILES saved to: {OUT_RETRIEVED}")


if __name__ == "__main__":
    run_random_and_retrieved()
