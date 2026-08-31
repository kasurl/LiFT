#!/usr/bin/env python3

import os
import sys
import re
import json
import torch
import pandas as pd
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")





JSON_DIR = os.environ.get("LIFT_CONDITIONS_DIR", "./stage1")



JSON_NAME_FILTERS = [
    "random",
    "retrieved",
    "direct",
    "wo-sense",
    "wo_pot",
    "wo-pot",
    "balanced",
    "distribution",
    "qed",
    "vina",
]

CSV_FILE = os.environ.get("LIFT_TEST_SMILES_CSV", "test_smiles.csv")


OUTPUT_ROOT = os.environ.get("LIFT_EMBEDDINGS_DIR", "./artifacts/embeddings")

SMITED_FOLDER = os.environ.get("SMITED_FOLDER", "./external/smi_ted/inference/smi_ted_light")
SMITED_CKPT_NAME = "smi-ted-Light_40.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


FILL_FAILED_WITH_ZERO = True



USE_FIRST_VALID_GENERATED = True

# ===========================================




if os.path.exists(SMITED_FOLDER):
    sys.path.insert(0, SMITED_FOLDER)
else:
    sys.exit(1)

try:
    from load import load_smi_ted
except ImportError as e:
    sys.exit(1)




def sanitize_variant_name(json_path):
    base = os.path.basename(json_path)
    name = os.path.splitext(base)[0]
    name = re.sub(r"[^A-Za-z0-9_.\-]+", "_", name)
    return name


def should_include_json(json_path):
    if not json_path.endswith(".json"):
        return False

    base = os.path.basename(json_path).lower()

    
    exclude_keywords = [
        "detail",
        "report",
        "health",
        "summary",
        "metrics",
        "analysis",
    ]
    if any(k in base for k in exclude_keywords):
        return False

    if JSON_NAME_FILTERS is None:
        return True

    return any(k.lower() in base for k in JSON_NAME_FILTERS)


def list_json_files(json_dir):
    json_files = []
    for root, _, files in os.walk(json_dir):
        for fn in files:
            path = os.path.join(root, fn)
            if should_include_json(path):
                json_files.append(path)

    json_files = sorted(json_files)

    if len(json_files) == 0:
        raise RuntimeError(f"No matching condition JSON files found under {json_dir}")

    for p in json_files:
        print(f"   - {p}")

    return json_files


def extract_generated_list(data):
    gen_smis = data.get(
        "generated",
        data.get(
            "generated_smiles_list",
            data.get("generated_smiles", [])
        )
    )

    if isinstance(gen_smis, str):
        gen_smis = [gen_smis]

    if gen_smis is None:
        gen_smis = []

    gen_smis = [s for s in gen_smis if isinstance(s, str) and len(s.strip()) > 0]
    return gen_smis


def extract_reference(data):
    return data.get("reference", data.get("reference_smiles", None))


def load_target_metadata(csv_file):
    """Load target-to-ligand and target-to-reference mappings."""
    print("Loading target metadata from CSV...")
    df = pd.read_csv(csv_file)

    target2ligand = {}
    target2reference = {}

    for _, row in df.iterrows():
        tid = row["pocket_path"].split("/")[-1].replace(".pdb", "").replace("_", "-")
        lname = row["ligand_path"].split("/")[-1]
        target2ligand[tid] = lname
        reference = row.get("smiles")
        if isinstance(reference, str) and reference.strip():
            target2reference[tid] = reference.strip()

    print(f"Loaded metadata for {len(target2ligand)} targets.")
    return target2ligand, target2reference


def load_all_json_data(json_files):
    all_data = {}

    for path in json_files:
        variant = sanitize_variant_name(path)
        with open(path, "r") as f:
            all_data[variant] = json.load(f)

    return all_data


def collect_all_smiles(all_data, target2ligand, target2reference):
    all_smiles = set(target2reference.values())

    variant_stats = {}

    for variant, gen_data in all_data.items():
        gt_count = 0
        gen_count = 0
        valid_target_count = 0

        for tid, data in gen_data.items():
            if tid not in target2ligand:
                continue

            valid_target_count += 1

            ref_smi = extract_reference(data)
            if isinstance(ref_smi, str) and ref_smi.strip():
                all_smiles.add(ref_smi.strip())
                gt_count += 1

            gen_smis = extract_generated_list(data)
            for s in gen_smis:
                all_smiles.add(s.strip())
                gen_count += 1

        variant_stats[variant] = {
            "matched_targets": valid_target_count,
            "reference_smiles_count": gt_count,
            "generated_smiles_count": gen_count,
        }

    all_smiles = sorted(all_smiles)


    for v, st in variant_stats.items():
        print(
            f"   {v}: matched_targets={st['matched_targets']}, "
            f"GT={st['reference_smiles_count']}, "
            f"Generated={st['generated_smiles_count']}"
        )

    return all_smiles, variant_stats


def encode_smiles_safe(smiles_list, model):
    features_dict = {}
    failed_smiles = []

    model.eval()

    for smiles in tqdm(smiles_list, desc="Encoding SMILES"):
        if not smiles or not isinstance(smiles, str):
            continue

        try:
            with torch.no_grad():
                encoded = model.encode([smiles], return_torch=True)

            features_dict[smiles] = encoded[0].detach().cpu().clone()

        except Exception as e:
            failed_smiles.append({
                "smiles": smiles,
                "error": str(e),
            })

    return features_dict, failed_smiles


def infer_feature_dim(features_dict, default_dim=768):
    if len(features_dict) == 0:
        return default_dim
    return list(features_dict.values())[0].shape[0]


def build_variant_embedding_dicts(
    variant,
    gen_data,
    target2ligand,
    target2reference,
    all_features,
    feat_dim,
):
    zero_vector = torch.zeros((feat_dim,))

    dict_gt = {}
    dict_llm = {}
    dict_zero = {}

    success_count = 0
    failed_pockets = []
    skipped_targets = []
    total_matched = 0

    used_generated_smiles = {}

    skipped_targets = [tid for tid in gen_data if tid not in target2ligand]

    for tid, lname in target2ligand.items():
        data = gen_data.get(tid, {})
        if data:
            total_matched += 1

        ref_smi = extract_reference(data) or target2reference.get(tid)
        llm_smi_list = extract_generated_list(data)

        # GT embedding
        if ref_smi in all_features:
            dict_gt[lname] = all_features[ref_smi]
        else:
            dict_gt[lname] = zero_vector

        # LLM / condition embedding
        found_llm = False
        selected_smi = None

        for s in llm_smi_list:
            if s in all_features:
                dict_llm[lname] = all_features[s]
                found_llm = True
                selected_smi = s
                break

        if found_llm:
            success_count += 1
            used_generated_smiles[lname] = selected_smi
        else:
            if FILL_FAILED_WITH_ZERO:
                dict_llm[lname] = zero_vector
            failed_pockets.append(tid)

        # Zero embedding
        dict_zero[lname] = zero_vector

    report = {
        "variant": variant,
        "total_targets_in_json": len(gen_data),
        "expected_targets_from_csv": len(target2ligand),
        "matched_targets_with_csv": total_matched,
        "missing_targets_from_json": len(target2ligand) - total_matched,
        "skipped_targets_not_in_csv": len(skipped_targets),
        "success_llm_embedding_count": success_count,
        "failed_llm_embedding_count": len(failed_pockets),
        "failed_pockets": failed_pockets,
        "skipped_targets": skipped_targets[:50],
        "feature_dim": feat_dim,
        "fill_failed_with_zero": FILL_FAILED_WITH_ZERO,
        "use_first_valid_generated": USE_FIRST_VALID_GENERATED,
        "used_generated_smiles_count": len(used_generated_smiles),
    }

    return dict_gt, dict_llm, dict_zero, report, used_generated_smiles


def save_variant_outputs(
    output_root,
    variant,
    dict_gt,
    dict_llm,
    dict_zero,
    report,
    used_generated_smiles,
):
    out_dir = os.path.join(output_root, variant)
    os.makedirs(out_dir, exist_ok=True)

    torch.save(dict_gt, os.path.join(out_dir, "smiles_features_test_GT.pt"))
    torch.save(dict_llm, os.path.join(out_dir, "smiles_features_test_LLM.pt"))
    torch.save(dict_zero, os.path.join(out_dir, "smiles_features_test_Zero.pt"))

    with open(os.path.join(out_dir, "embedding_health_report.json"), "w") as f:
        json.dump(report, f, indent=4)

    with open(os.path.join(out_dir, "used_generated_smiles.json"), "w") as f:
        json.dump(used_generated_smiles, f, indent=4)



def print_health_report(report):
    print("\n" + "=" * 60)
    print("=" * 60)

    if report["failed_llm_embedding_count"] > 0:
        for p in report["failed_pockets"][:20]:
            print(f"   - {p}")

    print("=" * 60)




def main():
    print("=" * 80)
    print("=" * 80)

    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    
    json_files = list_json_files(JSON_DIR)

    
    target2ligand, target2reference = load_target_metadata(CSV_FILE)

    
    all_data = load_all_json_data(json_files)

    
    all_smiles, variant_stats = collect_all_smiles(
        all_data, target2ligand, target2reference
    )

    
    model = load_smi_ted(folder=SMITED_FOLDER, ckpt_filename=SMITED_CKPT_NAME)
    model.to(DEVICE)

    
    all_features, failed_smiles = encode_smiles_safe(all_smiles, model)
    feat_dim = infer_feature_dim(all_features, default_dim=768)

    print(f"   feature_dim: {feat_dim}")

    with open(os.path.join(OUTPUT_ROOT, "global_failed_smiles.json"), "w") as f:
        json.dump(failed_smiles, f, indent=4)

    with open(os.path.join(OUTPUT_ROOT, "global_variant_input_stats.json"), "w") as f:
        json.dump(variant_stats, f, indent=4)

    
    all_reports = {}

    for variant, gen_data in all_data.items():
        dict_gt, dict_llm, dict_zero, report, used_generated_smiles = build_variant_embedding_dicts(
            variant=variant,
            gen_data=gen_data,
            target2ligand=target2ligand,
            target2reference=target2reference,
            all_features=all_features,
            feat_dim=feat_dim,
        )

        save_variant_outputs(
            output_root=OUTPUT_ROOT,
            variant=variant,
            dict_gt=dict_gt,
            dict_llm=dict_llm,
            dict_zero=dict_zero,
            report=report,
            used_generated_smiles=used_generated_smiles,
        )

        print_health_report(report)
        all_reports[variant] = report

    with open(os.path.join(OUTPUT_ROOT, "all_embedding_health_reports.json"), "w") as f:
        json.dump(all_reports, f, indent=4)



if __name__ == "__main__":
    main()
