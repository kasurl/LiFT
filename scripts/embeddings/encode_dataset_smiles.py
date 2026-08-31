#!/usr/bin/env python3

import os
import sys
from pathlib import Path
import torch
import pandas as pd
from rdkit import Chem
from tqdm import tqdm
import pickle
import warnings
import gc
warnings.filterwarnings('ignore')



DATA_ROOT = os.environ.get("CROSSDOCKED_DATA", "./crossdocked_pocket10")


SPLIT_FILE = os.environ.get("CROSSDOCKED_SPLIT", "./split_by_name.pt")


OUTPUT_DIR = os.environ.get("LIFT_PROCESSED_DATA", "./processed_crossdocked")


SMITED_FOLDER = os.environ.get("SMITED_FOLDER", "./external/smi_ted/inference/smi_ted_light")
SMITED_CKPT_NAME = 'smi-ted-Light_40.pt'


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


BATCH_SIZE = 64  


TEST_SIZE = int(os.environ.get("LIFT_TEST_SIZE", "100"))
# ===========================================


if os.path.exists(SMITED_FOLDER):
    sys.path.insert(0, SMITED_FOLDER)
else:
    sys.exit(1)


try:
    from load import load_smi_ted
except ImportError as e:
    sys.exit(1)


def load_split_file(path):
    data = torch.load(path) if path.endswith('.pt') else pickle.load(open(path, 'rb'))
    return data


def extract_smiles_from_sdf(sdf_path):
    if not os.path.exists(sdf_path):
        return None
    try:
        suppl = Chem.SDMolSupplier(sdf_path, sanitize=True, removeHs=True)
        mol = next(suppl)
        if mol is None:
            return None
        smiles = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        return smiles if len(smiles) > 5 else None
    except:
        return None


def process_subset(subset_data, subset_name, root_dir):
    results = []
    failed_count = 0
    
    for item in tqdm(subset_data, desc=f"Extracting {subset_name} SMILES"):
        if isinstance(item, (list, tuple)):
            ligand_rel_path = item[1]
        else:
            ligand_rel_path = item
        
        full_ligand_path = os.path.join(root_dir, ligand_rel_path)
        smiles = extract_smiles_from_sdf(full_ligand_path)
        
        if smiles:
            ligand_filename = os.path.basename(ligand_rel_path)
            results.append({
                'smiles': smiles,
                'ligand_file': ligand_filename,
                'split': subset_name
            })
        else:
            failed_count += 1
    
    return results


def encode_smiles_with_smited_safe(smiles_list, model, batch_size=64):
    
    features_dict = {}
    failed_smiles = []
    
    model.eval()
    total_batches = (len(smiles_list) + batch_size - 1) // batch_size
    
    for i in tqdm(range(0, len(smiles_list), batch_size), 
                  desc="Encoding SMILES", total=total_batches):
        batch_smiles = smiles_list[i:i+batch_size]
        
        try:
            
            with torch.no_grad():
                encoded = model.encode(batch_smiles, return_torch=True)
            
            
            if encoded.device.type == 'cuda':
                encoded = encoded.cpu()
            
            
            for j, smiles in enumerate(batch_smiles):
                features_dict[smiles] = encoded[j].clone()  
            
            
            del encoded
            if torch.cuda.is_available() and (i // batch_size) % 5 == 0:
                torch.cuda.empty_cache()
                gc.collect()
        
        except Exception as e:
            failed_smiles.extend(batch_smiles)
            continue
    
    
    if len(features_dict) > 0:
        first_feat = next(iter(features_dict.values()))
    
    return features_dict


def main():
    print("=" * 70)
    print("=" * 70)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    
    split_data = load_split_file(SPLIT_FILE)
    if not split_data:
        return
    
    
    all_results = []
    
    # Training and validation share this embedding dictionary in lift.yml;
    # therefore val must be encoded as well as train and test.
    for mode in ['train', 'val', 'test']:
        if mode not in split_data:
            continue
        
        subset_list = split_data[mode]
        
        
        if mode == 'test' and len(subset_list) > TEST_SIZE:
            subset_list = subset_list[:TEST_SIZE]
        
        results = process_subset(subset_list, mode, DATA_ROOT)
        all_results.extend(results)
    
    if not all_results:
        return
    
    
    
    try:
        model = load_smi_ted(
            folder=SMITED_FOLDER,
            ckpt_filename=SMITED_CKPT_NAME
        )
        model.to(DEVICE)
        model.eval()
    except Exception as e:
        return
    
    
    unique_smiles = list(set([r['smiles'] for r in all_results]))
    
    smiles_features = encode_smiles_with_smited_safe(
        unique_smiles, model, BATCH_SIZE
    )
    
    if len(smiles_features) == 0:
        return
    
    
    ligand_to_features = {}
    
    for result in all_results:
        ligand_file = result['ligand_file']
        smiles = result['smiles']
        if smiles in smiles_features:
            ligand_to_features[ligand_file] = smiles_features[smiles]
    
    
    
    feature_path = os.path.join(OUTPUT_DIR, 'smiles_features.pt')
    torch.save(ligand_to_features, feature_path)
    
    
    loaded = torch.load(feature_path)
    sample_key = list(loaded.keys())[0]
    
    
    train_count = len([r for r in all_results if r['split'] == 'train'])
    val_count = len([r for r in all_results if r['split'] == 'val'])
    test_count = len([r for r in all_results if r['split'] == 'test'])
    
    print("\n" + "=" * 70)
    print("   features = torch.load('smiles_features.pt')")
    print("   emb = features['ligand_filename.sdf']  # tensor([768])")


if __name__ == "__main__":
    main()
