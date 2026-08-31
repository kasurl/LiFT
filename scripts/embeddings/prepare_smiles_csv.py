import os
import torch
import pandas as pd
from rdkit import Chem
from tqdm import tqdm
import pickle




DATA_ROOT = os.environ.get("CROSSDOCKED_DATA", "./crossdocked_pocket10") 



SPLIT_FILE = os.environ.get("CROSSDOCKED_SPLIT", "./split_by_name.pt") 


OUT_TRAIN = 'train_smiles.csv'
OUT_TEST = 'test_smiles.csv'
# ===========================================

def load_split_file(path):
    try:
        if path.endswith('.pt'):
            data = torch.load(path)
        elif path.endswith('.pkl'):
            with open(path, 'rb') as f:
                data = pickle.load(f)
        else:
            raise ValueError("Unsupported split format; expected .pt or .pkl")
        return data
    except Exception as e:
        return None

def extract_smiles_from_sdf(sdf_path):
    if not os.path.exists(sdf_path):
        return None
        
    
    suppl = Chem.SDMolSupplier(sdf_path, sanitize=True, removeHs=True)
    try:
        mol = next(suppl)
        if mol:
            
            return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    except:
        return None
    return None

def process_subset(subset_data, subset_name, root_dir):
    results = []
    
    
    
    
    
    for item in tqdm(subset_data):
        
        if isinstance(item, (list, tuple)):
            
            ligand_rel_path = item[1] 
            pocket_rel_path = item[0]
        else:
            
            ligand_rel_path = item
            pocket_rel_path = "N/A"

        
        full_ligand_path = os.path.join(root_dir, ligand_rel_path)
        
        
        smi = extract_smiles_from_sdf(full_ligand_path)
        
        if smi:
            
            if len(smi) > 5:
                results.append({
                    'smiles': smi,
                    'ligand_path': ligand_rel_path,
                    'pocket_path': pocket_rel_path,
                    'split': subset_name
                })
    
    return results

def main():
    
    split_data = load_split_file(SPLIT_FILE)
    if not split_data:
        return

    
    keys = split_data.keys()

    all_dfs = {}

    
    for mode in ['train', 'test']:
        if mode in split_data:
            subset_list = split_data[mode]
            
            # subset_list = subset_list[:100] 
            
            valid_list = process_subset(subset_list, mode, DATA_ROOT)
            
            
            if valid_list:
                df = pd.DataFrame(valid_list)
                save_name = OUT_TRAIN if mode == 'train' else OUT_TEST
                df.to_csv(save_name, index=False)
                
                
                print(df[['smiles', 'ligand_path']].head(2).to_markdown())
            else:
                pass


if __name__ == "__main__":
    main()
