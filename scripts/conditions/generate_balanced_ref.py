import os
import re
import time
import json
import pandas as pd
import numpy as np
from Bio.PDB import PDBParser
from rdkit import Chem
from rdkit.Chem import Descriptors
from openai import OpenAI
from tqdm import tqdm

# ==========================================

# ==========================================
api_key = os.environ.get("LLM_API_KEY")
if not api_key:
    raise RuntimeError("Set LLM_API_KEY before running this script.")
client = OpenAI(api_key=api_key, base_url=os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1"))
MODEL_NAME = os.environ.get("LLM_MODEL", "gpt-4o")

# ==========================================

# ==========================================

import numpy as np
import os
import json
from sklearn.decomposition import PCA
from Bio.PDB import PDBParser
from rdkit import Chem
from rdkit.Chem import Descriptors
import io
import logging
from rdkit import rdBase, RDLogger


rdBase.LogToPythonLogger()
rdkit_logger = logging.getLogger('rdkit')

def check_smiles_with_error(smi):
    log_capture = io.StringIO()
    handler = logging.StreamHandler(log_capture)
    rdkit_logger.addHandler(handler)
    
    mol = Chem.MolFromSmiles(smi)
    
    rdkit_logger.removeHandler(handler)
    error_msg = log_capture.getvalue().strip()
    
    return mol, error_msg
# ==========================================

# ==========================================
def analyze_pocket_and_ligand(pdb_path, ref_smiles, output_dir="analysis_results"):
    parser = PDBParser(QUIET=True)
    try:
        target_id = os.path.basename(pdb_path).replace('.pdb', '')
        structure = parser.get_structure(target_id, pdb_path)
    except Exception as e:
        return None

    
    mol = Chem.MolFromSmiles(ref_smiles)
    if mol is None: return None
    mol_wt = Descriptors.MolWt(mol)
    heavy_atoms = mol.GetNumHeavyAtoms()

    wt_range_str = f"{max(100, int(mol_wt - 60))}-{int(mol_wt + 60)} Da"
    atom_range_str = f"{max(6, heavy_atoms - 4)}-{heavy_atoms + 4}"
    
    all_coords = np.array([atom.get_coord() for atom in structure.get_atoms()])
    if len(all_coords) == 0: return None
    center = np.mean(all_coords, axis=0)
    pca = PCA(n_components=3)
    pca.fit(all_coords)
    dims = np.sqrt(pca.explained_variance_) 
    aspect_ratio = max(dims) / min(dims) 
    shape_desc = "tunnel-like" if aspect_ratio > 2.0 else "oval" if aspect_ratio > 1.4 else "globular"

    
    hydrophobic_res = {'ALA', 'VAL', 'ILE', 'LEU', 'MET', 'PHE', 'TYR', 'TRP', 'PRO'}
    acidic_res = {'ASP', 'GLU'} 
    basic_res = {'ARG', 'LYS', 'HIS'} 
    metal_elements = {'ZN', 'MG', 'CA', 'FE', 'MN', 'CU'}
    
    anchors = {'acidic': [], 'basic': [], 'aromatic': [], 'hydrophobic': []}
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
        res_coords = np.array([a.get_coord() for a in residue.get_atoms()])
        if np.min(np.linalg.norm(res_coords - center, axis=1)) <= 8.0: 
            res_key = f"{res_name}{res_id}"
            if res_key in seen_residues: continue
            seen_residues.add(res_key)
            if res_name in acidic_res: 
                anchors['acidic'].append(res_key); net_charge -= 1
            elif res_name in basic_res: 
                anchors['basic'].append(res_key); net_charge += 1
            elif res_name in {'PHE', 'TYR', 'TRP'}: 
                anchors['aromatic'].append(res_key)
            elif res_name in hydrophobic_res: 
                anchors['hydrophobic'].append(res_key)

    
    charge_state = "positively charged" if net_charge > 1 else "negatively charged" if net_charge < -1 else "relatively neutral"
    metal_info = f"Metals in site: {', '.join(set(metals_found))}." if metals_found else "No catalytic metals."
    
    
    env_desc = (
        f"The binding pocket is {shape_desc} and {charge_state}. {metal_info} "
        f"CRITICAL: Within a 8.0 Angstrom local interaction shell, the following anchors are present: "
        f"Acidic (Asp/Glu): {anchors['acidic'][:3]}; "
        f"Basic (Arg/Lys/His): {anchors['basic'][:3]}; "
        f"Aromatic (Phe/Tyr/Trp): {anchors['aromatic'][:3]}."
    )

    flat_results = {
        "env_desc": env_desc,
        "wt_range": wt_range_str,
        "atom_range": atom_range_str,
        "target_id": target_id
    }

    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, f"{target_id}_detail.json"), 'w') as f:
            json.dump({"perception": flat_results, "raw_anchors": anchors, "charge": net_charge}, f, indent=4)

    return flat_results

# ==========================================

# ==========================================
import re
import time
from rdkit import Chem 
def kgd_repair_smiles(invalid_smi, reasoning_context, error_msg, max_retries=2):
    kgd_system = (
        "You are the 'KGD Repair Engine'. You fix SMILES based on specific parser error messages.\n"
        "### DIAGNOSTIC FEEDBACK:\n"
        f"The chemical parser reported this error: {error_msg}\n\n"
        "### REPAIR RULES:\n"
        "1. If 'unclosed ring' is reported, check your ring closure numbers (e.g., '1', '2') and ensure they all have pairs.\n"
        "2. If 'valence' is reported, fix the atom's bond count or add appropriate charges.\n"
        "3. Maintain the pharmacophore described in the reasoning.\n"
        "OUTPUT: Provide ONLY the repaired SMILES in <smiles></smiles> tags."
    )
    
    kgd_user = (
        f"Target Reasoning: {reasoning_context}\n"
        f"Broken SMILES: {invalid_smi}\n"
        "Please fix the error indicated in the diagnostic feedback."
    )

    messages = [
        {"role": "system", "content": kgd_system},
        {"role": "user", "content": kgd_user}
    ]

    for _ in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME, messages=messages, temperature=0.1, 
                max_tokens=200
            )
            raw_content = response.choices[0].message.content or ""
            repaired_match = re.search(r'<smiles>(.*?)</smiles>', raw_content, re.IGNORECASE)
            
            if repaired_match:
                repaired_smi = repaired_match.group(1).strip()
                
                if Chem.MolFromSmiles(repaired_smi) is not None:
                    return repaired_smi
        except Exception as e:
            time.sleep(1)
            
    return None 
# ==========================================

# ==========================================
def scaffold_hop_with_3d_prior(target_name, ref_smiles, pocket_features, max_retries=3):
    system_prompt = (
        "You are an expert computational chemist specializing in Structure-Based Drug Design (SBDD). "
        "Your goal is to perform scaffold hopping to design novel ligands that precisely complement the target's 3D environment.\n\n"
        
        "### STEP 1: POCKET-OF-THOUGHT (PoT) REASONING [CRITICAL]\n"
        "Before generating SMILES, you MUST provide a brief 'Reasoning' section (max 4 sentences). "
        "1. Explicitly explain your spatial reasoning strategy based on the 8.0Å anchors.\n"
        "2. **INTERACTION MAPPING**: You MUST specify which part of your proposed molecule (e.g., 'the secondary amine', 'the phenyl ring') corresponds to each anchor residue (e.g., 'to align with Asp102').\n"
        "3. Explain how the molecular topology (elongated, branched, or compact) fits the pocket's geometric shape.\n\n"

        "### STEP 2: MOLECULAR GENERATION REQUIREMENTS (BALANCED OPTIMIZATION)\n"
        "1. **Pharmacophore Retention**: Retain the essential pharmacophoric features of the reference while innovating the scaffold to ensure high binding affinity.\n"
        "2. **Balanced Maximization**: Explicitly optimize BOTH drug-likeness (QED > 0.6, SA < 3.0) AND theoretical binding affinity (e.g., highly negative Vina/Gnina scores). "
        "CRITICALLY: You must also optimize Ligand Efficiency (binding energy per heavy atom). To achieve this, do NOT artificially inflate the molecular size just to accumulate weak van der Waals forces. Every heavy atom must count.\n"
        "3. **Realism & Safety**: Ensure the molecule maintains highly realistic 3D geometry without internal steric clashes or absurdly twisted bond lengths. "
        "Strictly avoid Pan-Assay Interference Compounds (PAINS) and reactive/toxic groups.\n"
        "4. **GRAMMAR & SYNTAX**: The SMILES must be strictly valid. Ensure all ring closures (numbers) are perfectly paired, "
        "do not generate fake aromatic rings (Kekulization), and ensure no atom exceeds its maximum allowed valence.\n\n"
        
        "### OUTPUT FORMAT:\n"
        "Your response must follow this EXACT structure:\n"
        "[Reasoning] Your spatial reasoning analysis here...\n"
        "<smiles>SMILES_1</smiles>\n"
        "<smiles>SMILES_2</smiles>\n"
        "<smiles>SMILES_3</smiles>"
    )
    
    user_prompt = (
        f"Target ID: {target_name}\n\n"
        f"【3D Local Environment Analysis (8.0Å Interaction Shell)】\n"
        f"- Description: {pocket_features['env_desc']}\n"
        f"【Physical Boundary Constraints】\n"
        f"- Target Molecular Weight: {pocket_features['wt_range']}\n"
        f"- Heavy Atom Count: {pocket_features['atom_range']}\n\n"
        f"【Reference Ligand Pattern (Ground Truth)】\n"
        f"SMILES: {ref_smiles}\n\n"
        "CRITICAL INSTRUCTION: The Reference Ligand is known to bind effectively; "
        "your PoT should explain how to enhance its existing interactions rather than fundamentally deleting "
        "its core scaffolds unless there is a severe spatial clash.\n\n"
        "Now, perform Step 1 (PoT Reasoning) and Step 2 (Generation) to provide 3 optimized candidates."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]


    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME, 
                messages=messages, 
                temperature=0.7, 
                max_tokens=1500
            )
            raw_content = response.choices[0].message.content or ""
            
            
            reasoning_match = re.search(r'\[Reasoning\](.*?)(?=<smiles>|$)', raw_content, re.S | re.I)
            reasoning_text = reasoning_match.group(1).strip() if reasoning_match else "No explicit reasoning captured."
            
            
            smiles_candidates = re.findall(r'<smiles>(.*?)</smiles>', raw_content, re.IGNORECASE | re.DOTALL)
            
            if not smiles_candidates:
                continue
                
            valid_smiles_list = []
            for smi in smiles_candidates:
                smi = smi.strip().replace("SMILES:", "").strip() 
                
                
                mol, error_info = check_smiles_with_error(smi)
        
                if mol is not None:
                    valid_smiles_list.append(smi)
                else:
                    
                    repaired_smi = kgd_repair_smiles(smi, reasoning_text, error_info)
                    
                    if repaired_smi:
                        valid_smiles_list.append(repaired_smi)
                    else:
                        pass
            
            
            if len(valid_smiles_list) > 0:
                
                print(f"💡 [PoT Reasoning] {target_name}:")
                print(f"   {reasoning_text[:150]}...") 
                
                return valid_smiles_list, reasoning_text
            

        except Exception as e:
            time.sleep(1.5)
            
    return None, "All attempts failed to generate valid SMILES."


# ==========================================

# ==========================================
def run_stage1_pipeline():
    base_dir = os.environ.get("LIFT_TEST_DIR", "./processed_crossdocked/test")
    csv_path = os.environ.get("LIFT_TEST_SMILES_CSV", "test_smiles.csv") 
    
    df = pd.read_csv(csv_path)
    
    test_df = df
    
    results = {}
    output_file = os.path.join(os.environ.get("LIFT_CONDITIONS_DIR", "./stage1"), "balanced-ref.json")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    
    for index, row in tqdm(test_df.iterrows(), total=len(test_df)):
        
        original_filename = row['pocket_path'].split('/')[-1]
        fixed_filename = original_filename.replace('_', '-')
        pocket_pdb_path = os.path.join(base_dir, fixed_filename)
        target_id = fixed_filename.replace('.pdb', '')
        
        
        pocket_features = analyze_pocket_and_ligand(pocket_pdb_path, row['smiles'])
        
        if not pocket_features:
            continue
            
        gen_smiles_list, pot_reasoning = scaffold_hop_with_3d_prior(target_id, row['smiles'], pocket_features)
        
        if gen_smiles_list:
            
            results[target_id] = {
                "reference": row['smiles'],
                "generated": gen_smiles_list,
                "pot_reasoning": pot_reasoning,  
                "perception_log": pocket_features['env_desc'],
                "target_wt": pocket_features['wt_range']
            }
            with open(output_file, 'w') as f:
                json.dump(results, f, indent=4)
    

if __name__ == "__main__":
    run_stage1_pipeline()