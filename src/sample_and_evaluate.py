import argparse
import sys
import yaml
import torch
import numpy as np
import pickle
import json
from argparse import Namespace

from pathlib import Path

basedir = Path(__file__).resolve().parent.parent
sys.path.append(str(basedir))

from src import utils
from src.utils import dict_to_namespace, namespace_to_dict
from src.analysis.visualization_utils import mols_to_pdbfile, mol_as_pdb
from src.data.data_utils import TensorDict, Residues
from src.data.postprocessing import process_all
from src.model.lightning import DrugFlow
from src.sbdd_metrics.evaluation import compute_all_metrics_drugflow

from tqdm import tqdm


def combine(base_args, override_args):
    assert not isinstance(base_args, dict)
    assert not isinstance(override_args, dict)

    arg_dict = base_args.__dict__
    for key, value in override_args.__dict__.items():
        if key not in arg_dict or arg_dict[key] is None:  # parameter not provided previously
            print(f"Add parameter {key}: {value}")
            arg_dict[key] = value
        elif isinstance(value, Namespace):
            arg_dict[key] = combine(arg_dict[key], value)
        else:
            print(f"Replace parameter {key}: {arg_dict[key]} -> {value}")
            arg_dict[key] = value
    return base_args


def path_to_str(input_dict):
    for key, value in input_dict.items():
        if isinstance(value, dict):
            input_dict[key] = path_to_str(value)
        else:
            input_dict[key] = str(value) if isinstance(value, Path) else value
    return input_dict


def get_sample_resume_state(samples_dir, ligand_names, target_count):
    """Return occupied output indices and remaining sample counts per target."""
    occupied_indices = {}
    missing_counts = []

    for name in ligand_names:
        clean_name = name.replace('.sdf', '')
        target_dir = Path(samples_dir, clean_name)
        existing_indices = []

        if target_dir.exists():
            for path in target_dir.glob('*_ligand.sdf'):
                try:
                    existing_indices.append(int(path.name.split('_', 1)[0]))
                except ValueError:
                    continue

        occupied_indices[clean_name] = set(existing_indices)
        missing_counts.append(max(target_count - len(existing_indices), 0))

    return occupied_indices, missing_counts


def sample(cfg, model_params, samples_dir, job_id=0, n_jobs=1):
    print('Sampling...')
    model = DrugFlow.load_from_checkpoint(cfg.checkpoint, map_location=cfg.device, strict=False,
                                          **model_params)
    model.setup(stage='fit' if cfg.set == 'train' else cfg.set)
    model.eval().to(cfg.device)

    dataloader = getattr(model, f'{cfg.set}_dataloader')()
    print(f'Real batch size is {dataloader.batch_size * cfg.n_samples}')

    sample_indices = {}
    for i, data in enumerate(tqdm(dataloader)):
        if i % n_jobs != job_id:
            print(f'Skipping batch {i}')
            continue

        
        
        ligand_names = data['ligand'].get('name', [])
        if len(ligand_names) > 0:
            occupied_indices, missing_counts = get_sample_resume_state(
                samples_dir, ligand_names, cfg.n_samples
            )
            sample_indices.update(occupied_indices)
            if all(count == 0 for count in missing_counts):
                continue
        else:
            missing_counts = [cfg.n_samples]
        batch_n_samples = max(missing_counts, default=cfg.n_samples)

        new_data = {
            'ligand': TensorDict(**data['ligand']).to(cfg.device),
            'pocket': Residues(**data['pocket']).to(cfg.device),
        }
        if 'smiles_embedding' in data:
            smiles_embedding = data['smiles_embedding']
            new_data['smiles_embedding'] = (
                smiles_embedding.to(cfg.device) if smiles_embedding is not None else None
            )
        try:
            rdmols, rdpockets, names = model.sample(
                data=new_data,
                n_samples=batch_n_samples,
                num_nodes=("ground_truth" if cfg.sample_with_ground_truth_size else None),
                smiles_embedding=new_data.get('smiles_embedding', None),
            )
        except Exception as e:
            if cfg.set == 'train':
                names = data['ligand']['name']
                print(f'Failed to sample for {names}: {e}')
                continue
            else:
                raise e

        for mol, pocket, name in zip(rdmols, rdpockets, names):
            name = name.replace('.sdf', '')
            occupied = sample_indices.setdefault(name, set())
            if len(occupied) >= cfg.n_samples:
                continue
            idx = next(i for i in range(cfg.n_samples) if i not in occupied)
            output_dir = Path(samples_dir, name)
            
            

            if cfg.postprocess:
                mol = process_all(mol, largest_frag=True, adjust_aromatic_Ns=True, relax_iter=0)

            try:
                
                if mol is None or mol.GetNumAtoms() == 0:
                    continue
                
                
                current_prop_name = "none" 
                atom_props = list(mol.GetAtoms()[0].GetPropsAsDict().keys())
                
                if len(atom_props) > 0:
                    for p in atom_props:
                        
                        vals = [a.GetDoubleProp(p) for a in mol.GetAtoms() if a.HasProp(p)]
                        if vals:
                            mol.SetDoubleProp(p, np.mean(vals))
                    current_prop_name = atom_props[0] 

                
                output_dir.mkdir(parents=True, exist_ok=True)

                
                out_pdb_path = output_dir / f'{idx}_ligand_{current_prop_name}.pdb'
                
                
                bf = current_prop_name if current_prop_name != "none" else None
                mol_as_pdb(mol, out_pdb_path, bfactor=bf)

                out_sdf_path = output_dir / f'{idx}_ligand.sdf'
                pocket_pdb_path = output_dir / f'{idx}_pocket.pdb'
                
                utils.write_sdf_file(out_sdf_path, [mol])
                mols_to_pdbfile([pocket], pocket_pdb_path)

                
                occupied.add(idx)
                
            except Exception as e:
                
                
                continue


def evaluate(cfg, model_params, samples_dir):
    print('Evaluation...')
    data, table_detailed, table_aggregated = compute_all_metrics_drugflow(
        in_dir=samples_dir,
        gnina_path=model_params['train_params'].gnina,
        reduce_path=cfg.reduce,
        reference_smiles_path=Path(model_params['train_params'].datadir, 'train_smiles.npy'),
        n_samples=cfg.n_samples,
        exclude_evaluators=getattr(cfg, 'exclude_evaluators', None) or [],
    )
    with open(Path(samples_dir, 'metrics_data.pkl'), 'wb') as f: 
        pickle.dump(data, f)
    table_detailed.to_csv(Path(samples_dir, 'metrics_detailed.csv'), index=False)
    table_aggregated.to_csv(Path(samples_dir, 'metrics_aggregated.csv'), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=str, required=True)
    p.add_argument('--job_id', type=int, default=0, help='Job ID')
    p.add_argument('--n_jobs', type=int, default=1, help='Number of jobs')
    args = p.parse_args()

    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)
        cfg = dict_to_namespace(cfg)

    utils.set_deterministic(seed=cfg.seed)
    utils.disable_rdkit_logging()

    model_params = torch.load(cfg.checkpoint, map_location=cfg.device)['hyper_parameters']
    if 'model_args' in cfg:
        ckpt_args = dict_to_namespace(model_params)
        model_params = combine(ckpt_args, cfg.model_args).__dict__

    ckpt_path = Path(cfg.checkpoint)
    ckpt_name = ckpt_path.parts[-1].split('.')[0]
    n_steps = model_params['eval_params'].n_sampling_steps
    samples_dir = Path(cfg.sample_outdir, cfg.set, f'{ckpt_name}_T={n_steps}')
    assert cfg.set in {'val', 'test', 'train'}
    samples_dir.mkdir(parents=True, exist_ok=True)

    # Keep provenance next to generated SDF/PDB files.  This is deliberately a
    # small JSON file so sample archives remain useful even when the checkpoint
    # and semantic-condition archive are distributed separately.
    train_params = model_params.get('train_params')
    if isinstance(train_params, dict):
        condition_embedding = train_params.get('test_smiles_embeddings_path', '')
    else:
        condition_embedding = getattr(train_params, 'test_smiles_embeddings_path', '')

    manifest = {
        'method': 'LiFT',
        'checkpoint': str(ckpt_path),
        'checkpoint_name': ckpt_name,
        'dataset_split': str(cfg.set),
        'n_samples_per_target': int(cfg.n_samples),
        'n_sampling_steps': int(n_steps),
        'seed': int(cfg.seed),
        'sample_with_ground_truth_size': bool(cfg.sample_with_ground_truth_size),
        'postprocess': bool(cfg.postprocess),
        'evaluate': bool(cfg.evaluate),
        'condition_embedding': str(condition_embedding or ''),
        'job_id': int(args.job_id),
        'n_jobs': int(args.n_jobs),
    }
    with open(Path(samples_dir, 'sample_manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)

    # save configs
    with open(Path(samples_dir, 'model_params.yaml'), 'w') as f:
        yaml.dump(path_to_str(namespace_to_dict(model_params)), f)
    with open(Path(samples_dir, 'sampling_params.yaml'), 'w') as f:
        yaml.dump(path_to_str(namespace_to_dict(cfg)), f)

    if cfg.sample:
        sample(cfg, model_params, samples_dir, job_id=args.job_id, n_jobs=args.n_jobs)

    if cfg.evaluate:
        assert args.job_id == 0 and args.n_jobs == 1, 'Evaluation is not parallelised on GPU machines'
        evaluate(cfg, model_params, samples_dir)
