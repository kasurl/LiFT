import io
import random
import warnings
import torch
import webdataset as wds

from pathlib import Path
from torch.utils.data import Dataset

from src.data.data_utils import TensorDict, collate_entity
from src.constants import WEBDATASET_SHARD_SIZE, WEBDATASET_VAL_SIZE


class ProcessedLigandPocketDataset(Dataset):
    def __init__(self, pt_path, ligand_transform=None, pocket_transform=None,
                 catch_errors=False, smiles_embeddings_path=None):
        self.ligand_transform = ligand_transform
        self.pocket_transform = pocket_transform
        self.catch_errors = catch_errors
        self.pt_path = pt_path

        self.data = torch.load(pt_path)

        # add number of nodes for convenience
        for entity in ['ligands', 'pockets']:
            self.data[entity]['size'] = torch.tensor([len(x) for x in self.data[entity]['x']])
            self.data[entity]['n_bonds'] = torch.tensor([len(x) for x in self.data[entity]['bond_one_hot']])
        
        
        self.smiles_embeddings = None
        self.smiles_by_basename = {}
        self.smiles_dim = 768
        self.use_smiles_features = False
        
        if smiles_embeddings_path is not None:
            try:
                self.smiles_embeddings = torch.load(smiles_embeddings_path)
                if not self.smiles_embeddings:
                    raise ValueError("SMILES embedding dictionary is empty")
                self.smiles_by_basename = {
                    Path(str(key)).name: value
                    for key, value in self.smiles_embeddings.items()
                }
                self.smiles_dim = next(iter(self.smiles_embeddings.values())).shape[-1]
                self.use_smiles_features = True
            except Exception as e:
                raise RuntimeError(
                    f"Could not load SMI-TED embeddings from {smiles_embeddings_path}"
                ) from e
        
        
        self.smiles_match_count = 0
        self.smiles_miss_count = 0
        
        self.strict_smiles_mode = True  
        
        if self.use_smiles_features and self.strict_smiles_mode:
            self._filter_samples_with_smiles()
    
    def _filter_samples_with_smiles(self):
        
        
        feature_basename_set = set(self.smiles_by_basename)
        
        
        valid_indices = []
        total = len(self.data['ligands']['name'])
        
        for idx in range(total):
            ligand_name = self.data['ligands']['name'][idx]
            
            
            if '_' in ligand_name:
                core_name = ligand_name.split('_', 1)[1]
            else:
                core_name = ligand_name
            
            core_name_underscore = core_name.replace('-', '_')
            
            
            if core_name_underscore in feature_basename_set:
                valid_indices.append(idx)
            
            
            if (idx + 1) % 10000 == 0:
                pass
        
        
        original_size = len(self.data['ligands']['name'])
        for key in self.data['ligands'].keys():
            self.data['ligands'][key] = [self.data['ligands'][key][i] for i in valid_indices]
        for key in self.data['pockets'].keys():
            self.data['pockets'][key] = [self.data['pockets'][key][i] for i in valid_indices]
        
        new_size = len(self.data['ligands']['name'])
        filtered_out = original_size - new_size
        

    def __len__(self):
        return len(self.data['ligands']['name'])

    def __getitem__(self, idx):
        data = {}
        data['ligand'] = {key: val[idx] for key, val in self.data['ligands'].items()}
        data['pocket'] = {key: val[idx] for key, val in self.data['pockets'].items()}
        
        
        if self.use_smiles_features:
            ligand_name = self.data['ligands']['name'][idx]
            smiles_emb = None
            
            
            
            
            
            
            if '_' in ligand_name:
                core_name = ligand_name.split('_', 1)[1]  # 'yyy-zzz-docked-N.sdf'
            else:
                core_name = ligand_name
            
            
            core_name_underscore = core_name.replace('-', '_')  # 'yyy_zzz_docked_N.sdf'
            
            
            smiles_emb = self.smiles_by_basename.get(core_name_underscore)
            if smiles_emb is None:
                smiles_emb = self.smiles_by_basename.get(core_name)
            if smiles_emb is not None:
                self.smiles_match_count += 1
            
            if smiles_emb is None:
                
                self.smiles_miss_count += 1  
                
                
                if self.smiles_miss_count <= 10:
                    warnings.warn(
                        f"Missing SMILES embedding for {ligand_name}; using zeros"
                    )
                elif self.smiles_miss_count == 11:
                    pass
                
                smiles_emb = torch.zeros(self.smiles_dim)
            
            
            total = self.smiles_match_count + self.smiles_miss_count
            if total % 100 == 0 and total > 0:
                match_rate = 100 * self.smiles_match_count / total
            
            
            if smiles_emb.dim() == 2 and smiles_emb.size(0) == 1:
                smiles_emb = smiles_emb.squeeze(0)  # (1, 768) -> (768,)
            
            data['smiles_embedding'] = smiles_emb  
        else:
            
            data['smiles_embedding'] = None
        
        try:
            if self.ligand_transform is not None:
                data['ligand'] = self.ligand_transform(data['ligand'])
            if self.pocket_transform is not None:
                data['pocket'] = self.pocket_transform(data['pocket'])
        except (RuntimeError, ValueError) as e:
            if self.catch_errors:
                warnings.warn(f"{type(e).__name__}('{e}') in data transform. "
                              f"Returning random item instead")
                # replace bad item with a random one
                rand_idx = random.randint(0, len(self) - 1)
                return self[rand_idx]
            else:
                raise e
        return data

    @staticmethod
    def collate_fn(batch_pairs, ligand_transform=None):

        out = {}
        for entity in ['ligand', 'pocket']:
            batch = [x[entity] for x in batch_pairs]

            if entity == 'ligand' and ligand_transform is not None:
                max_size = max(x['size'].item() for x in batch)
                batch = [ligand_transform(x, max_size=max_size) for x in batch]

            out[entity] = TensorDict(**collate_entity(batch))
        
        
        smiles_embs = [x['smiles_embedding'] for x in batch_pairs]
        
        if smiles_embs[0] is not None:
            
            
            out['smiles_embedding'] = torch.stack(smiles_embs, dim=0)  # (Batch, 768)
        else:
            out['smiles_embedding'] = None

        return out


class ClusteredDataset(ProcessedLigandPocketDataset):
    def __init__(self, pt_path, ligand_transform=None, pocket_transform=None,
                 catch_errors=False, smiles_embeddings_path=None):
        super().__init__(pt_path, ligand_transform, pocket_transform, catch_errors, 
                         smiles_embeddings_path)
        self.clusters = list(self.data['clusters'].values())

    def __len__(self):
        return len(self.clusters)

    def __getitem__(self, cidx):
        cluster_inds = self.clusters[cidx]
        idx = random.choice(cluster_inds)
        return super().__getitem__(idx)

class DPODataset(ProcessedLigandPocketDataset):
    def __init__(self, pt_path, ligand_transform=None, pocket_transform=None,
                 catch_errors=False, smiles_embeddings_path=None):
        self.ligand_transform = ligand_transform
        self.pocket_transform = pocket_transform
        self.catch_errors = catch_errors
        self.pt_path = pt_path

        self.data = torch.load(pt_path)

        if not 'pockets' in self.data:
            self.data['pockets'] = self.data['pockets_w']
        if not 'ligands' in self.data:
            self.data['ligands'] = self.data['ligands_w']

        if (
            len(self.data["ligands"]["name"])
            != len(self.data["ligands_l"]["name"])
            != len(self.data["pockets"]["name"])
        ):
            raise ValueError(
                "Error while importing DPO Dataset: Number of ligands winning, ligands losing and pockets must be the same"
            )

        # add number of nodes for convenience
        for entity in ['ligands', 'ligands_l', 'pockets']:
            self.data[entity]['size'] = torch.tensor([len(x) for x in self.data[entity]['x']])
            self.data[entity]['n_bonds'] = torch.tensor([len(x) for x in self.data[entity]['bond_one_hot']])
        
        
        self.smiles_embeddings = None
        self.use_smiles_features = False
        
        if smiles_embeddings_path is not None:
            try:
                self.smiles_embeddings = torch.load(smiles_embeddings_path)
                self.use_smiles_features = True
            except Exception as e:
                raise RuntimeError(
                    f"Could not load SMI-TED embeddings from {smiles_embeddings_path}"
                ) from e

    def __len__(self):
        return len(self.data["ligands"]["name"])

    def __getitem__(self, idx):
        data = {}
        data['ligand'] = {key: val[idx] for key, val in self.data['ligands'].items()}
        data['ligand_l'] = {key: val[idx] for key, val in self.data['ligands_l'].items()}
        data['pocket'] = {key: val[idx] for key, val in self.data['pockets'].items()}
        
        
        if self.use_smiles_features:
            def get_smiles_emb(ligand_name):
                smiles_emb = None
                possible_keys = [
                    ligand_name,
                    str(ligand_name),
                    Path(ligand_name).stem,
                    Path(ligand_name).name,
                ]
                for key in possible_keys:
                    if key in self.smiles_embeddings:
                        smiles_emb = self.smiles_embeddings[key]
                        break
                if smiles_emb is None:
                    smiles_emb = torch.zeros(1, 768)
                if smiles_emb.dim() == 1:
                    smiles_emb = smiles_emb.unsqueeze(0)
                return smiles_emb
            
            data['smiles_embedding'] = get_smiles_emb(self.data['ligands']['name'][idx])
            data['smiles_embedding_l'] = get_smiles_emb(self.data['ligands_l']['name'][idx])
        else:
            data['smiles_embedding'] = None
            data['smiles_embedding_l'] = None
        
        try:
            if self.ligand_transform is not None:
                data['ligand'] = self.ligand_transform(data['ligand'])
                data['ligand_l'] = self.ligand_transform(data['ligand_l'])
            if self.pocket_transform is not None:
                data['pocket'] = self.pocket_transform(data['pocket'])
        except (RuntimeError, ValueError) as e:
            if self.catch_errors:
                warnings.warn(f"{type(e).__name__}('{e}') in data transform. "
                              f"Returning random item instead")
                # replace bad item with a random one
                rand_idx = random.randint(0, len(self) - 1)
                return self[rand_idx]
            else:
                raise e
        return data
    
    @staticmethod
    def collate_fn(batch_pairs, ligand_transform=None):

        out = {}
        for entity in ['ligand', 'ligand_l', 'pocket']:
            batch = [x[entity] for x in batch_pairs]

            if entity in ['ligand', 'ligand_l'] and ligand_transform is not None:
                max_size = max(x['size'].item() for x in batch)
                batch = [ligand_transform(x, max_size=max_size) for x in batch]

            out[entity] = TensorDict(**collate_entity(batch))
        
        
        def collate_smiles(key):
            smiles_embs = [x[key] for x in batch_pairs]
            if smiles_embs[0] is not None:
                max_seq_len = max(emb.size(0) for emb in smiles_embs)
                batch_size = len(smiles_embs)
                smiles_dim = smiles_embs[0].size(-1)
                
                padded_embs = torch.zeros(batch_size, max_seq_len, smiles_dim)
                attention_mask = torch.zeros(batch_size, max_seq_len)
                
                for i, emb in enumerate(smiles_embs):
                    seq_len = emb.size(0)
                    padded_embs[i, :seq_len] = emb
                    attention_mask[i, :seq_len] = 1
                
                return padded_embs, attention_mask
            return None, None
        
        out['smiles_embedding'], out['attention_mask'] = collate_smiles('smiles_embedding')
        out['smiles_embedding_l'], out['attention_mask_l'] = collate_smiles('smiles_embedding_l')

        return out

class ProteinLigandWebDataset(wds.WebDataset):
    @staticmethod
    def collate_fn(batch_pairs, ligand_transform=None):
        return ProcessedLigandPocketDataset.collate_fn(batch_pairs, ligand_transform)


def wds_decoder(key, value):
    return torch.load(io.BytesIO(value))


def preprocess_wds_item(data):
    out = {}
    for entity in ['ligand', 'pocket']:
        out[entity] = data['pt'][entity]
        for attr in ['size', 'n_bonds']:
            if torch.is_tensor(out[entity][attr]):
                assert len(out[entity][attr]) == 0
                out[entity][attr] = 0

    return out


def get_wds(data_path, stage, ligand_transform=None, pocket_transform=None):
    current_data_dir = Path(data_path, stage)
    shards = sorted(current_data_dir.glob('shard-?????.tar'), key=lambda s: int(s.name.split('-')[-1].split('.')[0]))
    min_shard = min(shards).name.split('-')[-1].split('.')[0]
    max_shard = max(shards).name.split('-')[-1].split('.')[0]
    total_size = (int(max_shard) - int(min_shard) + 1) * WEBDATASET_SHARD_SIZE if stage == 'train' else WEBDATASET_VAL_SIZE

    url = f'{data_path}/{stage}/shard-{{{min_shard}..{max_shard}}}.tar'
    ligand_transform_wrapper = lambda _data: _data
    pocket_transform_wrapper = lambda _data: _data

    if ligand_transform is not None:
        def ligand_transform_wrapper(_data):
            _data['pt']['ligand'] = ligand_transform(_data['pt']['ligand'])
            return _data
        
    if pocket_transform is not None:
        def pocket_transform_wrapper(_data):
            _data['pt']['pocket'] = pocket_transform(_data['pt']['pocket'])
            return _data

    return (
        ProteinLigandWebDataset(url, nodesplitter=wds.split_by_node)
        .decode(wds_decoder)
        .map(ligand_transform_wrapper)
        .map(pocket_transform_wrapper)
        .map(preprocess_wds_item)
        .with_length(total_size)
    )
