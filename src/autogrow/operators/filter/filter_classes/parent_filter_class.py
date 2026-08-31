
from rdkit import Chem


class ParentFilter:
    
    def run_filter(self, mol: Chem.Mol) -> bool:
        raise NotImplementedError("Subclasses must implement run_filter")
    
    def load_molecule(self, molecule):
        if isinstance(molecule, str):
            return Chem.MolFromSmiles(molecule)
        return molecule
