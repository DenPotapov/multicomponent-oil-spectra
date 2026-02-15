from typing import Tuple

try:
    from rdkit import Chem
    from rdkit.Chem.rdchem import HybridizationType
    from rdkit.Chem import rdMolDescriptors
except Exception:  # rdkit optional at import time
    Chem = None
    HybridizationType = None
    rdMolDescriptors = None


def sp_hybrid_counts(smiles: str) -> Tuple[int, int]:
    """Return (#sp3 carbons, #sp2 carbons) for the molecule.
    Requires RDKit. If RDKit unavailable or parsing fails, returns (0, 0).
    """
    if Chem is None:
        return 0, 0
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0, 0
    n_sp3 = 0
    n_sp2 = 0
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 6:
            continue
        hyb = atom.GetHybridization()
        if hyb == HybridizationType.SP3:
            n_sp3 += 1
        elif hyb == HybridizationType.SP2:
            n_sp2 += 1
    return n_sp3, n_sp2


def molecular_weight(smiles: str) -> float:
    """Return molecular weight (Exact) from SMILES using RDKit.
    If RDKit unavailable or parsing fails, returns 0.0.
    """
    if Chem is None or rdMolDescriptors is None:
        return 0.0
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0.0
    try:
        return float(rdMolDescriptors.CalcExactMolWt(mol))
    except Exception:
        return 0.0


def atom_count(smiles: str) -> int:
    """Return total atom count (including hydrogens) from SMILES using RDKit.
    If RDKit unavailable or parsing fails, returns 0.
    """
    if Chem is None:
        return 0
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0
    try:
        mol_h = Chem.AddHs(mol)
        return int(mol_h.GetNumAtoms())
    except Exception:
        return 0
