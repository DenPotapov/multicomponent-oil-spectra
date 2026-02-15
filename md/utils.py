import os
import json
import base64
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import lmdb

from chem_utils import molecular_weight, atom_count

# Molecule groups per user mapping (macrocomposition-only)
MOLECULE_GROUPS: Dict[str, str] = {
    # naphtenes
    "cyclopentane": "naphtene",
    "cyclohexane": "naphtene",
    "cyclooctane": "naphtene",
    # paraffines
    "triacontane": "paraffine",
    "nonacosane": "paraffine",
    "tetracosane": "paraffine",
    "nonadecane": "paraffine",
    "nonane": "paraffine",
    "octane": "paraffine",
    "tetradecane": "paraffine",
    # aromatics + asphaltenes (merged)
    "perylene": "aromatic_asphaltene",
    "trimetphen": "aromatic_asphaltene",
    "pyrene": "aromatic_asphaltene",
    "phenanthrene": "aromatic_asphaltene",
    "dinaphtalene": "aromatic_asphaltene",
    "toluene": "aromatic_asphaltene",
    "asphaltene": "aromatic_asphaltene",
}

GROUP_NAMES = ["napthalene", "paraffine", "aromatic_asphaltene"]


def list_json_files(root_dir: str) -> List[str]:
    out: List[str] = []
    for r, _d, files in os.walk(root_dir):
        for f in files:
            if f.lower().endswith(".json"):
                out.append(os.path.join(r, f))
    out.sort()
    return out


def list_xvg_files(root_dir: str) -> List[str]:
    out: List[str] = []
    for r, _d, files in os.walk(root_dir):
        for f in files:
            if f.lower().endswith(".xvg") and '_' in os.path.basename(f) and not f.endswith('mean.xvg'):
                out.append(os.path.join(r, f))
    out.sort()
    return out


def parse_xvg(file_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Parse a .xvg file: returns (wavenumbers, intensities).
    Ignores comment/meta lines starting with '@' or '#'.
    Assumes two columns: x, y.
    """
    xs: List[float] = []
    ys: List[float] = []
    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("@") or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                x = float(parts[0])
                y = float(parts[1])
            except ValueError:
                continue
            xs.append(x)
            ys.append(y)
    x_arr = np.asarray(xs, dtype=np.float32)
    y_arr = np.asarray(ys, dtype=np.float32)
    return x_arr, y_arr


def resample_to_grid(x: np.ndarray, y: np.ndarray, grid: np.ndarray) -> np.ndarray:
    if x.ndim != 1 or y.ndim != 1:
        x = x.reshape(-1)
        y = y.reshape(-1)
    if x.size < 2:
        return np.zeros_like(grid, dtype=np.float32)
    # Clip grid to bounds for interpolation; fill outside with edge values
    y_interp = np.interp(grid, x, y, left=y[0], right=y[-1]).astype(np.float32)
    # Enforce non-negativity
    y_interp[y_interp < 0] = 0.0
    return y_interp


def load_smiles(smiles_path: Optional[str]) -> Dict[str, str]:
    if not smiles_path or not os.path.exists(smiles_path):
        return {}
    with open(smiles_path, "r") as f:
        return json.load(f)


def save_lmdb(df: pd.DataFrame, path: str) -> None:
    """Save DataFrame with numpy arrays to LMDB database."""
    # Ensure a clean LMDB file to avoid stale records/columns
    if os.path.exists(path):
        os.remove(path)
    lock_path = f"{path}-lock"
    if os.path.exists(lock_path):
        os.remove(lock_path)
    # Calculate map size based on estimated data size
    # Rough estimate: 1000 records * ~15KB each (spectra + metadata)
    map_size = 1000 * 1024 * 1024* 50  # 50GB initial size

    with lmdb.open(path, map_size=map_size, subdir=False) as env:
        with env.begin(write=True) as txn:
            # Store each row as a separate record
            for idx, row in df.iterrows():
                key = f"record_{idx:06d}".encode('utf-8')

                # Prepare data for serialization
                record_data = {}
                for col in df.columns:
                    value = row[col]
                    if col == 'ir_spectra' and hasattr(value, 'shape'):
                        # Store numpy array as base64-encoded bytes
                        record_data[col] = {
                            'type': 'numpy_array',
                            'dtype': str(value.dtype),
                            'shape': value.shape,
                            'data': base64.b64encode(value.tobytes()).decode('utf-8')
                        }
                    else:
                        # Store other data as-is
                        record_data[col] = value

                # Serialize to JSON
                value_bytes = json.dumps(record_data, default=str).encode('utf-8')
                txn.put(key, value_bytes)

            # Store metadata about the dataset
            metadata = {
                'num_records': len(df),
                'columns': list(df.columns),
                'dtypes': {col: str(df[col].dtype) for col in df.columns}
            }
            txn.put(b'__metadata__', json.dumps(metadata).encode('utf-8'))


def load_lmdb(path: str) -> pd.DataFrame:
    """Load DataFrame from LMDB database."""
    records = []

    with lmdb.open(path, readonly=True, subdir=False) as env:
        with env.begin() as txn:
            # Get metadata
            # metadata_bytes = txn.get(b'__metadata__')
            #   metadata = json.loads(metadata_bytes.decode('utf-8'))
            # num_records = metadata['num_records']
            for key, value in txn.cursor().iternext(keys=True):
                if key == b'__metadata__':
                    continue

                # Load all records
                record_data = json.loads(value.decode('utf-8'))
                # Deserialize numpy arrays
                for col, value in record_data.items():
                    if isinstance(value, dict) and value.get('type') == 'numpy_array':
                        dtype = np.dtype(value['dtype'])
                        shape = tuple(value['shape'])
                        # Decode base64 data back to bytes
                        array_bytes = base64.b64decode(value['data'])
                        array_data = np.frombuffer(array_bytes, dtype=dtype).reshape(shape)
                        record_data[col] = array_data

                records.append(record_data)

    return pd.DataFrame(records)


def compute_group_fractions_from_counts(counts: Dict[str, float]) -> Dict[str, float]:
    group_totals = {g: 0.0 for g in GROUP_NAMES}
    total = 0.0
    for mol, cnt in counts.items():
        group = MOLECULE_GROUPS.get(mol)
        if group == "naphtene":
            group = "napthalene"
        if group is None:
            continue
        group_totals[group] += float(cnt)
        total += float(cnt)
    if total <= 0:
        return {g: 0.0 for g in GROUP_NAMES}
    return {g: group_totals[g] / total for g in GROUP_NAMES}


def compute_group_fractions_from_counts_weighted(
    counts: Dict[str, float],
    weight_mode: str,
    smiles_map: Optional[Dict[str, str]] = None,
) -> Dict[str, float]:
    """Compute group fractions from counts with optional weighting.

    weight_mode: "molar" (counts), "mass" (counts * molecular weight),
                 "atom" (counts * atom count incl. H).
    """
    weight_mode = weight_mode.lower()
    smiles_map = smiles_map or {}
    group_totals = {g: 0.0 for g in GROUP_NAMES}
    total = 0.0
    for mol, cnt in counts.items():
        group = MOLECULE_GROUPS.get(mol)
        if group == "naphtene":
            group = "napthalene"
        if group is None:
            continue
        if weight_mode == "molar":
            w = 1.0
        elif weight_mode == "mass":
            w = molecular_weight(smiles_map.get(mol, ""))
        elif weight_mode == "atom":
            w = float(atom_count(smiles_map.get(mol, "")))
        else:
            w = 1.0
        if w <= 0.0:
            w = 1.0
        val = float(cnt) * float(w)
        group_totals[group] += val
        total += val
    if total <= 0:
        return {g: 0.0 for g in GROUP_NAMES}
    return {g: group_totals[g] / total for g in GROUP_NAMES}


def normalize_counts(counts: Dict[str, float], molecules: List[str]) -> np.ndarray:
    vec = np.array([float(counts.get(m, 0.0)) for m in molecules], dtype=np.float32)
    s = float(vec.sum())
    if s > 0:
        vec /= s
    return vec
