#!/usr/bin/env python3
import os
import json
import argparse
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from pathlib import Path
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import savgol_filter

from utils import load_lmdb, MOLECULE_GROUPS
from chem_utils import sp_hybrid_counts


def moving_average(arr: np.ndarray, window: int = 9) -> np.ndarray:
    if window <= 1:
        return arr
    pad = window // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def _ensure_odd_window(window: int) -> int:
    w = max(1, int(window))
    if w % 2 == 0:
        w += 1
    return w


def smooth_signal(
    arr: np.ndarray,
    filter_name: str,
    window: int,
    sigma: float,
    polyorder: int,
) -> np.ndarray:
    if filter_name == "none" or window <= 1:
        return arr.astype(np.float32, copy=False)
    if filter_name == "moving_average":
        return moving_average(arr, window=window)
    if filter_name == "gaussian":
        sig = float(sigma) if sigma > 0.0 else max(float(window) / 6.0, 1e-6)
        return gaussian_filter1d(arr.astype(np.float32), sigma=sig, mode="nearest").astype(np.float32)
    if filter_name == "median":
        w = _ensure_odd_window(window)
        return median_filter(arr.astype(np.float32), size=w, mode="nearest").astype(np.float32)
    if filter_name == "savgol":
        w = _ensure_odd_window(window)
        po = min(int(polyorder), w - 1)
        po = max(po, 0)
        return savgol_filter(arr.astype(np.float32), window_length=w, polyorder=po, mode="nearest").astype(np.float32)
    raise ValueError(f"Unknown filter_name: {filter_name}")


def normalize_spectra_matrix(S: np.ndarray, mode: str) -> np.ndarray:
    """Normalize each spectrum (row-wise) according to mode.
    Modes: 'none', 'l2', 'max', 'area', 'median'.
    """
    if mode == "none":
        return S
    S = S.astype(np.float32, copy=True)
    eps = 1e-12
    if mode == "l2":
        scales = np.sqrt(np.sum(S * S, axis=1, keepdims=True)) + eps
    elif mode == "max":
        scales = np.max(S, axis=1, keepdims=True) + eps
    elif mode == "area":
        scales = np.sum(S, axis=1, keepdims=True) + eps
    elif mode == "median":
        scales = np.median(S, axis=1, keepdims=True) + eps
    else:
        return S
    S /= scales
    return S


def build_design_matrix(df: pd.DataFrame, molecules: List[str], normalise: bool = False) -> np.ndarray:
    rows = []
    for cj in df["counts_json"].tolist():
        counts = json.loads(cj)
        vec = np.array([float(counts.get(m, 0.0)) for m in molecules], dtype=np.float32)
        if normalise:
            s = float(vec.sum())
            if s > 0:
                vec /= s
        rows.append(vec)
    return np.stack(rows, axis=0)


def fit_fingerprints_nnls(
    C: np.ndarray,
    S: np.ndarray,
    smooth_filter: str = "moving_average",
    smooth_window: int = 9,
    smooth_sigma: float = 0.0,
    smooth_polyorder: int = 2,
    fit_l2: float = 0.0,
) -> np.ndarray:
    N, M = C.shape
    N2, L = S.shape
    assert N == N2
    F = np.zeros((M, L), dtype=np.float32)
    C_base = C.astype(np.float32)
    if fit_l2 > 0.0:
        eye = np.float32(np.sqrt(float(fit_l2))) * np.eye(M, dtype=np.float32)
        zeros = np.zeros(M, dtype=np.float32)
    for j in range(L):
        s = S[:, j]
        if fit_l2 > 0.0:
            A = np.vstack([C_base, eye])
            b = np.concatenate([s.astype(np.float32), zeros], axis=0)
        else:
            A = C_base
            b = s
        sol, _ = nnls(A, b)
        F[:, j] = sol.astype(np.float32)
    for m in range(M):
        F[m, :] = smooth_signal(
            F[m, :],
            filter_name=smooth_filter,
            window=smooth_window,
            sigma=smooth_sigma,
            polyorder=smooth_polyorder,
        )
        F[m, :] = np.clip(F[m, :], 0.0, None)
    return F


def bootstrap_fingerprints(
    C: np.ndarray,
    S: np.ndarray,
    B: int = 20,
    smooth_filter: str = "moving_average",
    smooth_window: int = 9,
    smooth_sigma: float = 0.0,
    smooth_polyorder: int = 2,
    fit_l2: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    M = C.shape[1]
    L = S.shape[1]
    Fs = np.zeros((B, M, L), dtype=np.float32)
    rng = np.random.default_rng(42)
    N = C.shape[0]
    for b in range(B):
        idx = rng.integers(0, N, size=N)
        Cb = C[idx]
        Sb = S[idx]
        Fb = fit_fingerprints_nnls(
            Cb,
            Sb,
            smooth_filter=smooth_filter,
            smooth_window=smooth_window,
            smooth_sigma=smooth_sigma,
            smooth_polyorder=smooth_polyorder,
            fit_l2=fit_l2,
        )
        Fs[b] = Fb
    F_mean = np.mean(Fs, axis=0)
    F_std = np.std(Fs, axis=0, ddof=1)
    return F_mean, F_std


def compute_molecule_sp_counts(smiles_map: Dict[str, str], molecules: List[str]) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for m in molecules:
        smi = smiles_map.get(m, "") if smiles_map else ""
        sp3, sp2 = sp_hybrid_counts(smi) if smi else (0, 0)
        out[m] = {"sp3_c": int(sp3), "sp2_c": int(sp2)}
    return out


def main():
    p = argparse.ArgumentParser(description="Fit per-molecule fingerprints and compute RDKit sp3/sp2 counts")
    p.add_argument("--manifest", required=True, help="Path to manifest (parquet or LMDB)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--smiles_json", default=None, help="Path to smiles.json mapping molecule->SMILES")
    p.add_argument("--molecules", nargs="*", default=None, help="Optional explicit molecule list (order respected)")
    p.add_argument("--molecules_file", default=None, help="Path to JSON file with canonical molecule list (order respected)")
    p.add_argument("--bootstrap", type=int, default=20)
    p.add_argument("--normalise_counts", dest="normalise_counts", action="store_true",
                   help="Normalise counts rows to sum=1 (molar fractions)")
    p.add_argument("--no_normalise_counts", dest="normalise_counts", action="store_false",
                   help="Use raw counts instead of molar fractions")
    p.set_defaults(normalise_counts=True)
    p.add_argument("--smooth_filter", choices=["none", "moving_average", "gaussian", "median", "savgol"], default="moving_average")
    p.add_argument("--smooth_window", type=int, default=9)
    p.add_argument("--smooth_sigma", type=float, default=0.0, help="Used by gaussian filter; <=0 uses window/6")
    p.add_argument("--smooth_polyorder", type=int, default=2, help="Used by savgol filter")
    p.add_argument("--fit_l2", type=float, default=0.0, help="Ridge-style regularization for per-wavenumber NNLS fitting")
    p.add_argument("--spectrum_norm", choices=["none", "l2", "max", "area", "median"], default="none",
                   help="Per-spectrum normalization before fitting")
    args = p.parse_args()
    df = load_lmdb(args.manifest)
    # determine molecule list (stable order)
    if args.molecules_file and os.path.exists(args.molecules_file):
        with open(args.molecules_file, "r") as f:
            molecules = json.load(f)
        if not isinstance(molecules, list):
            raise SystemExit("--molecules_file must contain a JSON list of molecule names")
    elif args.molecules:
        molecules = list(args.molecules)
    else:
        # discover from counts_json, then sort for determinism
        mol_set = set()
        for cj in df["counts_json"]:
            counts = json.loads(cj)
            for m in counts.keys():
                if m in MOLECULE_GROUPS:
                    mol_set.add(m)
        molecules = sorted(mol_set)
    if not molecules:
        raise SystemExit("No molecules found in manifest")

    smiles_map: Dict[str, str] = {}
    if args.smiles_json and os.path.exists(args.smiles_json):
        with open(args.smiles_json, "r") as f:
            smiles_map = json.load(f)

    # Build matrices
    C = build_design_matrix(df, molecules, normalise=args.normalise_counts)  # (N, M)
    S = np.stack(df["ir_spectra"].to_list(), axis=0).astype(np.float32)  # (N, L)
    S = normalize_spectra_matrix(S, args.spectrum_norm)

    # Fit fingerprints with bootstrap std
    F_mean, F_std = bootstrap_fingerprints(
        C,
        S,
        B=args.bootstrap,
        smooth_filter=args.smooth_filter,
        smooth_window=args.smooth_window,
        smooth_sigma=args.smooth_sigma,
        smooth_polyorder=args.smooth_polyorder,
        fit_l2=args.fit_l2,
    )

    # Compute RDKit-based per-molecule sp3/sp2 carbon counts
    sp_counts = compute_molecule_sp_counts(smiles_map, molecules)

    os.makedirs(args.out_dir, exist_ok=True)
    np.save(os.path.join(args.out_dir, "fingerprints_mean.npy"), F_mean)
    np.save(os.path.join(args.out_dir, "fingerprints_std.npy"), F_std)
    with open(os.path.join(args.out_dir, "molecules.json"), "w") as f:
        json.dump(molecules, f)
    with open(os.path.join(args.out_dir, "sp_counts.json"), "w") as f:
        json.dump(sp_counts, f, indent=2)

    meta = {
        "molecules": molecules,
        "n_molecules": len(molecules),
        "n_wavenumbers": int(S.shape[1]),
        "has_smiles": bool(smiles_map),
        "normalise_counts": bool(args.normalise_counts),
        "spectrum_norm": args.spectrum_norm,
        "smooth_filter": args.smooth_filter,
        "smooth_window": int(args.smooth_window),
        "smooth_sigma": float(args.smooth_sigma),
        "smooth_polyorder": int(args.smooth_polyorder),
        "fit_l2": float(args.fit_l2),
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"✅ Saved fingerprints and RDKit sp counts to {args.out_dir}")


if __name__ == "__main__":
    main()
