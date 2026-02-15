#!/usr/bin/env python3
import os
import json
import argparse
from typing import Dict, List
import numpy as np
import pandas as pd
from scipy.optimize import nnls

from utils import load_lmdb, save_lmdb, MOLECULE_GROUPS
from chem_utils import atom_count


def moving_average(arr: np.ndarray, window: int = 9) -> np.ndarray:
    if window <= 1:
        return arr.astype(np.float32, copy=True)
    pad = window // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def _ensure_odd(n: int) -> int:
    return n if (n % 2 == 1) else (n + 1)


def matern32_eigs(T: int, dnu: float, ell: float) -> np.ndarray:
    """Return rFFT eigenvalues for circulant embedding of Matérn-3/2 kernel.
    Embedding length is 2T-2; return eigenvalues of length floor(n/2)+1.
    """
    # First row of Toeplitz/circulant kernel
    tau = dnu * np.arange(T, dtype=np.float32)
    sqrt3 = np.sqrt(3.0, dtype=np.float32) if hasattr(np, "sqrt") else np.sqrt(3.0)
    # Avoid dtype issues with numpy sqrt signature above
    sqrt3 = np.sqrt(3.0)
    x = (sqrt3 * tau) / max(ell, 1e-12)
    k = (1.0 + x) * np.exp(-x)
    # Circulant embedding of length 2T-2
    if T > 1:
        first_row = np.concatenate([k, k[T - 2:0:-1]])
    else:
        first_row = k
    eig = np.fft.rfft(first_row)
    eig = np.maximum(eig.real, 0.0)
    return eig.astype(np.float64)


def sample_gp_unit(T: int, eig: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Wood–Chan style draw from N(0, K) on length T via circulant embedding.
    Returns a vector with approx unit variance after normalization.
    """
    n_circ = 2 * T - 2 if T > 1 else 1
    # rFFT spectrum length
    n_freq = eig.shape[0]
    # Draw complex standard normals for interior freqs; real for DC/(Nyquist if present)
    g_real = rng.normal(size=n_freq)
    g_imag = rng.normal(size=n_freq)
    g = g_real + 1j * g_imag
    g[0] = rng.normal()
    if n_circ % 2 == 0 and n_freq > 1:
        g[-1] = rng.normal()
    # Scale by sqrt eigenvalues and inverse rFFT to time domain of length n_circ
    y_full = np.fft.irfft(np.sqrt(np.maximum(eig, 0.0)) * g, n=n_circ)
    y = y_full[:T]
    std = float(np.std(y))
    if std < 1e-12:
        return np.zeros(T, dtype=np.float32)
    return (y / std).astype(np.float32)


def load_fingerprints(dir_path: str):
    F_mean = np.load(os.path.join(dir_path, "fingerprints_mean.npy"))  # (M, L)
    F_std = np.load(os.path.join(dir_path, "fingerprints_std.npy"))    # (M, L)
    with open(os.path.join(dir_path, "molecules.json"), "r") as f:
        molecules: List[str] = json.load(f)
    sp_counts_path = os.path.join(dir_path, "sp_counts.json")
    sp_counts = {}
    if os.path.exists(sp_counts_path):
        with open(sp_counts_path, "r") as f:
            sp_counts = json.load(f)
    return molecules, F_mean, F_std, sp_counts


def load_group_fingerprints(dir_path: str):
    groups_path = os.path.join(dir_path, "groups.json")
    F_path = os.path.join(dir_path, "group_fingerprints_mean.npy")
    if not (os.path.exists(groups_path) and os.path.exists(F_path)):
        return None
    with open(groups_path, "r") as f:
        groups: List[str] = json.load(f)
    Fg = np.load(F_path).astype(np.float32)
    resid_path = os.path.join(dir_path, "group_residual_std.npy")
    resid_std = None
    if os.path.exists(resid_path):
        resid_std = np.load(resid_path).astype(np.float32)
    return groups, Fg, resid_std


def build_group_matrix(molecules: List[str]) -> np.ndarray:
    groups = ["napthalene", "paraffine", "aromatic_asphaltene"]
    G = np.zeros((len(groups), len(molecules)), dtype=np.float32)
    for j, m in enumerate(molecules):
        g = MOLECULE_GROUPS.get(m)
        if g == "naphtene":
            G[0, j] = 1.0
        elif g == "paraffine":
            G[1, j] = 1.0
        elif g == "aromatic_asphaltene":
            G[2, j] = 1.0
    return G


def compute_group_atom_counts(molecules: List[str], smiles_map: Dict[str, str]) -> np.ndarray:
    """Return per-molecule atom counts (incl. H) aligned to `molecules` order.
    Uses RDKit with SMILES; falls back to 1.0 if unavailable.
    """
    counts: List[float] = []
    for m in molecules:
        smi = smiles_map[m]
        cnt = float(atom_count(smi))
        if cnt <= 0.0:
            cnt = 1.0
        counts.append(cnt)
    return np.asarray(counts, dtype=np.float32)


def match_molecule_mix(target_groups_mass: np.ndarray, G: np.ndarray, mw: np.ndarray) -> np.ndarray:
    """
    Solve for molecule weights w (molar fractions) s.t. group mass fractions match target.
    Given group mass fractions f_mass (length K), group mapping G (K x M), and per-molecule
    molecular weights mw (length M), we seek w (length M, sum=1) satisfying:
      (G @ (w * mw))_g / sum(w * mw) ≈ f_mass_g
    We solve via NNLS on mass contributions, then convert to molar and renormalize.
    """
    # Solve for nonnegative atom-count contributions per molecule
    # Let m = w * mw (per-molecule atom-count shares), enforce G @ m ≈ f_mass
    m, _ = nnls(G, target_groups_mass.astype(np.float32))
    # NNLS guarantees non-negative output, but add assertion for safety
    assert np.all(m >= 0), "NNLS output should be non-negative"
    sm = m.sum()
    m = m / sm
    # Convert atom-count shares to molar shares: w ∝ m / mw
    w = m / mw
    sw = w.sum()
    w = w / sw
    return w.astype(np.float32)


def synthesize_one(w: np.ndarray, F_mean: np.ndarray, F_std: np.ndarray, noise_scale: float, rng: np.random.Generator) -> np.ndarray:
    # This legacy function is no longer used; kept for backward compatibility
    M, L = F_mean.shape
    noise = rng.normal(0.0, 1.0, size=(M, L)).astype(np.float32)
    S_mol = F_mean + noise_scale * F_std * noise
    S_mol = np.clip(S_mol, 0.0, None)
    return (w.reshape(1, M) @ S_mol).reshape(L)


def compute_ch3_ch2(w: np.ndarray, molecules: List[str], sp_counts: Dict[str, Dict[str, int]]) -> float:
    num_sp3 = 0.0
    num_sp2 = 0.0
    for wi, m in zip(w, molecules):
        c = sp_counts.get(m, {"sp3_c": 0, "sp2_c": 0})
        num_sp3 += wi * float(c.get("sp3_c", 0))
        num_sp2 += wi * float(c.get("sp2_c", 0))
    if num_sp2 <= 1e-9:
        return float("nan")
    return float(num_sp3 / num_sp2)


def main():
    ap = argparse.ArgumentParser(description="Synthesize spectra from fingerprints and compositions")
    ap.add_argument("--fingerprints_dir", required=True)
    ap.add_argument("--compositions", default=None, help="Optional parquet of target compositions")
    ap.add_argument("--noise_scale", type=float, default=1.0)
    ap.add_argument("--out_data", required=True, help="Output path (parquet or LMDB based on extension)")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--smiles_json", default="/home/d/ir_spectra/experiments/synthetic_mixture/smiles.json",
                    help="Path to molecule->SMILES JSON for molecular weights")
    ap.add_argument("--fwhm", type=float, default=10.0, help="Approx peak FWHM (in same units as dnu)")
    ap.add_argument("--dnu", type=float, default=1.0, help="Grid step Δν (units of wavenumber)")
    ap.add_argument("--ell", type=float, default=None, help="Matérn-3/2 lengthscale ell (same units as ν)")
    args = ap.parse_args()

    group_fp = load_group_fingerprints(args.fingerprints_dir)
    rng = np.random.default_rng(args.seed)
    comp_df = load_lmdb(args.compositions)

    rows: List[Dict] = []
    if group_fp is not None:
        groups, Fg, resid_std = group_fp
        for g in groups:
            if g not in comp_df.columns:
                raise SystemExit(f"Compositions missing required group column: {g}")
        K, T = Fg.shape
        win = max(3, _ensure_odd(int(round(args.fwhm / max(args.dnu, 1e-12)))))
        sigma_smooth = None
        if resid_std is not None:
            sigma_smooth = moving_average(resid_std.astype(np.float32), window=win)
        # Global lengthscale: if not provided, tie to FWHM via ell ≈ FWHM / √3
        ell = float(args.ell) if args.ell and args.ell > 0 else float(args.fwhm / np.sqrt(3.0))
        eig = matern32_eigs(T, float(args.dnu), ell)
        for _, row in comp_df.iterrows():
            x = np.asarray([float(row[g]) for g in groups], dtype=np.float32)
            mu = x.reshape(1, K) @ Fg
            mu = mu.reshape(T)
            eps = np.zeros(T, dtype=np.float32)
            if sigma_smooth is not None and args.noise_scale > 0.0:
                z = sample_gp_unit(T, eig, rng)
                eps = sigma_smooth * z
            spec = np.clip(mu + args.noise_scale * eps, 0.0, None)
            out_row = {"ir_spectra": spec}
            for i, g in enumerate(groups):
                out_row[g] = x[i]
            rows.append(out_row)
    else:
        molecules, F_mean, F_std, sp_counts = load_fingerprints(args.fingerprints_dir)
        G = build_group_matrix(molecules)
        smiles_map: Dict[str, str] = {}
        if args.smiles_json and os.path.exists(args.smiles_json):
            with open(args.smiles_json, "r") as f:
                smiles_map = json.load(f)
        mw = compute_group_atom_counts(molecules, smiles_map)

        # Precompute correlated GP noise machinery
        M, T = F_mean.shape
        win = max(3, _ensure_odd(int(round(args.fwhm / max(args.dnu, 1e-12)))))
        sigma_smooth = np.zeros_like(F_std, dtype=np.float32)
        for m in range(M):
            sigma_smooth[m, :] = moving_average(F_std[m, :].astype(np.float32), window=win)
        # Global lengthscale: if not provided, tie to FWHM via ell ≈ FWHM / √3
        ell = float(args.ell) if args.ell and args.ell > 0 else float(args.fwhm / np.sqrt(3.0))
        eig = matern32_eigs(T, float(args.dnu), ell)

        for _, row in comp_df.iterrows():
            target_mass = np.array([
                float(row["napthalene"]),
                float(row["paraffine"]),
                float(row["aromatic_asphaltene"]),
            ], dtype=np.float32)
            w = match_molecule_mix(target_mass, G, mw)
            # Correlated, heteroskedastic GP noise per molecule
            mu_mix = (w.reshape(1, M) @ F_mean).reshape(T)
            eps_mix = np.zeros(T, dtype=np.float32)
            for m in range(M):
                if w[m] <= 0.0:
                    continue
                z = sample_gp_unit(T, eig, rng)
                eps_mix += float(w[m]) * (sigma_smooth[m, :] * z)
            spec = np.clip(mu_mix + args.noise_scale * eps_mix, 0.0, None)
            ch3_ch2 = compute_ch3_ch2(w, molecules, sp_counts) if sp_counts else float("nan")
            rows.append({
                "ir_spectra": spec,
                "napthalene": target_mass[0],
                "paraffine": target_mass[1],
                "aromatic_asphaltene": target_mass[2],
                "CH3/CH2": ch3_ch2,
            })

    out_df = pd.DataFrame(rows)

    save_lmdb(out_df, args.out_data)
    print(f"✅ Saved {len(out_df)} synthetic spectra to {args.out_data}")


if __name__ == "__main__":
    main()
