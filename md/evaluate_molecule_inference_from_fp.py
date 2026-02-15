#!/usr/bin/env python3
import os
import json
import argparse
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import savgol_filter

from utils import load_lmdb, save_lmdb, MOLECULE_GROUPS
from chem_utils import molecular_weight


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


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = y_true.astype(np.float64)
    y_pred = y_pred.astype(np.float64)
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    var = float(np.var(y_true))
    if var <= 1e-12:
        r2 = float("nan")
    else:
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
        r2 = 1.0 - (ss_res / ss_tot)
    return {"mae": mae, "rmse": rmse, "r2": r2}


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


def compute_group_molecular_weights(molecules: List[str], smiles_map: Dict[str, str]) -> np.ndarray:
    masses: List[float] = []
    for m in molecules:
        smi = smiles_map.get(m, "")
        mw = float(molecular_weight(smi))
        if mw <= 0.0:
            mw = 1.0
        masses.append(mw)
    return np.asarray(masses, dtype=np.float32)


def infer_molecule_fractions_nnls(F_mean: np.ndarray, spectrum: np.ndarray) -> np.ndarray:
    """Infer nonnegative molecule fractions w from spectrum s via NNLS on F_mean.

    Solve: minimize ||F_mean^T w - s||_2 subject to w >= 0. Then renormalize w to sum=1.
    """
    A = F_mean.T  # (L, M)
    w, _ = nnls(A, spectrum.astype(np.float32))
    sw = float(np.sum(w))
    if sw > 0:
        w = w / sw
    return w.astype(np.float32)


def infer_molecule_fractions_ridge_nnls(F_mean: np.ndarray, spectrum: np.ndarray, l2: float) -> np.ndarray:
    """Infer nonnegative molecule fractions with ridge-regularized NNLS."""
    A = F_mean.T.astype(np.float32)  # (L, M)
    _, M = A.shape
    if l2 > 0.0:
        eye = np.float32(np.sqrt(float(l2))) * np.eye(M, dtype=np.float32)
        A_aug = np.vstack([A, eye])
        b_aug = np.concatenate([spectrum.astype(np.float32), np.zeros(M, dtype=np.float32)], axis=0)
    else:
        A_aug = A
        b_aug = spectrum.astype(np.float32)
    w, _ = nnls(A_aug, b_aug)
    sw = float(np.sum(w))
    if sw > 0:
        w = w / sw
    return w.astype(np.float32)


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
        pad = window // 2
        padded = np.pad(arr, (pad, pad), mode="edge")
        kernel = np.ones(window, dtype=np.float32) / float(window)
        return np.convolve(padded, kernel, mode="valid").astype(np.float32)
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


def smooth_spectra_matrix(
    S: np.ndarray,
    filter_name: str,
    window: int,
    sigma: float,
    polyorder: int,
) -> np.ndarray:
    if filter_name == "none" or window <= 1:
        return S.astype(np.float32, copy=False)
    out = np.zeros_like(S, dtype=np.float32)
    for i in range(S.shape[0]):
        out[i, :] = smooth_signal(
            S[i, :],
            filter_name=filter_name,
            window=window,
            sigma=sigma,
            polyorder=polyorder,
        )
    return out


def evaluate(
    test_manifest: str,
    fingerprints_dir: str,
    out_dir: str,
    smiles_json: str,
    infer_solver: str,
    infer_l2: float,
    eval_filter: str,
    eval_filter_window: int,
    eval_filter_sigma: float,
    eval_filter_polyorder: int,
):
    os.makedirs(out_dir, exist_ok=True)

    # Load test data
    df_test = load_lmdb(test_manifest)

    # Load fingerprints and molecule ordering
    F_mean = np.load(os.path.join(fingerprints_dir, "fingerprints_mean.npy")).astype(np.float32)  # (M, L)
    with open(os.path.join(fingerprints_dir, "molecules.json"), "r") as f:
        molecules: List[str] = json.load(f)
    if F_mean.shape[0] != len(molecules):
        raise SystemExit("Mismatch between fingerprints rows and molecules.json length")

    # Load meta for spectrum normalization mode (if available)
    meta_path = os.path.join(fingerprints_dir, "meta.json")
    with open(meta_path, "r") as f:
        meta = json.load(f)
    spectrum_norm = meta["spectrum_norm"]
    assert spectrum_norm in ["none", "l2", "max", "area", "median"]
    

    # Load optional per-molecule sp2/sp3 counts and SMILES->MW mapping for macro properties
    sp_counts: Dict[str, Dict[str, int]] = {}
    sp_counts_path = os.path.join(fingerprints_dir, "sp_counts.json")
    if os.path.exists(sp_counts_path):
        with open(sp_counts_path, "r") as f:
            sp_counts = json.load(f)
    smiles_map: Dict[str, str] = {}
    if smiles_json and os.path.exists(smiles_json):
        with open(smiles_json, "r") as f:
            smiles_map = json.load(f)
    mw = compute_group_molecular_weights(molecules, smiles_map)

    # Build group mapping
    groups = ["napthalene", "paraffine", "aromatic_asphaltene"]
    G = build_group_matrix(molecules)  # (4, M)

    # Prepare spectra matrix and normalize like training
    S_true = np.stack(df_test["ir_spectra"].to_list(), axis=0).astype(np.float32)
    S_filt = smooth_spectra_matrix(
        S_true,
        filter_name=eval_filter,
        window=eval_filter_window,
        sigma=eval_filter_sigma,
        polyorder=eval_filter_polyorder,
    )
    S_proc = normalize_spectra_matrix(S_filt, spectrum_norm)

    # Infer per-sample molecule fractions
    W_pred: List[np.ndarray] = []
    for s in S_proc:
        if infer_solver == "ridge_nnls":
            w = infer_molecule_fractions_ridge_nnls(F_mean, s, l2=infer_l2)
        else:
            w = infer_molecule_fractions_nnls(F_mean, s)
        W_pred.append(w)
    W_pred_arr = np.stack(W_pred, axis=0)  # (N, M)

    # Ground-truth molecule mole fractions from counts_json (normalized counts)
    Y_true_mol = np.zeros_like(W_pred_arr, dtype=np.float32)
    for i, cj in enumerate(df_test["counts_json"].tolist()):
        counts: Dict[str, float] = json.loads(cj)
        vec = np.array([float(counts[m]) for m in molecules], dtype=np.float32)
        s = float(vec.sum())
        assert s > 0, f"Sum of counts for sample {i} is 0"
        vec /= s
        Y_true_mol[i, :] = vec

    # Compute molecule-level metrics (fractions)
    metrics: Dict[str, Dict[str, float]] = {}
    for j, m in enumerate(molecules):
        metrics[f"molecule_{m}"] = compute_regression_metrics(Y_true_mol[:, j], W_pred_arr[:, j])
    # Aggregate
    metrics["molecule_macro_avg"] = {
        "mae": float(np.mean([metrics[f"molecule_{m}"]["mae"] for m in molecules])),
        "rmse": float(np.mean([metrics[f"molecule_{m}"]["rmse"] for m in molecules])),
        "r2": float(np.nanmean([metrics[f"molecule_{m}"]["r2"] for m in molecules])),
    }

    # Compute macroproperties from predicted molecule mix.
    # Mass-weighted group fractions: f = (G @ (w * MW)) / sum(w * MW)
    mass_pred = (W_pred_arr * mw.reshape(1, -1))
    denom = np.sum(mass_pred, axis=1, keepdims=True)
    mass_pred /= denom
    group_mass_pred = (G @ mass_pred.T).T  # (N, 3)

    # CH3/CH2 using predicted molecule mix and sp_counts
    def compute_ch3_ch2(w: np.ndarray) -> float:
        num_sp3 = 0.0
        num_sp2 = 0.0
        for wi, m in zip(w, molecules):
            c = sp_counts.get(m, {"sp3_c": 0, "sp2_c": 0})
            num_sp3 += float(wi) * float(c.get("sp3_c", 0))
            num_sp2 += float(wi) * float(c.get("sp2_c", 0))
        if num_sp2 <= 1e-9:
            return float("nan")
        return float(num_sp3 / num_sp2)

    ch3_pred = np.array([compute_ch3_ch2(w) for w in W_pred_arr], dtype=np.float32)

    # Compare macro predictions to ground truth columns if present
    macro_cols = ["napthalene", "paraffine", "aromatic_asphaltene"]
    if all(col in df_test.columns for col in macro_cols):
        Y_true_groups = df_test[macro_cols].to_numpy(dtype=np.float32)
        for i, gname in enumerate(macro_cols):
            metrics[f"macro_{gname}"] = compute_regression_metrics(Y_true_groups[:, i], group_mass_pred[:, i])
    if "CH3/CH2" in df_test.columns:
        mask_test = df_test["CH3/CH2"].notna().to_numpy()
        if np.any(mask_test):
            y_test = df_test.loc[mask_test, "CH3/CH2"].to_numpy(dtype=np.float32)
            y_hat = ch3_pred[mask_test]
            metrics["macro_CH3_CH2"] = compute_regression_metrics(y_test, y_hat)

    # Assemble predictions DataFrame
    pred_df = df_test.copy()
    for j, m in enumerate(molecules):
        pred_df[f"pred_mol_{m}"] = W_pred_arr[:, j]
    pred_df["pred_napthalene"] = group_mass_pred[:, 0]
    pred_df["pred_paraffine"] = group_mass_pred[:, 1]
    pred_df["pred_aromatic_asphaltene"] = group_mass_pred[:, 2]
    pred_df["pred_CH3/CH2"] = ch3_pred

    # Save outputs
    preds_path = os.path.join(out_dir, "molecule_predictions_test.lmdb")
    save_lmdb(pred_df, preds_path)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(out_dir, "meta_eval.json"), "w") as f:
        json.dump(
            {
                "spectrum_norm": spectrum_norm,
                "uses_sp_counts": bool(len(sp_counts) > 0),
                "infer_solver": infer_solver,
                "infer_l2": float(infer_l2),
                "eval_filter": eval_filter,
                "eval_filter_window": int(eval_filter_window),
                "eval_filter_sigma": float(eval_filter_sigma),
                "eval_filter_polyorder": int(eval_filter_polyorder),
            },
            f,
            indent=2,
        )
    print(f"✅ Saved predictions to {preds_path} and metrics to {os.path.join(out_dir, 'metrics.json')}")


def main():
    ap = argparse.ArgumentParser(description="Evaluate molecule inference and macroproperties on test set using fitted fingerprints")
    ap.add_argument("--test_manifest", required=True, help="Path to manifest_test.lmdb")
    ap.add_argument("--fingerprints_dir", required=True, help="Directory with fingerprints_mean.npy, molecules.json, meta.json")
    ap.add_argument("--out_dir", required=True, help="Output directory for predictions and metrics")
    ap.add_argument("--smiles_json", default="/home/d/ir_spectra/experiments/synthetic_mixture/smiles.json", help="Path to molecule->SMILES JSON for molecular weights")
    ap.add_argument("--infer_solver", choices=["nnls", "ridge_nnls"], default="nnls")
    ap.add_argument("--infer_l2", type=float, default=0.0, help="Ridge regularization strength for ridge_nnls")
    ap.add_argument("--eval_filter", choices=["none", "moving_average", "gaussian", "median", "savgol"], default="none")
    ap.add_argument("--eval_filter_window", type=int, default=1)
    ap.add_argument("--eval_filter_sigma", type=float, default=0.0, help="Used by gaussian eval filter; <=0 uses window/6")
    ap.add_argument("--eval_filter_polyorder", type=int, default=2, help="Used by savgol eval filter")
    args = ap.parse_args()

    evaluate(
        args.test_manifest,
        args.fingerprints_dir,
        args.out_dir,
        args.smiles_json,
        args.infer_solver,
        args.infer_l2,
        args.eval_filter,
        args.eval_filter_window,
        args.eval_filter_sigma,
        args.eval_filter_polyorder,
    )


if __name__ == "__main__":
    main()


