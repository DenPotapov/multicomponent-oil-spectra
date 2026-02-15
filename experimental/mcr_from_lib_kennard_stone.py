import os
import sys
import argparse
from typing import List, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
from pymcr.mcr import McrAR
from pymcr.regressors import NNLS, OLS
from pymcr.constraints import ConstraintNonneg, ConstraintNorm
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import Ridge, Lasso, ElasticNet
import re

def kennard_stone(X: np.ndarray, k: int, rng: Optional[np.random.Generator] = None) -> List[int]:
    """Simple Kennard–Stone sample selection to choose k diverse rows from X.

    Uses Euclidean distance with efficient squared distance computation.
    """
    n = X.shape[0]
    if k <= 0:
        return []
    if k >= n:
        return list(range(n))
    if rng is None:
        rng = np.random.default_rng(42)

    # Start with the pair of points farthest apart
    norms = np.sum(X * X, axis=1, dtype=np.float64)
    # Compute pairwise distances to find farthest pair (approx if n large)
    # For robustness, sample subset if n > 2000
    if n > 2000:
        idx_subset = rng.choice(n, size=min(2000, n), replace=False)
        Xs = X[idx_subset]
        norms_s = norms[idx_subset]
        D2 = norms_s[:, None] + norms_s[None, :] - 2.0 * (Xs @ Xs.T)
        i0s, j0s = np.unravel_index(np.argmax(D2), D2.shape)
        i0, j0 = int(idx_subset[i0s]), int(idx_subset[j0s])
    else:
        D2 = norms[:, None] + norms[None, :] - 2.0 * (X @ X.T)
        i0, j0 = np.unravel_index(np.argmax(D2), D2.shape)
        i0, j0 = int(i0), int(j0)

    selected = [i0, j0]
    remaining = np.ones(n, dtype=bool)
    remaining[selected] = False

    # Distances to the selected set: maintain min distance for each remaining point
    Dsel = np.minimum(
        norms + norms[i0] - 2.0 * (X @ X[i0]),
        norms + norms[j0] - 2.0 * (X @ X[j0]),
    )

    while len(selected) < k:
        Dsel_masked = np.where(remaining, Dsel, -np.inf)
        next_idx = int(np.argmax(Dsel_masked))
        selected.append(next_idx)
        remaining[next_idx] = False
        # Update min distance with the newly selected point
        Dnew = norms + norms[next_idx] - 2.0 * (X @ X[next_idx])
        Dsel = np.minimum(Dsel, Dnew)

    return selected


def _save_outputs(
    out_dir: str,
    C: np.ndarray,
    S: np.ndarray,
    errors: List[float],
    component_names: List[str],
    plot: bool,
    X: Optional[np.ndarray] = None,
    plot_recon: bool = False,
    recon_dir_name: str = "reconstructed",
) -> None:
    os.makedirs(out_dir, exist_ok=True)

    # Fractions CSV
    frac_csv = os.path.join(out_dir, "fractions.csv")
    header = ",".join(component_names)
    np.savetxt(frac_csv, C, delimiter=",", header=header, comments="")

    # Pure spectra NPY and CSV
    pure_npy = os.path.join(out_dir, "pure_spectra.npy")
    np.save(pure_npy, S)
    pure_csv = os.path.join(out_dir, "pure_spectra.csv")
    np.savetxt(pure_csv, S.T, delimiter=",", header=header, comments="")

    # Errors per iteration
    err_csv = os.path.join(out_dir, "recon_errors.csv")
    np.savetxt(err_csv, np.asarray(errors, dtype=np.float32), delimiter=",", header="rel_fro_error", comments="")

    if plot:

        # Plot pure spectra (wavenumber from 400 cm^-1, step 1)
        wn = np.arange(S.shape[1]) + 400
        plt.figure(figsize=(7, 5))
        for c_idx in range(S.shape[0]):
            plt.plot(wn, S[c_idx,:], label=component_names[c_idx])
        plt.title("Estimated pure spectra")
        plt.xlabel("Wavenumber (cm$^{-1}$)")
        plt.ylabel("Intensity (a.u.)")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "pure_spectra_plot.png"), dpi=200)
        plt.close()

        # Plot error curve
        plt.figure(figsize=(6, 4))
        plt.plot(errors, marker="o", ms=3)
        plt.xlabel("Iteration")
        plt.ylabel("Relative Frobenius error")
        plt.title("MCR-ALS convergence")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "convergence.png"), dpi=200)
        plt.close()

        # Plot observed vs reconstructed spectra into a separate directory
        if plot_recon and X is not None:
            recon_dir = os.path.join(out_dir, recon_dir_name)
            os.makedirs(recon_dir, exist_ok=True)
            R = C @ S
            n = int(min(X.shape[0], R.shape[0]))
            m = int(S.shape[1])
            wn = np.arange(m) + 400
            for i in range(n):
                xi = X[i].astype(np.float32)
                ri = R[i].astype(np.float32)
                denom = float(np.linalg.norm(xi))
                err_i = float(np.linalg.norm(xi - ri) / denom) if denom > 0 else 0.0
                plt.figure(figsize=(7, 4))
                plt.plot(wn, xi, color="0.6", label="observed")
                plt.plot(wn, ri, color="C1", alpha=0.95, label="reconstructed")
                plt.title(f"Sample {i} reconstruction (rel err={err_i:.3e})")
                plt.xlabel("Wavenumber (cm$^{-1}$)")
                plt.ylabel("Intensity (a.u.)")
                plt.grid(alpha=0.3)
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(recon_dir, f"spectrum_{i:04d}.png"), dpi=160)
                plt.close()

                # Also save a CSV with two columns: original and reconstructed
                pair = np.column_stack((xi, ri)).astype(np.float32, copy=False)
                csv_path = os.path.join(recon_dir, f"spectrum_{i:04d}.csv")
                np.savetxt(csv_path, pair, delimiter=",", header="original,reconstructed", comments="")


def _sanitize_name(name: str) -> str:
    s = str(name).strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "value"


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(mask) < 2:
        return np.nan
    xs = x[mask].astype(np.float64, copy=False)
    ys = y[mask].astype(np.float64, copy=False)
    sx = xs.std()
    sy = ys.std()
    if sx == 0 or sy == 0:
        return np.nan
    r = np.corrcoef(xs, ys)[0, 1]
    return float(r)


def _fraction_outlier_mask(
    C: np.ndarray,
    quantile: float,
) -> np.ndarray:
    """Return boolean mask of samples to exclude based on fraction tails."""
    if quantile <= 0 or quantile >= 0.5:
        raise ValueError("fraction_outlier_quantile must be in (0, 0.5)")
    lo = np.quantile(C, quantile, axis=0)
    hi = np.quantile(C, 1.0 - quantile, axis=0)
    return (C < lo) | (C > hi)


def _plot_fraction_densities(
    out_dir: str,
    C: np.ndarray,
    component_names: List[str],
    quantile: float,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    lo = np.quantile(C, quantile, axis=0)
    hi = np.quantile(C, 1.0 - quantile, axis=0)
    for i, cname in enumerate(component_names):
        plt.figure(figsize=(5, 4))
        plt.hist(C[:, i], bins=20, alpha=0.8, color="C0")
        plt.axvline(lo[i], color="red", linestyle="--", label=f"q={quantile:.2f}")
        plt.axvline(hi[i], color="red", linestyle="--", label=f"q={1-quantile:.2f}")
        plt.title(f"Fraction density: {cname}")
        plt.xlabel("Fraction")
        plt.ylabel("Count")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"fraction_density_{cname}.png"), dpi=200)
        plt.close()

def _analyze_targets(
    out_dir: str,
    C: np.ndarray,
    component_names: List[str],
    targets_csv: str,
    target_cols: Optional[List[str]],
    excluded_indices: Optional[List[int]] = None,
    make_scatter: bool = True,
) -> None:
    df = pd.read_csv(targets_csv)
    n = C.shape[0]
    
    # Handle exclusion of indices
    if excluded_indices is None:
        excluded_indices = []
    included_indices = [i for i in range(n) if i not in excluded_indices]
    
    if target_cols is None or len(target_cols) == 0:
        # Pick numeric columns
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if not numeric_cols:
            print("No numeric target columns found for correlation analysis")
            return
        target_cols = numeric_cols

    # Prepare correlation matrix [components x targets]
    corr_mat = np.full((len(component_names), len(target_cols)), np.nan, dtype=np.float32)

    # Scatter plot directory
    scat_dir = os.path.join(out_dir, "scatter")
    if make_scatter:
        os.makedirs(scat_dir, exist_ok=True)

    for t_idx, tcol in enumerate(target_cols):
        if tcol not in df.columns:
            print(f"Target column not in CSV: {tcol}")
            continue
        y_full = df[tcol].values[:n].astype(np.float32)
        # Only use included indices
        y = y_full[included_indices]
        
        for c_idx, cname in enumerate(component_names):
            x_full = C[:len(y_full), c_idx]
            # Only use included indices
            x = x_full[included_indices]
            
            r = _pearson_corr(x, y)
            corr_mat[c_idx, t_idx] = r
            if make_scatter and np.isfinite(r):
                # Fit simple linear trendline for visualization
                mask = np.isfinite(x) & np.isfinite(y)
                if np.count_nonzero(mask) >= 2:
                    xs = x[mask]
                    ys = y[mask]
                    try:
                        p = np.polyfit(xs, ys, deg=1)
                        y_fit = np.polyval(p, xs)
                    except Exception:
                        p = None
                        y_fit = None
                else:
                    xs, ys, p, y_fit = x, y, None, None

                plt.figure(figsize=(5, 4))
                plt.scatter(xs, ys, s=20, alpha=0.7)
                if y_fit is not None:
                    order = np.argsort(xs)
                    plt.plot(xs[order], y_fit[order], 'r--', linewidth=2)
                plt.xlabel(f"Fraction: {cname}")
                plt.ylabel(tcol)
                plt.title(f"{tcol} vs {cname} (r={r:.3f})")
                plt.grid(alpha=0.3)
                plt.tight_layout()
                fname = f"scatter_{_sanitize_name(tcol)}_vs_{_sanitize_name(cname)}.png"
                plt.savefig(os.path.join(scat_dir, fname), dpi=200)
                plt.close()

    # Save correlation matrix CSV
    corr_csv = os.path.join(out_dir, "correlations.csv")
    header = ",".join(["component"] + list(target_cols))
    with open(corr_csv, "w", encoding="utf-8") as f:
        f.write(header + "\n")
        for i, cname in enumerate(component_names):
            row = [cname] + [f"{float(corr_mat[i, j]):.6f}" for j in range(len(target_cols))]
            f.write(",".join(row) + "\n")

    # Optional heatmap
    try:
        plt.figure(figsize=(1.8 + 0.8 * len(target_cols), 1.8 + 0.5 * len(component_names)))
        im = plt.imshow(corr_mat, cmap="coolwarm", vmin=-1, vmax=1, aspect='auto')
        plt.yticks(range(len(component_names)), component_names, rotation=45)
        plt.xticks(range(len(target_cols)), target_cols, rotation=45, ha='right')
        # Annotate each cell with correlation value
        for i in range(len(component_names)):
            for j in range(len(target_cols)):
                val = float(corr_mat[i, j])
                if np.isfinite(val):
                    txt_color = "white" if abs(val) >= 0.5 else "black"
                    plt.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color)
        # plt.title("Correlations (fractions vs targets)")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "correlation_heatmap.png"), dpi=200)
        plt.close()
    except Exception as e:
        print(f"Heatmap plotting failed: {e}")

def main() -> None:
    parser = argparse.ArgumentParser(description="MCR-ALS (NNLS) for four-component IR spectra mixtures")
    parser.add_argument("--spectra_npy", type=str, required=True, help="Path to mixtures .npy [num_samples, spectrum_len]")
    parser.add_argument("--out_dir", type=str, default="experiments/experimental/mcr_als_outputs")
    parser.add_argument("--n_components", type=int, default=3)
    parser.add_argument("--component_names", type=str, default=None)
    parser.add_argument("--init", type=str, default="file",
                        choices=["file", "kennard_stone", "kennard-stone", "ks", "random"],
                        help="How to initialize pure spectra S: 'file' uses --init_spectra_npy; 'kennard_stone'/'ks' selects k diverse rows from X via Kennard–Stone; 'random' uses random nonnegative spectra")
    parser.add_argument("--init_spectra_npy", type=str, default="",
                        help="Path to NPY with initial pure spectra (absorption), shape [n_candidates, spectrum_len] or [spectrum_len, n_candidates]. If provided, overrides --init and starts from these spectra.")
    parser.add_argument("--init_fractions", type=str, default="0.028,0.75,0.178", help="Comma-separated fractions or percentages; used when init=fractions")    
    parser.add_argument("--seed", type=int, default=42, help="Random seed for Kennard–Stone or stochastic steps")
    parser.add_argument("--plot", type=lambda x: str(x).lower() in {"1","true","yes","y"}, default=True)
    parser.add_argument("--normalize_integral", type=lambda x: str(x).lower() in {"1","true","yes","y"},
                        default=False, help="Normalize each spectrum by its integral (sum)")
    parser.add_argument("--exclude_indices", type=str, default="",
                        help="Comma-separated 0-based indices to exclude from MCR")
    parser.add_argument("--wn_max", type=float, default=None,
                        help="Max wavenumber to keep (e.g. 3300). Assumes 400 cm^-1 start, step 1.")
    # Target analysis
    parser.add_argument("--targets_csv", type=str, default="", help="Path to CSV with target columns to correlate against")
    parser.add_argument("--target_cols", type=str, default="", help="Comma-separated list of target columns (default: all numeric)")
    parser.add_argument("--fraction_outlier_quantile", type=float, default=0.0,
                        help="Exclude fraction outliers by quantile per component (e.g. 0.02). 0 disables.")
    args = parser.parse_args()

    if not os.path.exists(args.spectra_npy):
        raise FileNotFoundError(f"Spectra file not found: {args.spectra_npy}")
    if args.component_names is None:
        comp_names = [f"comp_{i}" for i in range(args.n_components)]
    else:
        comp_names = [s.strip() for s in str(args.component_names).split(",")]
    X_raw = np.load(args.spectra_npy)
    if X_raw.ndim != 2:
        raise ValueError("Loaded spectra must be 2D [num_samples, spectrum_len]")
    X = X_raw
    excluded_indices: List[int] = []
    if str(args.exclude_indices).strip():
        try:
            excluded_indices = [int(s) for s in str(args.exclude_indices).split(",") if str(s).strip()]
        except ValueError as exc:
            raise ValueError("exclude_indices must be comma-separated integers") from exc
        excluded_indices = sorted({i for i in excluded_indices if 0 <= i < X.shape[0]})
        if excluded_indices:
            mask = np.ones(X.shape[0], dtype=bool)
            mask[excluded_indices] = False
            X = X[mask]

    # Optionally crop spectral range (assumes 400.. with step 1)
    if args.wn_max is not None:
        try:
            wn_max = float(args.wn_max)
        except ValueError as exc:
            raise ValueError("wn_max must be a number") from exc
        if wn_max < 400:
            raise ValueError("wn_max must be >= 400 cm^-1")
        max_idx = int(min(X.shape[1], (wn_max - 400) + 1))
        if max_idx <= 0:
            raise ValueError("wn_max results in empty spectrum range")
        X = X[:, :max_idx]
    # X = np.delete(X_raw, [8,10], axis=0)
    # Normalize X
    # X = X / X.max(1, keepdims=True) #np.linalg.norm(X, axis=1, keepdims=True)
    # Apply Savitzky-Golay smoothing to each spectrum
    from scipy.signal import savgol_filter
    window = 31  # Must be odd number
    polyorder = 3  # Polynomial order for the filter
    X = np.clip(X, 0, None)
    # X = np.array([savgol_filter(spectrum, window, polyorder,deriv=0) for spectrum in X])
    if args.normalize_integral:
        denom = X.sum(axis=1, keepdims=True)
        denom = np.where(denom > 0, denom, 1.0)
        X = X / denom
    
    # print(X.max(1))

    k = int(args.n_components)
    if len(comp_names) != k:
        raise ValueError(f"Number of component_names ({len(comp_names)}) must equal n_components ({k})")

    # Initialize pure spectra S
    if str(args.init) in {"kennard_stone", "kennard-stone", "ks"} and not args.init_spectra_npy:
        # Kennard–Stone selection from mixture spectra
        rng = np.random.default_rng(int(args.seed))
        idx = kennard_stone(X, k, rng)
        ST_init = X[np.asarray(idx, dtype=int), :].astype(float)
    elif str(args.init) == "random" and not args.init_spectra_npy:
        # Random nonnegative spectra, scaled by the mean spectrum
        rng = np.random.default_rng(int(args.seed))
        mean_spec = np.clip(X.mean(axis=0, dtype=np.float64), 0, None)
        scale = np.maximum(mean_spec, 1e-6)
        ST_init = rng.random((k, X.shape[1]), dtype=np.float64) * scale
    else:
        # Load from file
        s_path = str(args.init_spectra_npy)
        if not s_path:
            raise ValueError("init=file requires --init_spectra_npy")
        S_candidates = np.load(s_path)
        if S_candidates.ndim != 2:
            raise ValueError("init_spectra_npy must be 2D [n_candidates, spectrum_len] or [spectrum_len, n_candidates]")
        # Orient to [n_candidates, m]
        if S_candidates.shape[1] != X.shape[1] and S_candidates.shape[0] == X.shape[1]:
            S_candidates = S_candidates.T
        if S_candidates.shape[0] < k:
            S_candidates = np.pad(S_candidates, ((0, k - S_candidates.shape[0]), (0, 0)), mode='wrap')
        if S_candidates.shape[1] != X.shape[1]:
            raise ValueError(f"init_spectra_npy spectrum_len mismatch: got {S_candidates.shape[1]}, expected {X.shape[1]}")
        ST_init = np.clip(S_candidates[:k].astype(np.float64), 0, None)

    mcrar = McrAR(max_iter=100, tol_increase=100, tol_err_change=1e-13,
              c_regr=NNLS(), st_regr=NNLS(),
              c_constraints=[ConstraintNonneg(), ConstraintNorm()])

    mcrar.fit(X, ST=ST_init)

    S = mcrar.ST_
    C = mcrar.C_

    
    _save_outputs(
        args.out_dir,
        C,
        S,
        mcrar.err,
        comp_names,
        plot=bool(args.plot),
        X=X,
        plot_recon=bool(args.plot),
    )

    # Optional: exclude outliers based on fraction densities (for correlation only)
    fraction_excluded: List[int] = []
    if args.fraction_outlier_quantile and args.fraction_outlier_quantile > 0:
        try:
            outlier_mask = _fraction_outlier_mask(C, float(args.fraction_outlier_quantile))
            # Exclude if any component is outside quantile bounds
            outlier_any = np.any(outlier_mask, axis=1)
            fraction_excluded = np.where(outlier_any)[0].astype(int).tolist()
            _plot_fraction_densities(
                out_dir=args.out_dir,
                C=C,
                component_names=comp_names,
                quantile=float(args.fraction_outlier_quantile),
            )
        except Exception as e:
            print(f"Warning: fraction outlier filtering failed: {e}")

    # Optional: analyze correlation between fractions and targets
    if args.targets_csv:
        targets_csv = args.targets_csv
        combined_excluded = sorted(set(excluded_indices + fraction_excluded))
        cols = [s.strip() for s in str(args.target_cols).split(",") if len(s.strip()) > 0]
        _analyze_targets(
            out_dir=args.out_dir,
            C=C,
            component_names=comp_names,
            targets_csv=targets_csv,
            target_cols=cols if len(cols) > 0 else None,
            make_scatter=True,
            excluded_indices=combined_excluded if combined_excluded else None,
        )

    # Print brief summary
    print("✅ MCR-ALS done")
    print(f"Components: {comp_names}")
    print(f"Iterations: {len(mcrar.err) - 1}")
    print(f"Final relative error: {mcrar.err[-1]:.6e}")
    print(f"Fractions CSV: {os.path.join(args.out_dir, 'fractions.csv')}")
    print(f"Pure spectra NPY: {os.path.join(args.out_dir, 'pure_spectra.npy')}")


if __name__ == "__main__":
    # Prefer fast math in BLAS libraries if available
    np.set_printoptions(precision=6, suppress=True)
    main()


