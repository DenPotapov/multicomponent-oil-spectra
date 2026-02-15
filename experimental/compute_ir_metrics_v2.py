"""
IR metrics v2: band intensities via constrained Gaussian fits and range integrals.

Bands:
1) CH3 bend ~1380: two constrained Gaussians (mean in 1350–1370 and 1372–1388), integral each.
2) Carbonyl: integral 1650–1750.
3) Aromatic in-plane: integral 1300–1000; out-of-plane: integral 900–675.
4) C–H 2800–3000: four Gaussians — CH3 means in 2945–2970 and 2865–2885, CH2 in 2915–2935 and 2840–2865.
5) Naphthene/aromatics: integral 2990–3100.
6) Saturates: integral 1420–1480.
7) Aromatic region: integral 1480–1640.
"""

from __future__ import annotations

import os
import argparse
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import curve_fit


# ---------------------------------------------------------------------------
# Wavenumber axis and simple integrals (from original)
# ---------------------------------------------------------------------------

def build_wavenumber_axis(num_points: int, start_cm1: int = 400, step_cm1: int = 1) -> np.ndarray:
    return (np.arange(num_points, dtype=np.float64) * step_cm1 + start_cm1)


def mask_for_range(wn: np.ndarray, low: float, high: float) -> np.ndarray:
    lo, hi = min(low, high), max(low, high)
    return (wn >= lo) & (wn <= hi)


def integrate_range(X: np.ndarray, wn: np.ndarray, low: float, high: float) -> np.ndarray:
    """Integrate intensity over [low, high] (sum). Shape [num_samples]."""
    m = mask_for_range(wn, low, high)
    if not np.any(m):
        return np.full(X.shape[0], np.nan, dtype=np.float64)
    return np.clip(X[:, m].astype(np.float64, copy=False), 0, None).sum(axis=1)


def safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    num = np.asarray(numerator, dtype=np.float64)
    den = np.asarray(denominator, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.divide(num, den, where=(np.isfinite(den) & (den > 0)))
    out[~np.isfinite(out)] = np.nan
    return out


# ---------------------------------------------------------------------------
# Gaussian model and integral
# ---------------------------------------------------------------------------

def _gaussian(x: np.ndarray, A: float, mu: float, sigma: float) -> np.ndarray:
    return A * np.exp(-0.5 * ((x - mu) / (sigma + 1e-12)) ** 2)


def _gaussian_integral(A: float, sigma: float) -> float:
    """Integral of A*exp(-(x-mu)^2/(2*sigma^2)) over x = A * sigma * sqrt(2*pi)."""
    return A * sigma * np.sqrt(2.0 * np.pi)


# ---------------------------------------------------------------------------
# 1) CH3 bend: two Gaussians (means 1350–1370 and 1372–1388)
# ---------------------------------------------------------------------------

def _two_gaussians(x: np.ndarray, A1: float, mu1: float, s1: float, A2: float, mu2: float, s2: float) -> np.ndarray:
    return _gaussian(x, A1, mu1, s1) + _gaussian(x, A2, mu2, s2)


def fit_ch3_bend_region(y: np.ndarray, wn: np.ndarray) -> Tuple[float, float]:
    """
    Fit two Gaussians in CH3 bend region. Means constrained to [1350,1370] and [1372,1388].
    Returns (integral_band1, integral_band2). On failure returns (nan, nan).
    """
    lo, hi = 1330.0, 1395.0
    m = (wn >= lo) & (wn <= hi)
    if np.sum(m) < 10:
        return np.nan, np.nan
    x = wn[m].astype(np.float64)
    z = np.clip(y[m].astype(np.float64), 0, None)

    # Initial guess: two peaks
    mu1_0, mu2_0 = 1360.0, 1380.0
    A1_0 = np.max(z) * 0.5
    A2_0 = np.max(z) * 0.5
    s0 = 8.0

    p0 = [A1_0, mu1_0, s0, A2_0, mu2_0, s0]
    lb = [1e-6, 1350.0, 2.0, 1e-6, 1372.0, 2.0]
    ub = [np.max(z) * 2, 1370.0, 25.0, np.max(z) * 2, 1388.0, 25.0]
    try:
        popt, _ = curve_fit(
            _two_gaussians, x, z, p0=p0,
            bounds=(lb, ub), method="trf", max_nfev=500
        )
        A1, mu1, s1, A2, mu2, s2 = popt
        I1 = _gaussian_integral(A1, s1)
        I2 = _gaussian_integral(A2, s2)
        return I1, I2
    except Exception:
        return np.nan, np.nan


def ch3_bend_integrals(X: np.ndarray, wn: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """For each spectrum fit CH3 bend and return (I_low, I_high) arrays [num_samples]."""
    n = X.shape[0]
    I_low = np.full(n, np.nan, dtype=np.float64)
    I_high = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        I_low[i], I_high[i] = fit_ch3_bend_region(X[i], wn)
    return I_low, I_high


# ---------------------------------------------------------------------------
# 4) C–H 2800–3000: four Gaussians (CH3: 2945–2970, 2865–2885; CH2: 2915–2935, 2840–2865)
# ---------------------------------------------------------------------------

def _four_gaussians(
    x: np.ndarray,
    A1: float, mu1: float, s1: float,
    A2: float, mu2: float, s2: float,
    A3: float, mu3: float, s3: float,
    A4: float, mu4: float, s4: float,
) -> np.ndarray:
    return (
        _gaussian(x, A1, mu1, s1) + _gaussian(x, A2, mu2, s2)
        + _gaussian(x, A3, mu3, s3) + _gaussian(x, A4, mu4, s4)
    )


def fit_ch_region_four_bands(y: np.ndarray, wn: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Fit 4 Gaussians in C–H stretch. Mean bounds (cm⁻¹):
    band1: 2945–2970 (CH3 asym), band2: 2865–2885 (CH3 sym),
    band3: 2915–2935 (CH2), band4: 2840–2865 (CH2).
    Returns (I1, I2, I3, I4) integrals. On failure (nan,nan,nan,nan).
    """
    lo, hi = 2820.0, 2995.0
    m = (wn >= lo) & (wn <= hi)
    if np.sum(m) < 15:
        return np.nan, np.nan, np.nan, np.nan
    x = wn[m].astype(np.float64)
    z = np.clip(y[m].astype(np.float64), 0, None)

    # Initial means (order: high wn to low): CH3_a, CH3_s, CH2, CH2_low
    mu1_0, mu2_0, mu3_0, mu4_0 = 2958.0, 2875.0, 2925.0, 2852.0
    A0 = np.max(z) * 0.25
    s0 = 12.0
    p0 = [A0, mu1_0, s0, A0, mu2_0, s0, A0, mu3_0, s0, A0, mu4_0, s0]
    lb = [
        1e-6, 2945.0, 3.0, 1e-6, 2865.0, 3.0, 1e-6, 2915.0, 3.0, 1e-6, 2840.0, 3.0
    ]
    ub = [
        np.max(z) * 2, 2970.0, 35.0, np.max(z) * 2, 2885.0, 35.0,
        np.max(z) * 2, 2935.0, 35.0, np.max(z) * 2, 2865.0, 35.0
    ]
    try:
        popt, _ = curve_fit(
            _four_gaussians, x, z, p0=p0,
            bounds=(lb, ub), method="trf", max_nfev=800
        )
        integrals = [_gaussian_integral(popt[j], popt[j + 2]) for j in (0, 3, 6, 9)]
        return tuple(integrals)
    except Exception:
        return np.nan, np.nan, np.nan, np.nan


def ch_four_band_integrals(X: np.ndarray, wn: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (I_CH3_high, I_CH3_low, I_CH2_high, I_CH2_low) each [num_samples]."""
    n = X.shape[0]
    I1 = np.full(n, np.nan, dtype=np.float64)
    I2 = np.full(n, np.nan, dtype=np.float64)
    I3 = np.full(n, np.nan, dtype=np.float64)
    I4 = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        i1, i2, i3, i4 = fit_ch_region_four_bands(X[i], wn)
        I1[i], I2[i], I3[i], I4[i] = i1, i2, i3, i4
    return I1, I2, I3, I4


# ---------------------------------------------------------------------------
# Preprocess and compute all band intensities
# ---------------------------------------------------------------------------

def compute_band_intensities(X: np.ndarray, wn: np.ndarray) -> pd.DataFrame:
    """
    X: [num_samples, spectrum_len], wn: [spectrum_len].
    Returns DataFrame with one column per band intensity.
    """
    X = np.asarray(X, dtype=np.float64)
    X = np.clip(X, 0, None)

    # 1) CH3 bend: two Gaussians
    I_ch3bend_low, I_ch3bend_high = ch3_bend_integrals(X, wn)
    I_ch3bend_total = I_ch3bend_low + I_ch3bend_high

    # 2) Carbonyl 1650–1750
    I_carbonyl = integrate_range(X, wn, 1650, 1750)
    I_hydroxyl = integrate_range(X, wn, 3200, 3600)
    I_oxy_total = I_carbonyl + I_hydroxyl

    # 3) Aromatic in-plane 1300–1000, out-of-plane 900–675
    I_arom_inplane = integrate_range(X, wn, 1300, 1000)
    I_arom_oop = integrate_range(X, wn, 900, 675)

    # 4) C–H 2800–3000: four bands (CH3 high, CH3 low, CH2 high, CH2 low)
    I_ch3_2970, I_ch3_2875, I_ch2_2930, I_ch2_2850 = ch_four_band_integrals(X, wn)
    I_ch3_total = I_ch3_2970 + I_ch3_2875
    I_ch2_total = I_ch2_2930 + I_ch2_2850
    I_ch_total = I_ch3_total + I_ch2_total

    # 5) Naphthene 2990–3100
    I_naphthene = integrate_range(X, wn, 2990, 3100)

    # 6) Saturates 1420–1480
    I_bend = integrate_range(X, wn, 1420, 1480)
    I_saturates = I_bend + I_ch_total + I_ch3bend_total

    # 7) Aromatic 1480–1640
    I_arom_1480_1640 = integrate_range(X, wn, 1480, 1640)
    I_arom_total = I_arom_inplane + I_arom_oop + I_arom_1480_1640
    ch3_ch2_ratio = safe_divide(I_ch3_total, I_ch2_total)
    naphthene_ratio = safe_divide(I_naphthene, I_arom_total)
    sat_arom_ratio = safe_divide(I_saturates,I_arom_total)
    oxy_sat_ratio = safe_divide(I_oxy_total,I_saturates)
    oxy_arom_ratio = safe_divide(I_oxy_total,I_arom_total)
    

    return pd.DataFrame({
        "I_carbonyl": I_carbonyl,
        "I_hydroxyl": I_hydroxyl,
        "I_ch3_total": I_ch3_total,
        "I_ch2_total": I_ch2_total,
        "I_saturates": I_saturates,
        "I_arom_total": I_arom_total,
        "ch3_ch2": ch3_ch2_ratio,
        "naphthene_ratio": naphthene_ratio,
        'oxy_sat_ratio': oxy_sat_ratio,
        'oxy_arom_ratio': oxy_arom_ratio,
        'sat_arom_ratio': sat_arom_ratio,
    })


def compute_ir_metrics_v2(X: np.ndarray, wn: np.ndarray) -> pd.DataFrame:
    """
    Compute pure band intensities only (no ratios). Spectra are assumed normalized.
    """
    return compute_band_intensities(X, wn)


# ---------------------------------------------------------------------------
# CLI and plotting (reuse original helpers)
# ---------------------------------------------------------------------------

def find_columns_case_insensitive(df: pd.DataFrame, wanted: List[str]) -> Dict[str, str]:
    lower_map = {c.lower(): c for c in df.columns}
    return {w: lower_map[w.lower()] for w in wanted if w.lower() in lower_map}


def plot_correlation_heatmap(df: pd.DataFrame, out_path: str, title: Optional[str] = None) -> None:
    corr = df.corr(numeric_only=True, method="pearson")
    plt.figure(figsize=(1.5 + 0.5 * corr.shape[1], 1.5 + 0.5 * corr.shape[0]))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=False, cbar=True)
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_pairplot(df: pd.DataFrame, out_path: str, corner: bool = False, height: float = 2.2) -> None:
    num_df = df.select_dtypes(include=[np.number]).dropna(how="any")
    if num_df.shape[1] < 2:
        print("Not enough numeric columns for pairplot")
        return
    g = sns.pairplot(
        num_df, corner=corner, diag_kind="kde", height=height,
        plot_kws={"s": 14, "alpha": 0.6, "edgecolor": "none"},
        diag_kws={"fill": True},
    )
    g.figure.savefig(out_path, dpi=320, bbox_inches="tight")
    plt.close(g.figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="IR metrics v2: Gaussian-fitted bands + range integrals")
    parser.add_argument(
        "--spectra_npy",
        type=str,
        default="/home/d/ir_spectra/experiments/normalize_spectra/normalized_spectra_fraction_kb_emsc_all.npy",
        help="Path to normalized spectra .npy [num_samples, spectrum_len]",
    )
    parser.add_argument("--wn_start", type=int, default=400, help="Wavenumber start (cm^-1)")
    parser.add_argument("--wn_step", type=int, default=1, help="Wavenumber step (cm^-1)")
    parser.add_argument(
        "--out_dir",
        type=str,
        default="/home/d/ir_spectra/experiments/experimental/ir_metrics_v2_outputs_kb_emsc",
        help="Directory to save outputs",
    )
    parser.add_argument(
        "--targets_csv",
        type=str,
        default="/home/d/ir_spectra/experiments/loocv_bandit_hpo/updated_params_english.csv",
        help="CSV with target columns",
    )
    parser.add_argument("--targets_cols", type=str, default="micro_coke,coke_output", help="Target column names")
    args = parser.parse_args()

    if not os.path.exists(args.spectra_npy):
        raise FileNotFoundError(f"Spectra file not found: {args.spectra_npy}")

    os.makedirs(args.out_dir, exist_ok=True)

    X = np.load(args.spectra_npy)
    if X.ndim != 2:
        raise ValueError("Spectra must be 2D [num_samples, spectrum_len]")
    spectrum_len = int(X.shape[1])
    wn = build_wavenumber_axis(spectrum_len, start_cm1=args.wn_start, step_cm1=args.wn_step)

    print("Computing v2 band intensities (Gaussian fits + integrals)...")
    metrics_df = compute_ir_metrics_v2(X.astype(np.float64, copy=False), wn)
    metrics_csv = os.path.join(args.out_dir, "ir_metrics_v2.csv")
    metrics_df.to_csv(metrics_csv, index=False)

    combined_df = metrics_df.copy()
    if args.targets_csv and os.path.exists(args.targets_csv):
        targets_df = pd.read_csv(args.targets_csv)
        wanted = [s.strip() for s in str(args.targets_cols).split(",") if s.strip()]
        col_map = find_columns_case_insensitive(targets_df, wanted)
        if col_map:
            n = min(len(combined_df), len(targets_df))
            for wanted_name, actual_name in col_map.items():
                combined_df[wanted_name] = pd.to_numeric(targets_df.loc[: n - 1, actual_name], errors="coerce").values
        else:
            print("Warning: none of the requested target columns were found")
    else:
        if args.targets_csv:
            print(f"Warning: targets CSV not found: {args.targets_csv}")

    combined_csv = os.path.join(args.out_dir, "ir_metrics_v2_with_targets.csv")
    combined_df.to_csv(combined_csv, index=False)

    heatmap_path = os.path.join(args.out_dir, "correlation_heatmap_v2.png")
    plot_correlation_heatmap(combined_df, heatmap_path, title="IR Metrics v2 Correlation")
    plot_pairplot(combined_df, os.path.join(args.out_dir, "pairplot_v2_corner.png"), corner=True, height=2.4)

    print("✅ IR metrics v2 computed and saved")
    print(f"Metrics (pure band values): {metrics_csv}")
    print(f"Heatmap: {heatmap_path}")


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True)
    main()
