# Multicomponent Oil Spectra

Reproducibility code for the article **Characterizing functional group composition of needle coke feedstocks**.

This repository intentionally contains code only. Large input/output datasets are distributed separately via Zenodo.

## Layout

- `experimental/compute_ir_metrics_v2.py`
  - Computes IR descriptors from spectra.
- `experimental/mcr_from_lib_kennard_stone.py`
  - MCR-ALS decomposition with Kennard-Stone initialization (`pymcr` backend).
- `md/fit_molecule_fingerprints.py`
  - Fits molecule-level fingerprints from spectra/composition data.
- `md/synthesize_spectra.py`
  - Constructs synthetic spectra from fitted fingerprints and sampled compositions.
- `md/evaluate_molecule_inference_from_fp.py`
  - Predicts molecule composition from spectra via NNLS.
- `md/utils.py`, `md/chem_utils.py`
  - Shared utility and chemistry helper modules.

## Environment

Install dependencies in a clean environment:

```bash
pip install -r requirements.txt
```

Note: `rdkit` can require channel-specific installation in some environments.

## Data availability (Zenodo)

Data is not stored in this GitHub repository.

1. Download the publication datasets from Zenodo (DOI/link to be added by authors).
2. Place the files in your preferred local data directory.
3. Update default input paths in scripts (or pass CLI arguments) to match your local layout.

## Typical usage

Run scripts from this directory, for example:

```bash
python experimental/compute_ir_metrics_v2.py --help
python experimental/mcr_from_lib_kennard_stone.py --help
python md/fit_molecule_fingerprints.py --help
python md/synthesize_spectra.py --help
python md/evaluate_molecule_inference_from_fp.py --help
```

## Inputs and outputs

- Experimental scripts consume preprocessed spectra (`.npy`) and produce descriptor tables / MCR outputs.
- MD scripts consume LMDB datasets and produce fitted fingerprints, synthetic spectra, and inference metrics.
- Input path defaults inside scripts should be adjusted if datasets are relocated for publication.
