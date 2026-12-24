# Reproducibility guide

## 1. Preserve the experiment

Keep a private backup of the complete original project before copying in the documentation. Do not overwrite the best checkpoints or rerun scripts just to produce the README; many scripts overwrite result files.

The experiment was run in Windows with a Python 3.12 virtual environment and CUDA-enabled PyTorch. See the included `environment_freeze.txt` for the recorded package versions (torch 2.11.0+cu128, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, scikit-image 0.26.0, tifffile 2026.12.12, matplotlib 3.11.2, tqdm 4.70.2). The original script settings fix random seeds but enable cuDNN benchmarking, so bit-identical retraining is not guaranteed. GPU model and driver were not captured in the archive.

Windows CMD, from the root of an existing project:

```cmd
.venv\Scripts\activate
python -m pip freeze
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

For a new environment, install the matching CUDA-compatible PyTorch wheel first; consult the official [PyTorch installation selector](https://pytorch.org/get-started/locally/) for platform compatibility, then install the scientific dependencies at the recorded versions where available. The freeze contains Windows-only packages and is a provenance record, not a universal cross-platform lockfile.

## 2. Data provenance and reconstruction

Upstream [DeepTrackAI/biosr_dataset](https://github.com/DeepTrackAI/biosr_dataset), revision:

```text
dce5fb8421c8e23488a0c3d22e930eafa1248044
```

The original experiment saved `data/dataset_manifest.txt` from that repository and used `scripts/download_subset.py` to select the pairs. The selected WF and GT relative paths are in `data/{train,validation,calibration}_pairs.csv`. Use a partial/sparse Git checkout to avoid downloading all TIFFs. In a fresh project with Git installed, use these commands from project root (Windows CMD):

```cmd
mkdir data
git clone --filter=blob:none --sparse https://github.com/DeepTrackAI/biosr_dataset.git data\biosr
git -C data\biosr checkout dce5fb8421c8e23488a0c3d22e930eafa1248044
git -C data\biosr ls-tree -r --name-only HEAD > data\dataset_manifest.txt
python scripts\download_subset.py
```

If the upstream Git server does not support partial clone, download may be much larger. Do not include raw TIFFs or the nested Git checkout when pushing this project. License: CC BY 4.0; retain BioSR and upstream attribution.

Pair manifests were verified to be exact outputs of sampling the manifest with Python's `random.Random(42)`: 6,000 training, 256 separate activation-calibration pairs from the training split, 500 validation from the upstream validation split. Exact path disjointness is verified, but filename uniqueness across distinct upstream directories is not equivalent to specimen independence. Test paths cover 150 target IDs and nine levels.

## 3. Checkpoints

Use the original saved weights if you want to reproduce inference:

| File | SHA-256 |
| --- | --- |
| `checkpoints/unet_fp32_best.pth` | `6b96b5b7c6bf7c10a6676c06d322503c34778ef6bee23acfabcd92f79babce3f` |
| `checkpoints/dncnn_fp32_best.pth` | `3c4839e3532866bd7761a0a7df2b6b23f977094c51653386f9a7b179dc622544` |

These are FP32 state dictionaries; the mixed-precision allocations are evaluated by simulated quantization. The archived checkpoint containers, layer key names and stored FP32 parameter sizes were inspected, but GPU inference was not independently rerun during the archive audit.

## 4. Re-run order (optional)

Run only in a separate copy. The original result files are already sufficient for writing and reviewing the study.

```cmd
python scripts\train.py
python scripts\benchmark_classical.py
python scripts\evaluate_fp32.py
python scripts\benchmark_quantization.py
python scripts\benchmark_fourier.py
python scripts\benchmark_structural.py
python scripts\benchmark_sensitivity.py
python scripts\allocate_precision.py
python scripts\benchmark_mpq.py
python scripts\benchmark_statistics.py
python scripts\benchmark_exhaustive.py
python scripts\benchmark_exhaustive_validation.py
python scripts\visualize_microscopy.py
python scripts\benchmark_threshold_robustness.py
python scripts\train_dncnn.py
python scripts\benchmark_dncnn.py
python scripts\sensitivity_dncnn.py
python scripts\allocate_dncnn.py
python scripts\benchmark_dncnn_mpq.py
python scripts\compare_architectures.py
python scripts\make_manuscript_figures.py
python scripts\verify_research_bundle.py
```

The second exhaustive script evaluates a validation shortlist, not all 8,192 allocations by inference. The original `allocate_precision.py` also enumerates every binary allocation under the cap, despite legacy output filenames referring to a 'greedy' comparison. Do not describe it as a greedy optimizer. The DnCNN PSNR comparator at nominal five bits uses 4.670130 actual bits vs OSG 4.675325; this is a near-cost comparison, not an exact match.

## 5. Minimum files to publish for a reproducible project

- All source `.py` files in `models/`, `metrics/`, and `scripts/`.
- The three split manifests, dataset Git commit and recorded environment.
- Original best checkpoint files, if the author approves releasing them.
- Summary/result CSVs, allocation JSONs, paired statistics and original plotting data. Include `mpq_unique_benchmark.csv` from both architectures, or archive them with checksums and a public dataset/release link (the verification script requires them).
- Manuscript figure PNG/PDFs and the data-attribution statement in README.

The .gitignore in this additions package excludes dataset TIFFs, environments, caches, bytecode and redundant large derived result files. Preserve complete experiment data separately. Confirm authorship and the repository code/weight license before publication. No GitHub repository has been published by this handoff.

## 6. Results audit

```cmd
python scripts\verify_research_bundle.py
```

The script checks pair paths, deterministic selection, checkpoint hashes, unique test keys, per-configuration coverage and raw-to-summary agreement for five primary metrics. It does not rerun inference, verify optical calibration, or establish specimen independence.

```cmd
python scripts\make_manuscript_figures.py
```

This regenerates the four manuscript figures. It requires saved summary CSVs and the original representative `.npz` array bundle. The microscopy figure uses stored intensities and error calculations, not synthetic images.
