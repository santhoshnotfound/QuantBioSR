# QuantBioSR

**Beyond PSNR: Spatial-Frequency and Structural Fidelity in Quantized Neural Microscopy Reconstruction**

An exploratory computational microscopy study of how simulated low-bit neural-network weights and activations affect fluorescence microscopy reconstruction. The main question is whether conventional reconstruction metrics can miss changes to high-frequency details and filament-like structures.

![Uniform-precision benchmark](docs/figures/figure_1_uniform.png)

## Main findings

- On the BioSR Microtubules test set, U-Net weight-only INT4 reduced mean PSNR by only 0.308 dB, while relative high-frequency error against the same model's FP32 output reached 0.3284.
- At exactly 4.865594 theoretical bits per convolution weight, the U-Net structure/frequency-guided allocation (OSG-MPQ) reduced high-frequency error against FP32 from 0.1463 to 0.0608 versus a PSNR-guided allocation (58.4% lower). FP32 clDice increased from 0.9882 to 0.9965. Its SIM-reference clDice was slightly worse.
- In the DnCNN-style model, frequency-only and topology-only allocations outperformed the combined objective on several measures at the same cost. The combined objective is therefore not established as universally superior.

**Scope:** this is a simulated quantize/dequantize study, not a deployed INT4/INT8 inference engine. The reported storage is theoretical packed convolution-weight storage; it excludes FP32 biases, scale metadata and runtime overhead. Neither measured speedups nor optical resolution in nanometres are claimed.

## Results

The following means use 1,350 test pairs (150 image IDs × 9 signal levels).

| Model / precision | PSNR (dB) ↑ | SSIM ↑ | High-frequency error vs FP32 ↓ | clDice vs FP32 ↑ | clDice vs SIM ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| U-Net FP32 | 27.455 | 0.8445 | 0 | 1 | 0.8460 |
| U-Net W8A32 | 27.449 | 0.8445 | 0.0191 | 0.9986 | 0.8454 |
| U-Net W4A32 | 27.147 | 0.8291 | 0.3284 | 0.9777 | 0.8465 |
| U-Net PSNR-MPQ, 4.865594 bits | 27.455 | 0.8440 | 0.1463 | 0.9882 | 0.8473 |
| U-Net OSG-MPQ, 4.865594 bits | 27.432 | 0.8443 | 0.0608 | 0.9965 | 0.8451 |
| DnCNN-style FP32 | 27.573 | 0.8488 | 0 | 1 | 0.8544 |
| DnCNN-style W4A32 | 27.305 | 0.8399 | 0.3678 | 0.9611 | 0.8408 |
| DnCNN-style OSG-MPQ, 4.675325 bits | 27.306 | 0.8430 | 0.2441 | 0.9754 | 0.8502 |

FP32 is a computational reference, not biological truth. SIM is the experimental reconstruction reference, not an annotated microtubule segmentation.

![U-Net allocation tradeoffs](docs/figures/figure_2_mpq.png)

![Representative microscopy reconstruction and residual maps](docs/figures/figure_3_microscopy.png)

Representative image 061, signal level 5, selected by median spectral improvement. Intensities use a shared display range and error maps share their own range. BioSR image data: Qiao and Li (2020), CC BY 4.0; prepared subset from DeepTrackAI. No physical scale bar is asserted.

## Experimental design

- **Dataset:** DeepTrackAI preprocessed BioSR Microtubules, 128 × 128 pixel grayscale paired images. 6,000 training pairs, 500 validation pairs, 256 activation calibration pairs, and 1,350 test pairs. Split seed 42.
- **Models:** residual U-Net (13 quantizable convolution/transposed-convolution layers, 465,216 weights) and a DnCNN-inspired residual CNN without batch normalization (14 layers, 443,520 weights).
- **Training:** five epochs, L1 loss, Adam (learning rate 0.0001), batch size 8; one seed; minimum validation-loss checkpoint.
- **Precision:** FP32 and uniform simulated weight INT8/INT4 for both; U-Net additionally FP16 and simulated INT8 layer-output activations.
- **Metrics:** SIM-target PSNR and SSIM; complex FFT-band relative errors; clDice, tolerant skeleton F1, endpoint-count and connected-component-count errors.
- **Allocation:** validation-set one-layer-at-a-time INT4/INT8 comparisons, normalized nonnegative frequency/topology/reconstruction recovery, exact binary subset search under a convolution-weight bit cap. Combined objective weights 0.4/0.4/0.2. Compare PSNR-only, frequency-only, topology-only and closest-cost random allocations.
- **Statistics:** paired differences averaged across nine signal levels per image ID; 10,000 cluster bootstrap draws and sign-flip Monte Carlo replicates; Holm correction across each analysis family. Specimen-level independence is not verified.

![Robustness to threshold selection](docs/figures/figure_4_threshold.png)

The test results support a difference between fidelity to the original network and agreement with SIM; the study does not prove real-world biological validity or generalization to other microscopes, cellular structures, training seeds or hardware.

## Reproduce

See [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for setup, exact dataset revision, run order and the verification commands. The scripts expect to be run from the project root and use CUDA where neural inference is required. No original TIFFs are required to audit the result CSVs.

```bash
python scripts/verify_research_bundle.py
python scripts/make_manuscript_figures.py
```

## Project structure

```text
quantbiosr/
  models/                 Residual networks and simulated quantization
  metrics/                Fourier and structural fidelity metrics
  scripts/                Training, evaluation, allocation, statistics and plots
  data/                   Split CSVs and pinned manifest; TIFFs downloaded separately
  checkpoints/            Best FP32 checkpoints
  results/                Benchmark CSVs, allocation JSONs and original plots
  docs/                   Reproduction instructions and manuscript figures
  environment_freeze.txt  Recorded Windows/CUDA environment
  biosr_commit.txt        Pinned dataset commit
```

## References and attribution

- Qiao, C., et al. (2021). *Evaluation and development of deep neural networks for image super-resolution in optical microscopy*. Nature Methods 18, 194–202. https://doi.org/10.1038/s41592-020-01048-5
- Qiao, C., and Li, D. (2020). *BioSR: a biological image dataset for super-resolution microscopy*. https://doi.org/10.6084/m9.figshare.13264793.v9
- [DeepTrackAI preprocessed BioSR dataset](https://github.com/DeepTrackAI/biosr_dataset), CC BY 4.0.
- Ronneberger, O., Fischer, P., and Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. https://arxiv.org/abs/1505.04597
- Zhang, K., et al. (2017). *Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising*. https://doi.org/10.1109/TIP.2017.2662206
- Shit, S., et al. (2021). *clDice — A Novel Topology-Preserving Loss Function for Tubular Structure Segmentation*. https://openaccess.thecvf.com/content/CVPR2021/html/Shit_clDice_-_A_Novel_Topology-Preserving_Loss_Function_for_Tubular_Structure_CVPR_2021_paper.html

This is a research prototype and an unpublished exploratory study. The BioSR dataset and derived exemplars retain the original data attribution; confirm the code and model-weight release license before making the repository public.
