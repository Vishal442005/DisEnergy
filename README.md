# DisEnergy

**A Zero-Parameter, Affine-Invariant Multi-Scale Dirichlet–Wasserstein Geometric/Topological Operator and Hybrid Neural Prior**

[![CI](https://github.com/Vishal442005/DisEnergy/actions/workflows/ci.yml/badge.svg)](https://github.com/Vishal442005/DisEnergy/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## Positioning & Scope

**DisEnergy** is designed specifically as a **closed-form mathematical imaging operator and hybrid neural structural prior** (for 2D images and 3D volumes), not a standalone replacement for large supervised deep segmentation models on clean, densely annotated natural images. It excels in three concrete mathematical-imaging regimes:

1. **Zero-Parameter Stress Dominance (Low-SNR & Affine Shift Regimes):** Provably invariant to arbitrary affine photometric transforms ($aI + c\mathbf{1}$) with $O(1/w_s^{d/2})$ stochastic noise attenuation via Moran's-$I$ inverse-entropy fusion—retaining **#1 ranking at `10 dB` Gaussian/Rician/Speckle noise** (`0.546–0.586` DSC on ECSSD vs. `0.097` for zero-shot SAM ViT-B and `0.330–0.403` for classical baselines) and **#1 across all contrast/brightness shifts**.
2. **Box-Free Boundary Precision & Topology Extraction:** Lifts multi-scale divergence fields into a 3D energy-elevation manifold ($\mathcal{M}_{\mathrm{fused}}$) driving **crest-snapping topological watershed masks** and **cubical persistent homology ($H_0, H_1, H_2$)** across 2D and 3D modalities.
3. **Hybrid Neural Inductive Prior (`DisEnergyNet`):** Injects multi-scale manifold channels into lightweight segmentation backbones (`UNet`, `UNet++`, `UNet_3D`) to stabilize training and boost segmentation accuracy under severe label scarcity (`5%–25%` labels).

---

## Core Operator Architecture

1. **Dimensionally Homogeneous Local Internal Energy ($E_{\mathrm{loc}}$):** Couples mean Dirichlet gradient energy $\lVert \nabla I \rVert_F^2$ with block covariance trace $\gamma \operatorname{Tr}(\Sigma_k)$ inside a square-root normalization matching Wasserstein intensity units.
2. **Closed-Form Block Wasserstein-2 Divergence ($W_2$):** Fast separable diagonal ($O(C)$) and Tikhonov-stabilized full $C \times C$ Bures–Wasserstein ($O(C^3)$ with Daleckii–Krein Fréchet gradient stability) distances.
3. **Moran's-$I$ Regularized Inverse-Entropy Fusion:** Automatically down-weights spatially uncorrelated white/speckle noise scales without learned parameters.
4. **Dual-Task 2D & 3D Manifold Heads:** Topological watershed extraction, 2D/3D cubical persistent homology ($H_0/H_1/H_2$), and plug-in `DisEnergyNet` / `DisEnergyNet3D`.

---

## Verified Benchmark Summary (CPU + Tesla T4 GPU)

### 1. Stress Dominance, Statistical Power, & Zero-Shot Foundation Comparison
- **ECSSD Powered Wilcoxon Audit (`n=150`):** `DisEnergy` significantly outperforms `Chan_Vese` (`p_holm = 0.0229`), `Wavelet_Energy` (`p_holm = 0.0229`), `GLCM_Entropy` (`p_holm = 7.66e-8`), and `Spectral_Residual` (`p_holm = 3.80e-16`).
- **10 dB Noise & Affine-Shift Dominance (ECSSD):** Retains **`0.5455` (Gaussian), `0.5519` (Rician), `0.5862` (Speckle)** DSC at `10 dB` (vs. `0.3303–0.4025` classical baselines); #1 across clean (`0.4874`), dim-shift (`0.4289`), and bright-scale (`0.5617`) photometric perturbations.
- **Zero-Shot Foundation Comparison (`ECSSD`, `n=20`, Tesla T4 GPU):** Across clean, `15 dB`, and `10 dB` speckle noise, zero-parameter `DisEnergy` leads in **Boundary F1 (`0.3470` / `0.2982` / `0.2442`)** and **Specificity (`0.9446` / `0.9463` / `0.9354`)** — **`2.4×–4.0×` higher Boundary F1 at `10 dB`** than promptless `SAM ViT-B` (`0.1008` BF1, `0.0972` DSC) and `DINOv2-small` (`0.0605` BF1, `0.6908` coarse region DSC, `0.7409` Spec).
- **Cross-Domain Boundary & Specificity (`8` Real Datasets):** Top cross-domain Friedman rank (`1.60`) across ECSSD, DRIVE (`0.2329` Boundary F1, `55.19 px` HD95), ISIC 2018 (`0.5183` DSC, `0.9597` Specificity), MVTec AD (`0.1617` DSC, `0.8694` Specificity), and WHU Building (`0.8695` Specificity); top TDA classification MCC on EuroSAT (`0.4475`, `0.8729` AUROC) and `0.4943` Macro-F1 on PH2 (`n=200`).

### 2. Tesla T4 GPU Compute Profiling & 5-Seed Regime 2 Scarcity (`256 × 256`)
- **CPU (`i5-1335U`, `256×256`):** `20.63 ± 1.40 ms` / image, `0` trainable params (`4.6×` faster than `UNet`).
- **Tesla T4 GPU (`15.4 GB` VRAM, `256×256`):**
  - `DisEnergy_Operator`: **`19.736 ± 4.363 ms`**, **`56.92 MB` peak VRAM**, **`0` params**
  - `UNet`: `8.126 ms` (`82.16 MB`), `Attention_UNet`: `7.605 ms` (`96.16 MB`), `UNet++`: `9.879 ms` (`101.88 MB`), `SegFormer_B0`: `5.400 ms` (`42.06 MB`), `DisEnergyNet`: `21.418 ms` (`92.04 MB`).
- **5-Seed Augmented/Regularized Regime 2 Scarcity (`256×256`, T4 GPU, seeds `42–46`):**
  - **ECSSD (`5%` / `10%` / `25%` / `100%` labels):** `DisEnergyNet` achieves **`0.3717 ± 0.0975` / `0.4031 ± 0.1227` / `0.4967 ± 0.0142` / `0.5737 ± 0.0091`** DSC vs. from-scratch `Attention_UNet` (`0.0975 / 0.0998 / 0.4298 / 0.5538`) and `UNet++` (`0.1093 / 0.0611 / 0.4030 / 0.5637`) — up to **`3.8×–6.6×` higher DSC** at `5%–10%` labels (`UNet++_Pretrained` ResNet-18 reaches `0.5801 → 0.7930`).
  - **DRIVE (`5%` / `10%` / `25%` / `100%` labels):** At `5%` labels, `DisEnergyNet` achieves **`0.6275 ± 0.0443`** DSC vs. `Attention_UNet` (`0.6022 ± 0.0529`) and `UNet++` (`0.6043 ± 0.0622`), competitive with `UNet++_Pretrained` (`0.6467 ± 0.0249`).
  - **BUSI (`5%` / `10%` / `25%` / `100%` labels):** Regularized augmentation eliminates baseline collapse (`Attention_UNet = 0.1997 ± 0.0689`, `UNet++ = 0.2076 ± 0.1033`, `DisEnergyNet = 0.1903 ± 0.0801`, `UNet++_Pretrained = 0.3759 ± 0.1096` at `5%` labels; rising to `0.4531 / 0.4535 / 0.4171 / 0.5324` at `100%`).
- **3D Volumetric BraTS (`brats3d`, `64×64×64×4`, FLAIR/T1ce/T2/T1 on T4 GPU):**
  - **Zero-Shot 3D & Stress (`n=15` volumes):** `DisEnergy_3D` maintains exact affine shift invariance (`0.1496` clean = `0.1496` affine_shift, `0.1522` at `rician_10dB` vs. `3D_Gradient` `0.0523–0.0681`, `3D_Chan_Vese` `0.1601–0.1644`, `3D_Otsu` `0.1661–0.2024`) while extracting genuine 3D cubical persistence (`H_0=251.1`, `H_1=547.1`, `H_2=80.9` features/volume).
  - **3D Hybrid Scarcity (`3-seed` mean DSC):** `DisEnergyNet_3D` improves `UNet_3D` at `25%` (`0.7781` vs. `0.7729`) and `50%` (`0.7606` vs. `0.7601`) labels, reaching `0.8236` DSC at `100%` (`UNet_3D`: `0.8313`).

---

## Theoretical Guarantees (Theorems 1–6) Verified in `tests/test_theorems.py`

1. **Theorem 1 (Affine Photometric Invariance):** Exact shift and positive scale invariance $\widehat{\mathcal{D}}_s(aI + c\mathbf{1}) = \widehat{\mathcal{D}}_s(I)$.
2. **Theorem 2 (Noise Attenuation & Bures–Diagonal SNR Threshold):** $O(\sigma^2)$ noise bias cancels identically across neighbor blocks with $O(\sigma / w_s^{d/2})$ fluctuation decay; derives the explicit SNR crossover $\lVert \Sigma_{k,\mathrm{off}} - \Sigma_{j,\mathrm{off}} \rVert_F > \kappa_{\mathrm{BW}}\sigma^2\sqrt{C(C-1)/w_s^d}$ separating full $W_2^{\mathrm{Bures}}$ from $W_2^{\mathrm{diag}}$.
3. **Theorem 3 (Linear Time & Bounded Block Memory):** $O(N\cdot C + \frac{N}{w_s^2}M_r C)$ complexity ($W_2^{\mathrm{diag}}$) via separable pooling and local `unfold`.
4. **Theorem 4 (Cubical Topological Bottleneck Stability):** $d_B(\mathrm{Dgm}_q(\mathcal{M}'), \mathrm{Dgm}_q(\mathcal{M})) \le \lVert \mathcal{M}' - \mathcal{M}\rVert_\infty$.
5. **Theorem 5 (Finite-SNR Iso-Mean Texture Separability):** Strict boundary separation whenever $\lvert\sqrt{\operatorname{Tr}(\Sigma_1)} - \sqrt{\operatorname{Tr}(\Sigma_2)}\rvert > c_{\mathrm{tex}}\sigma\sqrt{C/w_s^d}$, where mean-intensity filters vanish identically.
6. **Theorem 6 (Rank-Deficient Covariance Matrix Square-Root Stability):** Tikhonov damping $\Sigma_k^{(\epsilon)} = \Sigma_k + \epsilon_{\mathrm{cov}} I$ paired with custom Daleckii–Krein Fréchet backward yields bounded condition number $1 + \lambda_{\max}/\epsilon_{\mathrm{cov}}$ and $O(\epsilon_{\mathrm{cov}}^{-1/2})$ Lipschitz stability even on constant/rank-1 patches ($w_s=2, C \ge 4$).

---

## Repository Structure

```text
DisEnergy/
├── configs/                      # default.yaml + ci_workflow.yml
├── disenergy/                    # Core 2D/3D operator (Daleckii-Krein Bures), TDA, DisEnergyNet
├── baselines/                    # Classical math + augmented DL (UNet/AttnUNet/UNet++/Pretrained/SegFormer) + SAM/DINOv2
├── data/prepare_datasets.py      # 2D & 3D (BraTS/MSD) preprocessing + leak-free nested 5-fold splits
├── experiments/                  # Benchmarking, 5-seed scarcity, 3D BraTS volumetric suite, profiling
├── analysis/                     # Metrics Reloaded, Wilcoxon+Holm, Friedman+Nemenyi, LaTeX, figures
├── tests/                        # Theorems 1–6 + Bures autograd + 3D volumetric & leakage tests
├── notebooks/
│   ├── demo_3d_manifold.ipynb
│   └── colab_gpu_benchmarks.ipynb # Turnkey T4/A100 runner (5-seed scarcity, BraTS 3D, SAM/DINOv2)
└── paper/                        # Elsevier/JMIV LaTeX source, appendix proofs, cover letter, PDF
```

---

## Quickstart

```bash
# 1. Run all theorem, rank-deficient Bures, 3D volumetric, and leakage tests
pytest -v

# 2. Synthetic smoke & profiling
python data/prepare_datasets.py --dataset synthetic --n-samples 60 --image-size 128
python experiments/run_pilot.py --max-samples 60
python experiments/run_benchmarks.py --max-test-samples 12

# 3. 5-Seed Regime 2 Scarcity & 3D BraTS Volumetric Benchmarks (GPU recommended)
python experiments/run_scarcity_and_hybrid.py --split-json data/splits/busi.json --out-dir outputs/busi_scarcity_gpu --epochs 35
python experiments/run_brats_3d.py --split-json data/splits/brats3d.json --out-dir outputs/brats3d
```
