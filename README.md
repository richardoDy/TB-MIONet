# TB-MIONet

Multi-input neural operator for fast prediction and inverse design of laser thermal blooming.

## Overview

TB-MIONet (Thermal Blooming Multi-Input Neural Operator Network) learns the direct mapping from initial optical fields and thermal blooming parameters to target-plane intensity distribution. This repository contains the complete implementation for:

- **Accurate forward prediction**: Mean SSIM 0.989 with ~70× speedup over phase-screen method
- **Fast parameter optimization**: 53× faster power sweeps via surrogate evaluation
- **Differentiability-enabled inverse design**: Gradient-based inference of initial laser power from target intensity (~10 seconds)
- **Comprehensive validation**: Statistical evaluation across 100 independent test configurations

## Requirements

- MATLAB R2023b or later
- Deep Learning Toolbox
- Parallel Computing Toolbox
- NVIDIA GPU with ≥ 8 GB VRAM (tested on RTX 5080)

## Files

| File | Description |
|---|---|
| `train_TB_MIONet.m` | Network training with Adam optimizer and cosine annealing scheduler. Training dataset (~3.0 × 10⁶ samples) is **not included** |
| `Forward_scan_MIONet.m` | Forward parameter sweep for power optimization (40 discrete power levels) |
| `independent_tests100.m` | Batch evaluation over 100 independent test configurations, producing SSIM and nMSE statistics |
| `inverse_TB_MIONet.m` | Inverse design: gradient-based retrieval of initial laser power P₀ from desired target-plane peak intensity |
| `utils/` | Sub-functions including forward prediction and propagation helpers |
| `models/TB_MIONet_weights.mat` | Pre-trained model weights (13 MB) — sufficient for running predictions and inverse design without retraining |

## Usage

Run the scripts directly in MATLAB. Each script is self-contained and configured with default parameters described in the manuscript.

For forward prediction, run `Forward_scan_MIONet.m`. For batch statistical evaluation, run `independent_tests100.m`. For inverse design, run `inverse_TB_MIONet.m`. Training requires manual preparation of the dataset (see below).

## Data

The training dataset (2,329 configurations, ~3.0 × 10⁶ samples generated via Latin hypercube sampling) is not included due to file size limitations. It is available from the corresponding author upon request.

The pre-trained model weights (`models/TB_MIONet_weights.mat`) are included and sufficient to reproduce all results in the manuscript.

## Reproducibility

All scripts use fixed random seeds for sampling, initialization, and shuffling to ensure deterministic behavior.

## License

MIT License — see the LICENSE file for details.

## Citation

If you use this code, please cite:
[Citation to be added upon publication]
Yu Deng — dengyu94@sicnu.edu.cn / dengyu94@163.com
Department of Physics, Sichuan Normal University, Chengdu, China
