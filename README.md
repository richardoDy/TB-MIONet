# TB-MIONet

Multi-input neural operator for fast prediction and inverse design of laser thermal blooming.

## Overview

TB-MIONet (Thermal Blooming Multi-Input Neural Operator Network) learns the direct mapping from initial optical fields and thermal blooming parameters to the target-plane intensity distribution. This repository contains the complete implementation for:

- **Accurate forward prediction**: mean SSIM 0.989 over 100 independent test configurations, with a same-hardware speedup of over 1000x (GPU) and 500x (CPU) relative to the phase-screen method (PSM)
- **Fast system optimization**: about two orders of magnitude faster forward parameter sweeps
- **Differentiability-enabled inverse design**: gradient-based retrieval of the initial laser power from a target intensity in about 1 second
- **Comprehensive validation**: statistical evaluation across 100 independent test configurations

## Requirements

- MATLAB R2023b or later
- Deep Learning Toolbox
- Parallel Computing Toolbox
- NVIDIA GPU (tested on RTX 5080)

## Files

| File | Description |
| --- | --- |
| `train_TB_MIONet.m` | Training script with Adam optimizer and cosine annealing. Training dataset is not included |
| `predict_TB_MIONet.m` | Forward prediction (one-shot inference) |
| `mionet_predict_oneshot.m` | One-shot inference: branch networks computed once, trunk network for all target-plane points in a single batch |
| `Forward_scan_MIONet.m` | Forward parameter sweep for power optimization |
| `independent_tests100.m` | Evaluation on the 100 independent test configurations |
| `inverse_design.m` | Inverse design via gradient-based optimization |
| `models/TB_MIONet_weights.mat` | Pre-trained model weights (13 MB), sufficient for prediction and inverse design without retraining |
| `utils/` | Helper functions |

## Usage

Run the scripts directly in MATLAB. Each script is self-contained and configured with default parameters described in the manuscript. For forward prediction, run `predict_TB_MIONet.m` or `Forward_scan_MIONet.m`. For batch statistical evaluation, run `independent_tests100.m`. For inverse design, run `inverse_design.m`.

## Notes

The dimensionless operator inputs are the thermal distortion parameter `N`, the absorption parameter `NE = alpha*z0`, and the diffraction parameter `NF = k*w0^2/z0 = 2*pi*w0^2/(lambda*z0)`. Prediction uses one-shot inference (`mionet_predict_oneshot.m`), which evaluates the branch networks once per field and the trunk network for all 256 x 256 target-plane points in a single batch.

## Data

The training dataset (2,329 configurations generated via Latin hypercube sampling) is not included due to file size limitations. It is available from the corresponding author upon request. The pre-trained model weights (`models/TB_MIONet_weights.mat`) are included and sufficient to reproduce all results in the manuscript.

## Reproducibility

All scripts use fixed random seeds for sampling, initialization, and shuffling to ensure deterministic behavior.

## License

MIT License - see the LICENSE file for details.

## Citation

If you use this code, please cite:
[Citation to be added upon publication]
Yu Deng - dengyu94@sicnu.edu.cn / dengyu94@163.com
Department of Physics, Sichuan Normal University, Chengdu, China
