- # TB-MIONet

  Multi-input neural operator for fast prediction and inverse design of laser thermal blooming.

  ## Overview

  TB-MIONet (Thermal Blooming Multi-Input Neural Operator Network) learns the direct mapping from initial optical fields and thermal blooming parameters to target-plane intensity distribution, enabling:

  - **Accurate forward prediction**: Mean SSIM 0.989 with ~70× speedup over phase-screen method
  - **Fast system optimization**: 53× faster power sweeps via surrogate evaluation
  - **Differentiability-enabled inverse design**: Gradient-based inference of initial laser power from target intensity (~10 seconds)

  ## Requirements

  - MATLAB R2023b or later
  - Deep Learning Toolbox
  - Parallel Computing Toolbox
  - NVIDIA GPU with ≥ 8 GB VRAM (tested on RTX 5080)

  ## Files

  | File                           | Description                                                 |
  | ------------------------------ | ----------------------------------------------------------- |
  | `train_TB_MIONet.m`            | Training script with Adam optimizer and cosine annealing    |
  | `utils/predict_TB_MIONet.m`    | Forward prediction using trained model                      |
  | `inverse_design.m`             | Inverse parameter retrieval via gradient-based optimization |
  | `utils/forward_P_dl2.m`        | Helper function for forward propagation                     |
  | `models/TB_MIONet_weights.mat` | Pre-trained model weights                                   |

  ```matlab
  
  ```

