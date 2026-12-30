# CSRT-Fuse

**Spatial Identifiability and Cross-Region Leakage Control in Hyperspectral and Multispectral Image Fusion**

[CSRT-Fuse](csrt_fuse/model.py) reconstructs a high-resolution hyperspectral image from a low-resolution HSI and a registered high-resolution MSI. The MSI determines a spectral prior and spatial transfer weights. The HSI provides the spectral residual to distribute across the fine grid.

![CSRT-Fuse architecture](docs/architecture.png)

- [Destination-Aware Transfer Regularization (DATR)](csrt_fuse/datr.py) distinguishes leakage into a competing region from leakage outside both regions. It also controls how much of a change stays in its source region.
- [Nullspace-Invariant Residual Calibration (NIRC)](csrt_fuse/nirc.py) corrects residuals visible to the MSI. With the MSI and coefficients fixed, changes in the null space of the MSI response leave the calibration unchanged.

## Quick start

Run the commands from the repository root with Python 3.10 or later. For GPU execution, install a CUDA build of PyTorch and pass `--device cuda` to the training or inference command.

```bash
python -m pip install -r requirements.txt
python verify.py --scene PaviaU --scale 4 --seed 17
```

The [12 checkpoints](pretrained/index.csv) cover PaviaU, Houston18 and Chikusei. Each contains both trained priors, the fitted spectral map and 24 transfer and correction coefficients. The 4× experiments use seeds 17, 43 and 73. The 3× experiments use seed 17.

Run `python verify.py` to check all checkpoint hashes, load the spectral references, compare sampled predictions on synthetic inputs and repeat 93 coefficient fits from stored training statistics. These checks run on CPU without scene data. Run `python -m unittest discover -s tests -v` for numerical and protocol tests.

## Inference

The following example trains two small priors for two updates each on a synthetic 12-band scene, saves a test window and reconstructs it with the saved model.

```bash
python demo.py --scale 4 --output outputs/example
python predict.py --checkpoint outputs/example/Example.pt --input outputs/example/window.npz --output outputs/fused.npy
```

For a pretrained model, supply normalized float32 arrays in height, width, channels order. Match the scene's band order and the four MSI responses in the [observation model](csrt_fuse/geometry.py). Here, `b` is the HSI band count.

| Scale | LR-HSI `H` | HR-MSI `M` | Fused HSI |
|---|---|---|---|
| 4× | 18 × 18 × b | 72 × 72 × 4 | 72 × 72 × b |
| 3× | 24 × 24 × b | 72 × 72 × 4 | 72 × 72 × b |

```python
from csrt_fuse import load_model
from csrt_fuse.reproduction import test_input

model = load_model("pretrained/PaviaU_x4_s17.pt", device="cpu")
H, M = test_input(model.bands, model.scale)  # Synthetic example
fused = model(H, M)
print(fused.shape)  # (72, 72, 103)
```

For your own images, store the arrays under the keys `H` and `M` in an NPZ file and pass it to `predict.py` with the corresponding checkpoint. The script averages overlapping windows. Both fine-grid dimensions must be at least 72 and divisible by the scale.

## Evaluate the scene models

Obtain the original cubes separately and place them in `data/`. The [dataset index](reproduction/datasets.csv) gives the SHA-256 digests of the reference MAT files. Houston18 uses the 48-band subset distributed by Data-CSHSI for the 2018 IEEE GRSS Data Fusion Contest Houston scene. Use the supplied 210 × 954 grid with its matching seven-class map for paired measurements.

| File | Height × width × bands | MATLAB key | Divisor | Split axis |
|---|---|---|---:|---|
| PaviaU.mat | 610 × 340 × 103 | `paviaU` | 10000 | Rows |
| Houston18.mat | 210 × 954 × 48 | `ori_data` | 1 | Columns |
| Chikusei.mat | 2517 × 2335 × 128 | `chikusei` | 10000 | Rows |

The [loader](csrt_fuse/data.py) also accepts an unscaled HWC array named `<scene>.npy`. Supply one file per scene. The loader applies the divisor, reserves 24 pixels between strips and simulates observations independently for training, validation and testing.

```bash
python benchmark.py --data-dir data --device cuda
python evaluate.py --scene PaviaU --data data/PaviaU.mat --checkpoint pretrained/PaviaU_x4_s17.pt --split test --device cuda --output outputs/metrics.json
```

The benchmark writes PSNR, SAM in degrees, ERGAS, RMSE and SSIM to `outputs/benchmark.csv`. Each run includes differences from the [recorded test scores](reproduction/scores.csv). The benchmark averages seeds within each scene, then gives each scene equal weight. To evaluate one run, add `--scene PaviaU --scale 4 --seed 17` to the benchmark command.

## Train from scratch

Train one model per scene, scale and seed. The training command computes its own [calibration reference](csrt_fuse/calibration.py) from the training strip.

```bash
python train.py --scene PaviaU --data data/PaviaU.mat --scale 4 --seed 17 --device cuda --save-priors checkpoints/priors --save-reference checkpoints/PaviaU_x4_s17.npz
```

Each prior receives 12,000 updates. Validation selects exponential moving average weights using RMSE and spectral angle. The [spectral fit](csrt_fuse/spectral.py) uses 192 training windows. The [joint fit](csrt_fuse/fitting.py) uses the first 64 to estimate the coefficients under a noise constraint. The final model is saved to `checkpoints/PaviaU_x4_s17.pt`.

To recompute the joint fit from the scene with fixed priors and spectral map, use the following command.

```bash
python train.py --scene PaviaU --data data/PaviaU.mat --scale 4 --seed 17 --device cuda --reuse pretrained/PaviaU_x4_s17.pt
```

Add `--reference reproduction/references/PaviaU_x4_s17.npz` to this command to refit the spectral map as well. Match the reference to the scene, scale and seed. The experiments used Python 3.10.20, PyTorch 2.11.0+cu128, NumPy 2.2.6, SciPy 1.15.3 and h5py 3.16.0. Solver precision and GPU kernels can affect independently fitted parameters.

## Ablations and two-source measurements

Use the [stored training statistics](reproduction/fits) to refit model variants without loading any images. Run `python refit.py --help` for the full list of variants.

```bash
python refit.py --scene PaviaU --scale 4 --seed 17 --variants full base datr_only nirc_only
python evaluate.py --scene PaviaU --data data/PaviaU.mat --checkpoint checkpoints/PaviaU_x4_s17_base.pt
```

For two-source measurements, supply a land-cover map aligned with the original scene. The [label index](reproduction/labels.csv) lists sources and checksums. The MATLAB keys are `paviaU_gt` for PaviaU, `map` for Houston18 and `gt` for Chikusei. Labels are used only for selecting test pairs.

```bash
python paired.py --scene PaviaU --data data/PaviaU.mat --labels data/PaviaU_gt.mat --scale 4 --output outputs/pavia_pairs.csv
```

The script selects two 48-pixel regions from different classes in each feasible disjoint test window and measures their [four-sign responses](csrt_fuse/interventions.py). It evaluates the full and base models at 4× and the full model at 3×.
