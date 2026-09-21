# 3D Reconstruction Pipeline: VGGT → BA → PGSR → Mesh

End-to-end 3D reconstruction from multi-view images. PGSR is the default reconstruction and rendering backend; the original 3DGS, 2DGS, and gspl paths remain available for comparison.

## Pipeline Overview

```
Multi-view Images
    │
    ▼
[1] VGGT-OMEGA Inference (624px max)
    ├── sparse/0/         ← VGGT poses (COLMAP format)
    ├── sparse/1/         ← VGGT reference copy (for evaluation)
    └── depthimages/      ← 16-bit metric depth + confidence PNGs
    │
    ▼
[2] Bundle Adjustment (SuperPoint + LightGlue + Ceres)
    ├── Feature matching → RANSAC → Ceres BA (Cauchy loss, 150 iters)
    ├── Dense back-projection (optional, --dense-stride 4)
    ├── sparse/0/         ← overwritten with BA-optimized poses
    └── depth_params.json ← per-image scale/offset alignment
    │
    ▼
[3] PGSR Training (30K iterations by default)
    ├── Planar Gaussian representation
    ├── Single-view normal consistency
    ├── Multi-view geometry and photometric consistency
    └── output/<scene>/<run_id>/
    │
    ▼
[4] Mesh Extraction (TSDF fusion, optional)
    └── mesh/tsdf_fusion_post.ply
```

## Project Structure

```
3Dreconstruction/
├── run.py                 # Main pipeline orchestrator
├── VGGT/                  # VGGT-OMEGA inference → COLMAP + depth export
│   ├── inference.py
│   ├── export_colmap.py
│   ├── vggt_omega/        # Model code
│   └── checkpoints/       # vggt_omega_1b_512.pt (symlink)
├── BA/                    # Bundle Adjustment
│   ├── run_ba.py          # SP+LG+RANSAC+Ceres BA + dense back-projection
│   ├── evaluate.py        # ATE/RRE/RTE metrics
│   ├── lightglue/         # Feature matching
│   └── weights/           # sp_lg_100h.ckpt (symlink)
├── pgsr/                  # PGSR training, rendering, and TSDF mesh extraction
│   ├── train.py
│   ├── render.py
│   └── submodules/        # diff-plane-rasterization + simple-knn
├── gaussian-splatting/    # Original 3DGS (diff-gaussian-rasterization)
│   ├── train.py           # Training with depth reg + TrimGS
│   └── submodules/        # CUDA extensions
├── gspl/                  # gsplat-based training (joint pose optimization)
│   ├── train.py           # gsplat renderer + DefaultStrategy/MCMC + pose opt
│   ├── camera_opt.py      # CityGS CameraOptModule (SFM/MLP)
│   └── renderer.py        # gsplat renderer helpers
├── input/<scene>/
│   ├── images/            # Multi-view input images
│   ├── depthimages/       # 16-bit metric depth + confidence PNGs
│   └── sparse/
│       ├── 0/             # BA-optimized poses (PGSR default input)
│       ├── 1/             # VGGT reference (evaluation baseline)
│       └── GT/            # Optional: ground truth for pose evaluation
└── output/<scene>/<MMDD-HHMM-xxxx>/  # Timestamped runs
    ├── point_cloud/
    ├── sparse/<iter>/      # gspl: optimized COLMAP poses
    └── mesh/tsdf_fusion_post.ply  # PGSR mesh output
```

## Environment Setup

### Prerequisites

- CUDA 11.8+ toolkit
- NVIDIA GPU (≥8GB VRAM recommended)
- gcc/g++ ≥9

### 1. Create conda environment

```bash
conda create -n VGGT-3Dreconstruction python=3.11 -y
conda activate VGGT-3Dreconstruction

# Install PyTorch 2.3.1 with CUDA 11.8
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu118

# Core dependencies
pip install numpy<2 einops safetensors opencv-python tqdm pillow \
    roma kornia matplotlib scipy plyfile joblib \
    open3d==0.18.0 trimesh scikit-image \
    gsplat pycolmap
```

### 2. Build 3DGS CUDA extensions

```bash
cd gaussian-splatting/submodules/diff-gaussian-rasterization
pip install --no-build-isolation -e .
cd ../simple-knn
pip install --no-build-isolation -e .
cd ../fused-ssim
pip install --no-build-isolation -e .
cd ../../..
```

### 3. Model weights

Download and symlink the required model weights (~4.5 GB total):

```bash
# VGGT-OMEGA checkpoint
wget https://huggingface.co/facebook/VGGT-OMEGA/resolve/main/vggt_omega_1b_512.pt \
  -O VGGT/checkpoints/vggt_omega_1b_512.pt

# SuperPoint + LightGlue weights
wget https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/sp_lg_100h.ckpt \
  -O BA/weights/sp_lg_100h.ckpt
```

### 4. Verify

```bash
python -c "import torch; print(torch.cuda.is_available())"  # should print True
python -c "import gsplat; print(gsplat.__version__)"        # gsplat version
python -c "import pycolmap"                                  # pycolmap
```

## Quick Start

### Full Pipeline

```bash
# Complete run: VGGT → BA → PGSR
python run.py bike

# With PGSR mesh output
python run.py bike --mesh

# With evaluation (requires GT poses in sparse/GT/)
python run.py bike --eval --mesh
```

### Skip Stages (resume)

```bash
# Already have VGGT output
python run.py bike --skip-vggt

# Already have VGGT + BA output
python run.py bike --skip-vggt --skip-ba

# PGSR only, skip VGGT and BA
python run.py bike --skip-vggt --skip-ba --model pgsr
```

### gspl Mode (gsplat + pose optimization)

```bash
# Default strategy + pose opt (SFM mode)
python run.py bike --skip-vggt --skip-ba --model gspl

# MCMC strategy (controlled point growth, max 5M)
python run.py bike --skip-vggt --skip-ba --model gspl --strategy mcmc

# MCMC + TrimGS
python run.py bike --skip-vggt --skip-ba --model gspl --strategy mcmc --trim

# MLP pose optimization
python run.py bike --skip-vggt --skip-ba --model gspl --pose-opt-type mlp

# VGGT raw poses as input (for testing pose optimization)
python run.py bike --skip-vggt --skip-ba --model gspl --colmap-subdir 1 --pose-opt-lr 5e-5
```

### PGSR Mode (planar Gaussian surface reconstruction, default)

```bash
python run.py bike --skip-vggt --skip-ba --model pgsr --mesh
```

PGSR reads the BA result from `sparse/0` by default. Use `--colmap-subdir 1` to train from the raw VGGT poses.
The PGSR CUDA extensions are installed into the existing `VGGT-3Dreconstruction` environment:

```bash
conda activate VGGT-3Dreconstruction
pip install --no-build-isolation -e pgsr/submodules/diff-plane-rasterization
pip install --no-build-isolation -e pgsr/submodules/simple-knn
pip install iopath
git clone --depth 1 https://github.com/facebookresearch/pytorch3d.git \
  pgsr/submodules/pytorch3d
CUDA_HOME=/usr/local/cuda-11.8 FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST=8.9 \
  pip install --no-build-isolation -e pgsr/submodules/pytorch3d
```

PyTorch3D is built from the official source with CUDA 11.8 for the server's `sm_89` GPU architecture.

### 2DGS Mode (surfel-based, legacy)

```bash
python run.py bike --skip-vggt --skip-ba --model 2dgs --mesh
```

## Key Parameters

### Pipeline Control

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--model` | `pgsr` | Reconstruction backend: `pgsr`, `3dgs`, `2dgs`, `gspl` |
| `--skip-vggt` | off | Skip VGGT inference |
| `--skip-ba` | off | Skip Bundle Adjustment |
| `--skip-reconstruction` | off | Skip reconstruction training (`--skip-3dgs` alias retained) |
| `--mesh` | off | Generate mesh after training |
| `--unbounded` | off | Unbounded TSDF (for outdoor) |
| `--mesh-res` | 1024 | Marching cubes resolution |
| `--pgsr-max-depth` | 5.0 | PGSR TSDF depth truncation |
| `--pgsr-voxel-size` | 0.002 | PGSR TSDF voxel size |
| `--pgsr-use-depth-filter` | off | Filter unreliable PGSR depths before TSDF fusion |
| `--eval` | off | Run pose evaluation |

### VGGT

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--vggt-res` | 624 | VGGT inference resolution (longest edge) |

### BA

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--sp-res` | 1600 | SuperPoint resolution |
| `--tau` | 1.0 | Angular filter threshold (°) |
| `--nn-frames` | 20 | Sequential NN frames per image |
| `--sparse` | off | Sparse BA only (no dense) |
| `--dense-stride` | 4 | Dense pixel stride |
| `--dense-conf` | 0.0 | Dense confidence threshold (0=auto) |
| `--dense-ratio` | 0.2 | Fraction of stable frames |
| `--max-iter` | 150 | Ceres max iterations |

### GS Training

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--gs-iter` | 30000 | Training iterations |
| `--optimizer-type` | `sparse_adam` | 3DGS optimizer (`default`, `sparse_adam`) |
| `--trim` | off | Enable TrimGS contribution pruning |

### gspl-Specific

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--pose-opt-type` | `sfm` | Pose opt mode: `sfm` (per-cam 9D), `mlp` (shared MLP) |
| `--pose-opt-lr` | 1e-5 | Pose optimizer learning rate |
| `--colmap-subdir` | `0` | COLMAP sparse subdir (1 = VGGT raw poses) |
| `--strategy` | `default` | Densification: `default` or `mcmc` |
| `--mcmc-cap` | 5,000,000 | MCMC max GS count |
| `--mcmc-growth` | 1.05 | MCMC growth factor per step |
| `--mcmc-noise-lr` | 5e5 | MCMC position noise scale |
| `--mcmc-opacity-reg` | 0.01 | MCMC opacity regularization |
| `--mcmc-scale-reg` | 0.01 | MCMC scale regularization |

## Data Directory Semantics

| Directory | Role | Written by | Read by |
|-----------|------|-----------|---------|
| `sparse/0` | Working poses (modified) | VGGT → BA | BA, 3DGS, gspl |
| `sparse/1` | VGGT reference (read-only) | VGGT (once) | evaluate.py |
| `sparse/GT` | Ground truth (optional) | User | evaluate.py, gspl |
| `depthimages/` | Metric depth + confidence PNGs | VGGT | 3DGS, gspl |

## Depth Regularization

Two alignment methods:

| Method | File | Target | Used by |
|--------|------|--------|---------|
| Original 3DGS | `depth_params.json` | Inverse depth (`1/z`) | 3DGS + 2DGS |
| gspl metric | `depth_params_gspl.json` | Metric z-depth (`z`) | gspl |

gspl uses its own alignment: VGGT metric depth → COLMAP sparse metric z-depth (no `1/z` inversion), stored separately to avoid breaking the 3DGS pipeline.

## gspl Architecture

### Optimizer Design (matching CityGS/gsplat convention)

Each Gaussian parameter has its own single-group optimizer:

```
g.opt_means       → gs_opts["means"]
g.opt_scales      → gs_opts["scales"]
g.opt_quats       → gs_opts["quats"]
g.opt_opacities   → gs_opts["opacities"]
g.opt_sh0         → gs_opts["sh0"]
g.opt_shN         → gs_opts["shN"]
```

This is required by gsplat's `Strategy.check_sanity()` — each optimizer must have exactly one param_group for correct split/duplicate/remove operations.

### Pose Optimization (CityGS-style)

```
CameraOptModule
├── SFM mode: per-camera nn.Embedding(N, 9) → dx(3) + drot(6D)
└── MLP mode: per-camera Embedding(N, 64) → shared MLP → 9D delta

6D rotation (Zhou et al. CVPR 2019):
  drot + identity → Gram-Schmidt → 3×3 rotation matrix

Transformation:
  new_c2w = old_c2w @ [R(drot) | dx*cam_scale; 0 | 1]

Optimization:
  Adam(lr=1e-5, weight_decay=1e-6) + ExponentialLR(γ=0.01^(1/30000))
```

### Strategy Comparison

| | DefaultStrategy | MCMCStrategy |
|---|---|---|
| Growth | Split/duplicate by grad | Sample-add by opacity (5%/step) |
| Prune | Low opacity + large scale | Relocate (revive dead GS) |
| Point cap | None | 5M hard cap |
| Noise | None | Per-step MCMC noise |
| Paper | 3DGS (Kerbl et al.) | 3DGS as MCMC (arXiv:2404.09591) |

### TrimGS

Contribution-based pruning: `score = sigmoid(opacity) × max(exp(scales))`. Prunes bottom 10% every 1000 iters (3000–15000). Only activates with `--trim`.

## Credits

- VGGT-Omega: https://github.com/facebook/VGGT-Omega
- 3DGS: https://github.com/graphdeco-inria/gaussian-splatting
- 2DGS: https://github.com/hbb1/2d-gaussian-splatting
- gsplat: https://github.com/nerfstudio-project/gsplat
- CityGS: https://github.com/DgXyCc/CityGaussian
- 6D Rotation: Zhou et al., CVPR 2019
