# [ROB 535 Project] Online Feature Voxel Mapping for Real-time Scalable Open-Vocabulary 3D Perception

**Wenjun Cheng, Ruey Day, Junwoon Lee** (Team 32)
ROB 535 course project, Robotics Department, University of Michigan

## Overview

This project extends our prior work [LatentAM](https://github.com/UMich-SSI-Lab/latentam) to scalable open-vocabulary mapping of large outdoor scenes, as in autonomous driving.

LatentAM attaches compact latents to 3D Gaussians and optimizes them through rendering, which needs dense depth. Here, each active voxel of a sparse [fVDB](https://github.com/openvdb/fvdb-core) grid stores a compact latent instead. This supports both RGB-D and sparse RGB-LiDAR input.

- **Sparse voxel latent map.** Each observed voxel stores a low-dimensional latent instead of a full high-dimensional VLM embedding.
- **Online dictionary decoding.** VLM features are reconstructed as `g(z) = softmax(cos(zᵀW, D) / τ) D`. The projection `W` and dictionary `D` are learned online, together with the latents. Learning uses streaming k-means, a replay buffer, and a dictionary trust-region term.
- **Top-k sparse decoding.** Queries use only the k most similar dictionary atoms. This improves open-vocabulary segmentation even though feature reconstruction fidelity drops.

## Repository layout

```
run_mapping.py          # command-line entry point (all options: python run_mapping.py -h)
run_replica.bash        # Replica runner with the report's settings
run_kitti.bash          # SemanticKITTI runner with the report's settings
fvmap/
  config.py             # PipelineConfig and camera intrinsics
  pipeline.py           # MappingPipeline: online mapping, export, and evaluation
  datasets/             # Replica (RGB-D) and KITTI odometry (RGB + LiDAR) loaders
  features/             # CLIP+MobileSAMV2, HF CLIP, and RADIO (RayFronts NARADIO) extractors
  mapping/              # sparse voxel map (fVDB / hash backend)
  learning/             # online dictionary learner, streaming k-means, replay buffer
  evaluation/           # Replica and SemanticKITTI open-vocabulary segmentation metrics
  visualization/        # optional Rerun logger
tests/                  # unit tests
```

## Installation

The code was developed on Linux with Python 3.10, PyTorch 2.8 (CUDA 12.8), and fVDB 0.3.0. The report's experiments ran on an RTX 5090.

```bash
git clone https://github.com/junwoonlee/ROB535-Online-Feature-Voxel-Mapping.git
cd ROB535-Online-Feature-Voxel-Mapping
conda env create -f environment.yml      # installs torch 2.8.0+cu128, fvdb-core, maskclip_onnx, rerun, ...
conda activate fvmap
pip install -e .
```

**Feature backends** (`--feature-backend`):

- `langslam` (default in the run scripts): CLIP (MaskCLIP ONNX) features pooled with [MobileSAMV2](https://github.com/RogerQi/MobileSAMV2) masks. MobileSAMV2 is fetched through `torch.hub` on first use, so internet access is required once.
- `rayfront_naradio`: RADIO features through the [RayFronts](https://github.com/RayFronts/RayFronts) NARADIO encoder. Clone RayFronts, install its dependencies, and point the code at it:

  ```bash
  git clone https://github.com/RayFronts/RayFronts.git third_party/RayFronts
  export RAYFRONTS_REPO=$PWD/third_party/RayFronts
  ```

- `hf`: a HuggingFace CLIP fallback (needs `transformers`).
- `dummy`: random features, for debugging the pipeline only.

## Datasets

By default the scripts look for data under `./data`. Each path can be overridden with an environment variable.

### Replica (RGB-D)

1. Download the NICE-SLAM/iMAP Replica sequences: [Replica.zip](https://cvg-data.inf.ethz.ch/nice-slam/data/Replica.zip).
2. For semantic evaluation, use the FindAnything / ConceptGraphs protocol:
   - Download the ConceptGraphs ground-truth semantic point clouds ([Google Drive](https://drive.google.com/file/d/1NhQIM5PCH5L5vkZDSRq6YF1bRaSX2aem/view)).
   - Download the CLIP text-query embeddings [`text_queries.zip`](https://github.com/ethz-mrl/OKVIS2-X/blob/main/eval/findanything/text_queries.zip) from the FindAnything evaluation.

```
data/
├── Replica/                         # REPLICA_ROOT
│   ├── cam_params.json
│   ├── room0/{results/frame*.jpg, results/depth*.png, traj.txt}
│   └── ... office4/
├── replica-semantic-gt/             # SEMANTIC_GT_ROOT (official GT)
│   └── room_0/Sequence_1/{traj_w_c.txt, saved-maps-gt/pointclouds/{pc_points.h5, pc_embeddings.h5}}
└── text_queries.zip                 # SEMANTIC_QUERY_PATH
```

You can also evaluate against the vMAP Replica semantic meshes (`<vmap_root>/room_0/habitat/{mesh_semantic.ply, info_semantic.json}`). Use `SEMANTIC_GT_SOURCE=vmap SEMANTIC_VMAP_ROOT=/path/to/vmap`.

### SemanticKITTI (RGB + LiDAR)

From the [KITTI odometry benchmark](https://www.cvlibs.net/datasets/kitti/eval_odometry.php), download:

- color images (`image_2`)
- Velodyne scans
- calibration files
- ground-truth poses

Also download the [SemanticKITTI](https://semantic-kitti.org/dataset.html) labels.

```
data/kitti/                          # KITTI_ROOT
├── sequences/00/{calib.txt, times.txt, image_2/, velodyne/, labels/}
└── poses/00.txt
```

SemanticKITTI class text queries are encoded automatically with the active feature backend.

## Usage

**Replica** (RGB-D):

```bash
REPLICA_ROOT=data/Replica SCENE=room0 bash run_replica.bash
# RADIO features
FEATURE_BACKEND=rayfront_naradio SCENE=room0 bash run_replica.bash
```

**SemanticKITTI** (RGB + LiDAR):

```bash
KITTI_ROOT=data/kitti SEQUENCE=00 bash run_kitti.bash
# RADIO features
FEATURE_BACKEND=rayfront_naradio SEQUENCE=00 bash run_kitti.bash
```

Settings such as `LATENT_DIM`, `DICTIONARY_SIZE`, `TOPK`, and `VOXEL_SIZE` can be overridden with environment variables; see the top of each script. Any extra flags are forwarded to `run_mapping.py`. For example, add `--enable-rerun` for live Rerun visualization, or `--rerun-inspection-query "car"` for a query heatmap. Run `python run_mapping.py -h` for all options.

**Outputs** (in `outputs/<dataset>/<scene>/`):

- `voxel_map.npz`: voxel coordinates, colors, and latents.
- Decoder state: projection and dictionary.
- `run_summary.json`: timing, FPS, GPU memory, and map memory.
- `semantic_eval_results.json`: mIoU, f-mIoU, and recall.

**Tests:**

```bash
python -m unittest discover -s tests
```

## Acknowledgments

This project builds on [LatentAM](https://github.com/UMich-SSI-Lab/latentam), [fVDB](https://github.com/openvdb/fvdb-core), [RayFronts](https://github.com/RayFronts/RayFronts), [MobileSAMV2](https://github.com/RogerQi/MobileSAMV2), [MaskCLIP ONNX](https://github.com/RogerQi/maskclip_onnx), and the [FindAnything](https://github.com/ethz-mrl/OKVIS2-X) / [ConceptGraphs](https://github.com/concept-graphs/concept-graphs) Replica evaluation protocol.
