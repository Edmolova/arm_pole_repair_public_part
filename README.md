# Arm Pole Repair - Public Part

This repository releases the code for two companion papers on robotic road surface defect inspection and repair.

## Papers

### Paper 1 — Inspection
**"Road surface defect inspection via robotic calibration and geometric projection-based annotation propagation"**

*Automation in Construction*, vol. 191, 2026, 107185. DOI: [10.1016/j.autcon.2026.107185](https://doi.org/10.1016/j.autcon.2026.107185)

### Paper 2 — Repair
**"A Heterogeneous Dual-Robot System for Asphalt Defect Filling and Leveling with Geometry- and Volume-Aware Cooperative Planning"**

Wei Xu, Xu Yang, Di Wu, Yukang Zhang, Fenghao Zhang.

## Contents

### Paper 1 — Inspection pipeline
- `segmentation/` - Dual-branch RGB+Geometric segmentation network (DeepLabV3+ RGBD)
- `inference/` - Inference pipeline for defect segmentation and 3D reconstruction
- `annotation/` - GPAA (Geometric Projection-based Automatic Annotation) tools
- `measurement/volume_depth.py` - Volume measurement from depth images

### Paper 2 — Cooperative repair planning
- `min_circle_pit/` - DWPP (Depth-Weighted Point Placement) core: a warm-start adaptive incremental PSO for fill-point planning
- `measurement/fill_point.py` - DWPP wrapper: converts a defect mask + depth map into physical fill points
- `path_flow/` - ASF (Adaptive Sinkhorn Flow) core: Sinkhorn optimal-transport + LQR coverage-trajectory solver
- `planning/path_extractor.py` - ASF wrapper: adaptive parameter selection and length-feedback trajectory generation

## Installation

Paper 1 (segmentation / inference / annotation / volume measurement):

```bash
pip install torch torchvision opencv-python open3d scikit-learn scipy matplotlib pyyaml numpy pillow tqdm
```

Paper 2 (DWPP):

```bash
pip install numpy shapely opencv-python pyyaml matplotlib
```

Paper 2 (ASF, in addition to `numpy opencv-python`):

```bash
pip install jax jaxlib ott-jax lqrax tqdm matplotlib
```

## Pre-trained Weights

Pre-trained model weights are available for download:
- **Baidu Netdisk**: https://pan.baidu.com/s/1285iw3UL7PI0_TW1npv1dw?pwd=8m4s
  - Extracted code: 8m4s

Models included:
- `deeplabv3plus_rgbd_geom_merged_pole_20260419_110006.pth`
- `depth_unet_aspp_geom_merged_pole_20260419_115321.pth`

## Citation

If you use this code, please cite the corresponding paper(s).

```bibtex
@article{paper1,
  title   = {Road surface defect inspection via robotic calibration and geometric projection-based annotation propagation},
  author  = {Xu, Wei and Yang, Xu and Wu, Di and Zhang, Yukang and Zhang, Fenghao},
  journal = {Automation in Construction},
  volume  = {191},
  pages   = {107185},
  year    = {2026},
  doi     = {10.1016/j.autcon.2026.107185}
}

@article{paper2,
  title  = {A Heterogeneous Dual-Robot System for Asphalt Defect Filling and Leveling with Geometry- and Volume-Aware Cooperative Planning},
  author = {Xu, Wei and Yang, Xu and Wu, Di and Zhang, Yukang and Zhang, Fenghao}
}
```
