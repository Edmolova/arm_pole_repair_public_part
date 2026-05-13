# Arm Pole Repair - Public Part

Public code release for the paper: **"Toward Automated Road Surface Defect Inspection via Robotic Calibration and Geometric Projection-based Annotation Propagation"**

## Contents

- `segmentation/` - Dual-branch RGB+Geometric segmentation network (DeepLabV3+ RGBD)
- `inference/` - Inference pipeline for defect segmentation and 3D reconstruction
- `annotation/` - GPAA (Geometric Projection-based Automatic Annotation) tools
- `measurement/` - Volume measurement from depth images

## Installation

```bash
pip install torch torchvision opencv-python open3d scikit-learn scipy matplotlib pyyaml numpy pillow tqdm
```

## Pre-trained Weights

Pre-trained model weights are available for download:
- **Baidu Netdisk**: https://pan.baidu.com/s/1285iw3UL7PI0_TW1npv1dw?pwd=8m4s
  - Extracted code: 8m4s

Models included:
- `deeplabv3plus_rgbd_geom_merged_pole_20260419_110006.pth`
- `depth_unet_aspp_geom_merged_pole_20260419_115321.pth`

## Citation

If you use this code, please cite our paper.
