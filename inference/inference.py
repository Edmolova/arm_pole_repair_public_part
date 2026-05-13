"""
segmentation/inference.py — 分割网络推理入口

提供从图像/深度图到分割掩码的推理功能。

用法:
    from arm_pole_repair.segmentation.inference import infer_segmentation

    mask, image, meta = infer_segmentation(
        image_path="input.jpg",
        model_path="model.pth",
    )
"""

import numpy as np
from typing import Tuple, Dict, Any
from PIL import Image
import torch
import cv2

from arm_pole_repair.segmentation.utils.transforms import get_transform


def infer_segmentation(
    image_path: str,
    model_path: str,
    model_name: str = "deeplabv3plus_rgbd_geom",
    in_channels: int = 7,
    threshold: float = 0.5,
    input_size: int = 224,
    depth_path: str = None,
    fx: float = None,
    fy: float = None,
    debug_mode: bool = False,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """推理分割网络，生成掩码

    Args:
        image_path: 图像路径
        model_path: 模型权重路径
        model_name: 模型名称
        in_channels: 输入通道数 (3/4/7)
        threshold: 分割阈值
        input_size: 输入图像大小
        depth_path: 深度图路径（用于计算几何特征）
        fx, fy: 相机内参
        debug_mode: 是否打印调试信息

    Returns:
        (mask_full, image, meta): 掩码 (H, W), 图像, 元信息
    """
    from arm_pole_repair.segmentation import build_model

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if debug_mode:
        print(f"[DEBUG] 加载模型: {model_name}, in_channels={in_channels}")
        print(f"[DEBUG] 权重路径: {model_path}")

    model = build_model(model_name, in_channels=in_channels, out_channels=1)

    if debug_mode:
        print(f"[DEBUG] 正在加载权重...")

    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)
    model = model.to(device)
    model.eval()

    if debug_mode:
        print(f"[DEBUG] 模型加载完成，设备: {device}")

    # 加载并预处理图片
    img = Image.open(image_path).convert("RGB")
    original_size = (img.width, img.height)

    if debug_mode:
        print(f"[DEBUG] 原始图片尺寸: {original_size}")

    # 构建预处理管道
    if in_channels == 7 and depth_path is not None:
        # 7 通道模式：RGB + 几何特征
        from arm_pole_repair.segmentation.training.geom_features import (
            depth_to_geom_features, normalize_geom_features_scheme_b
        )
        depth_mm = np.load(depth_path)
        geom = depth_to_geom_features(depth_mm, fx=fx, fy=fy)
        geom_normalized = normalize_geom_features_scheme_b(geom)

        # 缩放到 input_size
        img_resized = np.array(img.resize((input_size, input_size)), dtype=np.float32)
        geom_resized = cv2.resize(geom_normalized, (input_size, input_size), interpolation=cv2.INTER_LINEAR)

        # 合并为 7 通道
        combined = np.concatenate([img_resized, geom_resized], axis=2)

        # 使用公共 transform（含 Resize）
        transform = get_transform(input_size=input_size, augment=False,
                                 use_geom_features=True)
        augmented = transform(image=combined)
        input_tensor = augmented['image']
    elif in_channels == 4 and depth_path is not None:
        # 4 通道模式：RGB + 深度
        depth_mm = np.load(depth_path)
        depth_m = np.clip(depth_mm.astype(np.float32) / 1000.0, 0, 2)
        depth_scaled = (depth_m / 2.0 * 255.0).clip(0, 255).astype(np.uint8)
        depth_resized = cv2.resize(depth_scaled, (input_size, input_size))

        img_resized = np.array(img.resize((input_size, input_size)), dtype=np.float32)
        combined = np.concatenate([img_resized, depth_resized[:, :, np.newaxis]], axis=2)

        # 使用公共 transform
        transform = get_transform(input_size=input_size, augment=False,
                                 use_depth=True)
        augmented = transform(image=combined)
        input_tensor = augmented['image']
    else:
        # 3 通道模式：RGB only
        transform = get_transform(input_size=input_size, augment=False)
        img_array = np.array(img.resize((input_size, input_size)), dtype=np.float32)
        augmented = transform(image=img_array)
        input_tensor = augmented['image']

    # 转换为 tensor
    if isinstance(input_tensor, torch.Tensor):
        # 已经是 Tensor（来自 ToTensorV2）
        img_tensor = input_tensor.clone().unsqueeze(0).to(device)
    else:
        # numpy 数组，手动转换
        img_tensor = (
            torch
            .from_numpy(input_tensor.astype(np.float32))
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device)
        )

    if debug_mode:
        print(f"[DEBUG] 输入尺寸: {img_tensor.shape}")

    # 推理
    with torch.no_grad():
        pred = model(img_tensor)
        pred = torch.sigmoid(pred).squeeze().cpu().numpy()

    if debug_mode:
        print(f"[DEBUG] 预测尺寸: {pred.shape}, 范围: [{pred.min():.3f}, {pred.max():.3f}]")

    # 二值化
    mask = (pred > threshold).astype(np.uint8) * 255

    # 还原到原始尺寸
    mask_full = cv2.resize(
        mask,
        original_size,
        interpolation=cv2.INTER_NEAREST,
    )

    if debug_mode:
        print(f"[DEBUG] Mask 尺寸: {mask_full.shape}, 非零像素: {np.count_nonzero(mask_full)}")

    # 返回图像用于后续处理
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"图像文件不存在: {image_path}")
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    meta = {
        "model_name": model_name,
        "in_channels": in_channels,
        "input_size": input_size,
        "original_size": original_size,
    }

    return mask_full, image_rgb, meta
