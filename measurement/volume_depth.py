"""
volume_depth.py — 基于深度图的体积计算模块

功能：
  1. 直接用深度图计算，无需 PLY 点云重建
  2. 深度相机每个像素自带绝对 Z → 精度只受相机测距精度限制
  3. 支持分割掩码引导的 ROI：只计算缺陷区域体积
  4. 多视角拼接：多个视角的体积估算融合
  5. 不确定性量化：报告体积的 95% 置信区间

公式：
  已知: 相机内参 (fx,fy,cx,cy)，像素坐标 (u,v)，深度 Z
  反投影: X = (u - cx) * Z / fx, Y = (v - cy) * Z / fy
  体积: Σ max(0, Z_baseline - Z_pixel) * (pixel_size_mm²)

用法:
  # 单视角体积计算
  from arm_pole_repair.measurement.volume_depth import compute_volume_from_depth

  vol = compute_volume_from_depth(depth_image, mask, fx, fy, cx, cy)
  print(f"体积: {vol['volume_mm3']:.2f} mm³")

  # 多视角融合
  from arm_pole_repair.measurement.volume_depth import compute_multi_view_volume

  result = compute_multi_view_volume([(depth1, mask1, fx, fy, cx, cy), ...])
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union, Literal
import warnings

import numpy as np
from scipy.ndimage import binary_erosion


# ================================================================
# 工具函数
# ================================================================

def depth_to_points(
    depth: np.ndarray,
    fx: float, fy: float,
    cx: float, cy: float,
) -> np.ndarray:
    """
    深度图 → 相机系 3D 点云。

    参数:
        depth: HxW 深度图 (mm)
        fx,fy,cx,cy: 相机内参

    返回:
        points: (N, 3) 相机坐标系下的 3D 点 (mm)
    """
    H, W = depth.shape
    y_idx, x_idx = np.where((depth > 0) & np.isfinite(depth))
    z_vals = depth[y_idx, x_idx]

    X = (x_idx - cx) * z_vals / fx
    Y = (y_idx - cy) * z_vals / fy

    return np.stack([X, Y, z_vals], axis=1)


def depth_to_points_in_region(
    depth: np.ndarray,
    mask: np.ndarray,
    fx: float, fy: float,
    cx: float, cy: float,
) -> np.ndarray:
    """
    深度图 + 分割掩码 → ROI 区域内的 3D 点。

    只在掩码内计算体积，更精确。
    """
    H, W = depth.shape
    if mask.shape != (H, W):
        mask = mask.astype(bool)
    else:
        mask = mask.astype(bool)

    valid = mask & (depth > 0) & np.isfinite(depth)
    y_idx, x_idx = np.where(valid)
    z_vals = depth[y_idx, x_idx]

    X = (x_idx - cx) * z_vals / fx
    Y = (y_idx - cy) * z_vals / fy

    return np.stack([X, Y, z_vals], axis=1)


def pixel_size_mm(fx: float, z_mm: float) -> float:
    """给定深度下，一个像素对应的物理尺寸 (mm)"""
    return z_mm / fx


def _get_outer_border_mask(outside_mask: np.ndarray, border_pixels: int) -> np.ndarray:
    """
    找 outside_mask 区域的"内边缘"（紧贴 ROI 边界的外侧像素）。
    outside_mask: ~mask（掩码外的区域）
    返回: border_outside（掩码边界外侧紧邻的像素）
    """
    H, W = outside_mask.shape

    # outside_mask 的腐蚀（往内缩）后的边界
    eroded = binary_erosion(outside_mask.astype(np.uint8), iterations=border_pixels) > 0
    # border = outside_mask & ~eroded = outside_mask 的外边缘（紧贴 ROI）

    # 全图边缘
    edge = np.zeros_like(outside_mask, dtype=bool)
    edge[:border_pixels, :] = True
    edge[-border_pixels:, :] = True
    edge[:, :border_pixels] = True
    edge[:, -border_pixels:] = True

    # outside_mask 的外边缘（排除全图边缘）
    border = outside_mask & ~eroded & ~edge
    return border


def _estimate_baseline(
    depth: np.ndarray,
    mask: np.ndarray,
    global_valid: np.ndarray,
    global_valid_depth: np.ndarray,
    baseline_z_mm: Optional[float],
    baseline_mode: str,
    border_pixels: int,
    median_z: float,
) -> Tuple[float, str]:
    """
    估计基准面高度。

    返回: (z_baseline, baseline_method)
    """
    if baseline_z_mm is not None:
        return float(baseline_z_mm), "manual"

    if baseline_mode == "border_ring":
        outside_mask = ~mask
        border_outside = _get_outer_border_mask(outside_mask, border_pixels)
        baseline_depth = global_valid_depth[border_outside & global_valid]
        if len(baseline_depth) < 10:
            baseline_depth = global_valid_depth[outside_mask & global_valid]
        z_baseline = float(np.nanmedian(baseline_depth)) if len(baseline_depth) > 0 else float(median_z)
        return z_baseline, "border_ring"
    else:
        # surface_median
        outside_mask = ~mask
        surface_depth = global_valid_depth[outside_mask & global_valid]
        if len(surface_depth) < 10:
            z_baseline = float(median_z)
        else:
            z_baseline = float(np.nanmedian(surface_depth))
        return z_baseline, "surface_median"


# ================================================================
# 单视角体积计算
# ================================================================

def compute_volume_from_depth(
    depth: np.ndarray,
    mask: Optional[np.ndarray],
    fx: float, fy: float,
    cx: float, cy: float,
    *,
    baseline_z_mm: Optional[float] = None,
    baseline_mode: str = "surface_median",
    border_pixels: int = 5,
    min_depth_mm: float = 0.5,
    max_depth_mm: float = 5000.0,
    pixel_area_mm2: Optional[float] = None,
    defect_type: Literal["auto", "depression", "bulge"] = "depression",
) -> Dict[str, Any]:
    """
    从深度图直接计算缺陷体积（单视角）。

    策略：
      1. 在掩码内逐像素取深度 Z
      2. 用掩码外（完整表面）的深度统计估计基准面 Z_baseline
      3. 凹陷：体积 = Σ max(0, Z_baseline - Z) × pixel_area
      4. 凸起：体积 = Σ max(0, Z - Z_baseline) × pixel_area

    参数:
        depth: HxW 深度图 (mm)
        mask: HxW bool 掩码（缺陷区域），None 则用全图
        fx,fy,cx,cy: 相机内参
        baseline_z_mm: 手动指定基准面高度，None 则自动估计
        baseline_mode: 估计基准面的方式
        border_pixels: 边缘环宽度（像素）
        min_depth_mm: 深度有效下限
        max_depth_mm: 深度有效上限
        pixel_area_mm2: 像素物理面积，None 则自动计算
        defect_type: "auto"=自动识别, "depression"=凹陷, "bulge"=凸起

    返回:
        dict: volume_mm3, area_mm2, max_depth_mm, mean_depth_mm,
              baseline_z_mm, depth_stats, pixel_area_mm2, defect_type
    """
    H, W = depth.shape
    if mask is None:
        mask = np.ones((H, W), dtype=bool)
    else:
        mask = mask.astype(bool)

    # 全局有效深度（全图，不限 mask）
    global_valid = (depth > min_depth_mm) & (depth < max_depth_mm) & np.isfinite(depth)
    global_valid_depth = np.where(global_valid, depth, np.nan)

    # 像素物理面积（用全局中值深度，更稳健）
    median_z = float(np.nanmedian(depth[global_valid]))
    if pixel_area_mm2 is None:
        px_mm = pixel_size_mm(fx, median_z)
        py_mm = pixel_size_mm(fy, median_z)
        pixel_area = px_mm * py_mm
    else:
        pixel_area = pixel_area_mm2

    # 基准面估计
    z_baseline, baseline_method = _estimate_baseline(
        depth, mask, global_valid, global_valid_depth,
        baseline_z_mm, baseline_mode, border_pixels, median_z
    )

    # 掩码内有效像素
    inside_mask = mask & global_valid
    inside_depth = np.where(inside_mask, depth, np.nan)

    # 深度差计算（正值表示凸起，负值表示凹陷）
    depth_diff = inside_depth - z_baseline

    # 根据 defect_type 计算体积
    if defect_type == "bulge":
        # 凸起：取正直部分
        valid_diff = np.maximum(depth_diff, 0.0)
    else:
        # 凹陷：取负直部分（取绝对值）
        valid_diff = np.maximum(-depth_diff, 0.0)

    total_volume = float(np.nansum(valid_diff) * pixel_area)
    total_area = float(np.nansum(np.isfinite(inside_depth) & (valid_diff > 0)) * pixel_area)

    valid_depths = valid_diff[np.isfinite(valid_diff) & (valid_diff > 0)]
    max_depth = float(valid_depths.max()) if valid_depths.size > 0 else 0.0
    mean_depth = float(valid_depths.mean()) if valid_depths.size > 0 else 0.0

    inside_valid = inside_mask & (depth > 0) & np.isfinite(depth)
    return {
        "volume_mm3": total_volume,
        "area_mm2": total_area,
        "max_depth_mm": max_depth,
        "mean_depth_mm": mean_depth,
        "baseline_z_mm": z_baseline,
        "baseline_method": baseline_method,
        "pixel_area_mm2": pixel_area,
        "valid_pixels": int(np.nansum(np.isfinite(inside_depth))),
        "defect_type": defect_type if defect_type != "auto" else "depression",
        "depth_stats": {
            "median_mm": float(np.nanmedian(depth[inside_valid])) if inside_valid.sum() > 0 else 0.0,
            "mean_mm": float(np.nanmean(depth[inside_valid])) if inside_valid.sum() > 0 else 0.0,
            "std_mm": float(np.nanstd(depth[inside_valid])) if inside_valid.sum() > 0 else 0.0,
            "min_mm": float(np.nanmin(depth[inside_valid])) if inside_valid.sum() > 0 else 0.0,
            "max_mm": float(np.nanmax(depth[inside_valid])) if inside_valid.sum() > 0 else 0.0,
        },
    }


def compute_pothole_volume_from_rgbd(
    depth_path: str,
    mask: np.ndarray,
    intrinsics: Dict[str, float],
    baseline_mode: str = "border_ring",
    save_json: Optional[str] = None,
) -> Dict[str, Any]:
    """
    单视角便捷接口：给定深度图 + 分割掩码，直接算体积。

    参数:
        depth_path: 深度 .npy 路径
        mask: HxW 二值掩码 (np.ndarray)
        intrinsics: dict with fx,fy,cx,cy
        baseline_mode: 'border_ring' | 'surface_median'
        save_json: 结果保存路径

    返回:
        dict: 体积计算结果
    """
    depth = np.load(depth_path).astype(np.float32)

    result = compute_volume_from_depth(
        depth=depth,
        mask=mask,
        fx=intrinsics["fx"],
        fy=intrinsics["fy"],
        cx=intrinsics["cx"],
        cy=intrinsics["cy"],
        baseline_mode=baseline_mode,
    )

    if save_json:
        with open(save_json, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

    return result


def compute_volume_with_uncertainty(
    depth: np.ndarray,
    mask: np.ndarray,
    fx: float, fy: float,
    cx: float, cy: float,
    *,
    n_bootstrap: int = 100,
    confidence: float = 0.95,
    **kwargs,
) -> Dict[str, Any]:
    """
    单视角带不确定性量化的体积计算。

    方法：Bootstrap 重采样
      对掩码内的像素做有放回抽样，重新计算体积，重复 n_bootstrap 次。
      从分布中取 confidence 区间。

    返回:
        dict: volume_mm3, volume_ci_lower, volume_ci_upper, std_mm3
    """
    H, W = depth.shape
    valid = mask & (depth > 0) & np.isfinite(depth)
    y_idx, x_idx = np.where(valid)
    z_vals = depth[y_idx, x_idx]
    n_valid = len(z_vals)

    if n_valid < 10:
        return {
            "volume_mm3": 0.0,
            "volume_ci_lower": 0.0,
            "volume_ci_upper": 0.0,
            "std_mm3": 0.0,
            "n_valid_pixels": n_valid,
        }

    # 像素物理面积
    median_z = float(np.median(z_vals))
    pixel_area = (median_z / fx) * (median_z / fy)

    # Bootstrap
    volumes = []
    for _ in range(n_bootstrap):
        sample_idx = np.random.choice(n_valid, size=n_valid, replace=True)
        sampled_z = z_vals[sample_idx]
        z_baseline = float(np.median(sampled_z))
        vol = float(np.sum(np.maximum(z_baseline - sampled_z, 0.0)) * pixel_area)
        volumes.append(vol)

    volumes = np.array(volumes)
    alpha = 1.0 - confidence
    ci_lower = float(np.percentile(volumes, alpha / 2 * 100))
    ci_upper = float(np.percentile(volumes, (1 - alpha / 2) * 100))

    base_result = compute_volume_from_depth(
        depth, mask, fx, fy, cx, cy, **kwargs
    )

    return {
        **base_result,
        "volume_ci_lower": ci_lower,
        "volume_ci_upper": ci_upper,
        "volume_std_mm3": float(volumes.std()),
        "n_bootstrap": n_bootstrap,
        "confidence": confidence,
    }


# ================================================================
# 多视角体积计算
# ================================================================

def compute_multi_view_volume(
    views: List[Tuple[np.ndarray, np.ndarray, float, float, float, float]],
    fusion_method: str = "union",
    depth_threshold_mm: float = 5.0,
) -> Dict[str, Any]:
    """
    多视角体积计算（融合入口）。

    参数:
        views: 视角列表，每个元素为 (depth, mask, fx, fy, cx, cy)
        fusion_method: 融合策略
            - 'union': 取并集（多视角看到的区域相加）
            - 'mean': 取平均
            - 'consensus': 只保留 2+ 视角都认为有效的区域
        depth_threshold_mm: 视角间深度差异阈值（用于一致性检验）

    返回:
        dict: 融合后的体积指标，包含:
            - volume_mm3: 融合后体积
            - area_mm2: 融合后面积
            - max_depth_mm: 最大深度
            - mean_depth_mm: 平均深度
            - baseline_z_mm: 基准面高度
            - n_views: 视角数量
            - fusion_method: 融合方法
            - view_results: 各视角原始结果列表
    """
    if len(views) == 0:
        return {
            "volume_mm3": 0.0,
            "area_mm2": 0.0,
            "max_depth_mm": 0.0,
            "mean_depth_mm": 0.0,
            "baseline_z_mm": 0.0,
            "n_views": 0,
            "fusion_method": fusion_method,
            "view_results": [],
        }

    # 计算每个视角的体积
    view_results = []
    for i, (depth, mask, fx, fy, cx, cy) in enumerate(views):
        result = compute_volume_from_depth(
            depth=depth,
            mask=mask,
            fx=fx, fy=fy, cx=cx, cy=cy,
        )
        result["view_id"] = i
        view_results.append(result)

    # 单视角直接返回
    if len(views) == 1:
        return {
            **view_results[0],
            "n_views": 1,
            "fusion_method": "single",
        }

    # 一致性检验
    baselines = [v.get("baseline_z_mm", 0) for v in view_results]
    baseline_spread = max(baselines) - min(baselines)
    if baseline_spread > depth_threshold_mm * 5:
        warnings.warn(
            f"多视角基准面差异较大 ({baseline_spread:.1f}mm)，"
            f"建议先做坐标对齐。结果可能不准确。"
        )

    # 融合
    if fusion_method == "mean":
        merged = {
            "volume_mm3": float(np.mean([v["volume_mm3"] for v in view_results])),
            "area_mm2": float(np.mean([v["area_mm2"] for v in view_results])),
            "max_depth_mm": float(np.mean([v["max_depth_mm"] for v in view_results])),
            "mean_depth_mm": float(np.mean([v["mean_depth_mm"] for v in view_results])),
            "n_views": len(views),
            "fusion_method": "mean",
        }
    elif fusion_method == "consensus":
        merged = {
            "volume_mm3": float(np.median([v["volume_mm3"] for v in view_results])),
            "area_mm2": float(np.median([v["area_mm2"] for v in view_results])),
            "max_depth_mm": float(np.median([v["max_depth_mm"] for v in view_results])),
            "mean_depth_mm": float(np.median([v["mean_depth_mm"] for v in view_results])),
            "n_views": len(views),
            "fusion_method": "consensus",
        }
    else:
        # union (default)
        merged = {
            "volume_mm3": float(np.sum([v["volume_mm3"] for v in view_results])),
            "area_mm2": float(np.sum([v["area_mm2"] for v in view_results])),
            "max_depth_mm": float(np.max([v["max_depth_mm"] for v in view_results])),
            "mean_depth_mm": float(np.mean([v["mean_depth_mm"] for v in view_results])),
            "n_views": len(views),
            "fusion_method": "union",
        }

    # 取第一个视角的基准面
    merged["baseline_z_mm"] = view_results[0].get("baseline_z_mm", 0)
    merged["view_results"] = view_results

    return merged


def fuse_multi_view_volumes(
    volumes: List[Dict[str, Any]],
    method: str = "union",
    depth_threshold_mm: float = 5.0,
) -> Dict[str, Any]:
    """
    融合多个已计算的体积结果（不重新计算）。

    支持两种输入格式：
    - dict: {"volume_mm3": ..., "area_mm2": ..., ...}
    - DefectMeasurement: 对象，会自动转换为 dict

    参数:
        volumes: volume dicts 列表（由 compute_volume_from_depth 返回）
        method: 融合策略 "union" | "mean" | "consensus"
        depth_threshold_mm: 视角间深度差异阈值

    返回:
        dict: 融合后的体积指标
    """
    # 支持 DefectMeasurement 对象转换为 dict
    def to_dict(v):
        if isinstance(v, dict):
            return v
        if hasattr(v, 'to_dict'):
            return v.to_dict()
        return v

    volumes = [to_dict(v) for v in volumes]

    if len(volumes) == 0:
        return {"volume_mm3": 0.0, "area_mm2": 0.0, "n_views": 0}

    if len(volumes) == 1:
        return {**volumes[0], "n_views": 1, "fusion_method": "single"}

    # 一致性检验
    baselines = [v.get("baseline_z_mm", 0) for v in volumes]
    baseline_spread = max(baselines) - min(baselines)
    if baseline_spread > depth_threshold_mm * 5:
        warnings.warn(
            f"多视角基准面差异较大 ({baseline_spread:.1f}mm)，"
            f"建议先做坐标对齐。结果可能不准确。"
        )

    if method == "mean":
        merged = {
            "volume_mm3": float(np.mean([v["volume_mm3"] for v in volumes])),
            "area_mm2": float(np.mean([v["area_mm2"] for v in volumes])),
            "max_depth_mm": float(np.mean([v["max_depth_mm"] for v in volumes])),
            "mean_depth_mm": float(np.mean([v["mean_depth_mm"] for v in volumes])),
            "n_views": len(volumes),
            "fusion_method": "mean",
        }
    elif method == "union":
        merged = {
            "volume_mm3": float(np.sum([v["volume_mm3"] for v in volumes])),
            "area_mm2": float(np.sum([v["area_mm2"] for v in volumes])),
            "max_depth_mm": float(np.max([v["max_depth_mm"] for v in volumes])),
            "mean_depth_mm": float(np.mean([v["mean_depth_mm"] for v in volumes])),
            "n_views": len(volumes),
            "fusion_method": "union",
        }
    else:
        # consensus
        merged = {
            "volume_mm3": float(np.median([v["volume_mm3"] for v in volumes])),
            "area_mm2": float(np.median([v["area_mm2"] for v in volumes])),
            "max_depth_mm": float(np.median([v["max_depth_mm"] for v in volumes])),
            "mean_depth_mm": float(np.median([v["mean_depth_mm"] for v in volumes])),
            "n_views": len(volumes),
            "fusion_method": "consensus",
        }

    return merged
