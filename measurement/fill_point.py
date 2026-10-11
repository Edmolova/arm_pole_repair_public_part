"""
fill_point.py — 放料点计算模块

使用 min_circle_pit 算法:
    - 放料 footprint 半径由设备/材料参数决定（固定值）
    - 每轮动态选择能覆盖最多残余区域的放料点
    - 支持深度图加权：优先填充坑槽最深的区域

注意:
    - 输入点云坐标系: FR5 基座坐标系，单位米
    - 输出放料点坐标系: FR5 基座坐标系，单位mm
    - Z 越小越深，Z 越大越浅

单位: mm³ (体积), mm² (面积), mm (深度/高度)
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import List, Optional

import numpy as np


def compute_fill_points_min_circle(
    mask: np.ndarray,
    depth_map: np.ndarray,
    footprint_radius: float = 50.0,
    n_points: int = 0,
    algorithm: str = "dwpp",
    # 自适应增量 PSO (DWPP) 参数
    adaptive_min_points: int = 1,
    adaptive_max_points: int = 40,
    adaptive_budget_base: int = 30,
    adaptive_budget_max: int = 80,
    adaptive_stagnation_tol: float = 0.005,
    adaptive_stagnation_budget: int = 15,
    adaptive_rollback: bool = True,
    ground_normal: Optional[List[float]] = None,
    depth_weight_factor: float = 2.0,
    min_residual_ratio: float = 0.05,
    grid_resolution: float = 2.0,
    # 新增：相机内参（用于像素坐标到 3D 反投影）
    fx: float = 2405.82,
    fy: float = 2405.62,
    cx: float = 985.70,
    cy: float = 563.49,
    # 新增：相机到基座的变换矩阵（4x4）
    T_base_from_camera: Optional[np.ndarray] = None,
    # 新增：返回像素坐标选项
    return_pixels: bool = False,
) -> List[List[float]]:
    """使用 min_circle_pit 库计算放料点（热启动自适应增量 PSO, DWPP）

    算法特点:
        - 以 PSO 为主要优化算法，联合优化放料点数与位姿
        - 残余驱动点数扩展：从 adaptive_min_points 出发，残余率超标则逐点增加
        - 跨维度热启动：扩点时继承上一阶段最优结构，仅新增维度随机初始化
        - 自适应计算预算：停滞时追加迭代预算以跳出局部最优
        - 点数回退：满足约束后移除冗余点并短程精修
        - 放料 footprint 半径由设备/材料参数决定（固定值）
        - 支持深度图加权：优先填充坑槽最深的区域
        - 允许少量越界（溢料到非坑槽区域）

    坐标转换流程:
        1. min_circle_pit 在像素坐标系工作
        2. 用相机内参 + 深度图将像素坐标反投影为 3D（相机坐标系）
        3. 用 T_base_from_camera 将 3D 点转到 FR5 基座坐标系

    输入:
        - mask: 二值掩码 (H, W), 255=坑槽区域, 0=背景
        - depth_map: 深度图 (H, W), 单位 mm，值越大越深
        - footprint_radius: 放料范围半径（mm），内部按相机深度换算为像素
        - n_points: 放料点个数，0=自动确定（DWPP 自适应增量）
        - algorithm: 放料点优化算法（"dwpp" 自适应增量 PSO / "pso" 固定 PSO 等）
        - adaptive_min_points/max_points: 自适应增量点数下界/上界
        - adaptive_budget_base/max: 每阶段基础/上限迭代预算
        - adaptive_stagnation_tol: 停滞判定阈值
        - adaptive_stagnation_budget: 停滞时追加的迭代预算
        - adaptive_rollback: 是否启用点数回退
        - ground_normal: 地面法向量 [nx, ny, nz]，用于计算放料点姿态
        - depth_weight_factor: 深度权重因子 [0, 3]，0=不使用深度加权
        - min_residual_ratio: 残余率阈值（自动模式时使用）
        - grid_resolution: 网格搜索精度（像素单位）
        - fx, fy, cx, cy: 相机内参（像素）
        - T_base_from_camera: 相机到基座的变换矩阵 (4x4)，默认单位一致

    输出:
        放料点列表 [[x, y, z, nx, ny, nz], ...], FR5基座坐标系, mm
        - x, y, z: 放料点位置 (mm)
        - nx, ny, nz: 放料点法向量（指向地面上方）
        - 当 return_pixels=True 时，返回字典包含:
            - fill_points_3d: 3D 点列表（原有格式）
            - fill_points_pixel: 像素坐标列表 [(cx, cy), ...]
            - footprint_radius_px: 换算后的放料半径（像素）
            - coverage_ratio: 覆盖率
            - residual_ratio: 残余率
    """
    try:
        from min_circle_pit import (
            read_contour,
            build_region,
            calculate_filler,
            FillerConfig,
        )
    except ImportError:
        raise RuntimeError("min_circle_pit 库未安装，请运行: pip install min-circle-pit")

    if mask is None or mask.size == 0:
        raise ValueError("mask 为空")

    if depth_map is None or depth_map.size == 0:
        print("[WARN] depth_map 为空，使用无深度加权模式")
        depth_map = None

    # ---- 1. 保存 mask 为临时 PNG 文件 ----
    # min_circle_pit 需要从文件读取图像，统一归一化为 0/255
    mask_uint8 = (mask > 0).astype(np.uint8) * 255
    temp_dir = tempfile.mkdtemp()
    mask_path = Path(temp_dir) / "pit_mask.png"

    import cv2
    cv2.imwrite(str(mask_path), mask_uint8)

    # ---- 2. 保存深度图为临时文件 ----
    depth_path = None
    if depth_map is not None:
        depth_path = Path(temp_dir) / "depth.npy"
        np.save(str(depth_path), depth_map.astype(np.float64))

    # ---- 3. 读取轮廓（像素坐标系）----
    contour_data = read_contour(
        str(mask_path),
        min_area=100,
        resolution=1.0,
        depth_map_path=str(depth_path) if depth_path else None,
    )

    # ---- 4. 构建区域 ----
    region = build_region(
        contour_data,
        mask=mask_uint8,
        depth_weight_factor=depth_weight_factor,
    )

    if not region.is_valid:
        raise ValueError(f"区域无效: {region.error_msg}")

    # ---- 5. 配置放料参数 ----
    # footprint_radius 以 mm 输入，按相机深度换算为像素供 min_circle_pit 使用
    representative_depth = _compute_representative_depth(depth_map, mask_uint8)
    footprint_radius_px = _footprint_radius_mm_to_px(
        footprint_radius, fx, fy, representative_depth
    )
    if representative_depth is None or representative_depth <= 0:
        print(f"[WARN] 深度图无效，无法进行 mm->像素 换算，footprint_radius 按像素原样使用: {footprint_radius_px:.1f}")
    else:
        print(f"[INFO] footprint_radius 换算: {footprint_radius:.1f}mm -> {footprint_radius_px:.1f}px (代表深度={representative_depth:.1f}mm)")

    config = FillerConfig(
        footprint_radius=footprint_radius_px,  # 像素单位
        n_points=n_points,
        max_iterations=20,
        min_residual_ratio=min_residual_ratio,
        grid_resolution=grid_resolution,  # 像素单位
        center_preference=0.2,
        uniformity_weight=0.7,
        overlap_penalty_weight=0.5,
        depth_weight_factor=depth_weight_factor if depth_map is not None else 0.0,
        allow_overflow=True,
        overflow_tolerance=0.1,
        # 自适应增量 PSO (DWPP) 参数
        adaptive_min_points=adaptive_min_points,
        adaptive_max_points=adaptive_max_points,
        adaptive_budget_base=adaptive_budget_base,
        adaptive_budget_max=adaptive_budget_max,
        adaptive_stagnation_tol=adaptive_stagnation_tol,
        adaptive_stagnation_budget=adaptive_stagnation_budget,
        adaptive_rollback=adaptive_rollback,
    )

    # ---- 6. 计算放料点 ----
    result = calculate_filler(region, config, algorithm=algorithm)

    if not result.steps:
        raise RuntimeError("未计算出放料点")

    # ---- 7. 构建放料点列表 (6D 格式) ----
    # min_circle_pit 输出的是像素坐标 (cx, cy)
    # 需要用相机内参 + 深度图反投影为 3D
    fill_points = []
    fill_points_pixel = []  # 像素坐标列表

    # 初始化变换矩阵
    if T_base_from_camera is None:
        T_base_from_camera = np.eye(4)

    for step in result.steps:
        px, py = int(step.cx), int(step.cy)  # 像素坐标

        # 从深度图获取 Z（相机坐标系，mm）
        z_camera = _get_depth_at_pixel(px, py, depth_map, mask_uint8)

        # 无效深度无法反投影，跳过该点，保证像素/3D 列表对齐
        if z_camera is None or z_camera <= 0 or np.isnan(z_camera):
            print(f"[WARN] 放料点像素 ({px},{py}) 深度无效，跳过")
            continue

        # 保存像素坐标
        fill_points_pixel.append((px, py))

        # 像素坐标 -> 相机坐标系 3D 点
        # X = (u - cx) * Z / fx
        # Y = (v - cy) * Z / fy
        x_camera = (px - cx) * z_camera / fx if fx > 0 else 0.0
        y_camera = (py - cy) * z_camera / fy if fy > 0 else 0.0

        # 相机坐标系 -> 基座坐标系
        point_camera = np.array([x_camera, y_camera, z_camera, 1.0])
        point_base = T_base_from_camera @ point_camera

        x_base, y_base, z_base = point_base[0], point_base[1], point_base[2]

        # 计算法向量
        if ground_normal is not None:
            nx, ny, nz = ground_normal[0], ground_normal[1], ground_normal[2]
            if nz < 0:
                nx, ny, nz = -nx, -ny, -nz
        else:
            nx, ny, nz = 0.0, 0.0, 1.0

        fill_points.append([
            float(x_base),
            float(y_base),
            float(z_base),
            float(nx), float(ny), float(nz),
        ])

    # ---- 清理临时文件 ----
    import shutil
    shutil.rmtree(temp_dir, ignore_errors=True)

    print(f"[INFO] min_circle_pit 计算完成: {len(fill_points)} 个放料点")
    print(f"       覆盖率: {result.total_coverage_ratio:.2%}")
    print(f"       残余率: {result.residual_ratio:.2%}")

    # 返回
    if return_pixels:
        return {
            'fill_points_3d': fill_points,
            'fill_points_pixel': fill_points_pixel,
            'footprint_radius_px': footprint_radius_px,
            'coverage_ratio': result.total_coverage_ratio,
            'residual_ratio': result.residual_ratio,
        }
    return fill_points


def _get_depth_at_pixel(
    px: int,
    py: int,
    depth_map: np.ndarray,
    mask: np.ndarray = None,
) -> float:
    """获取指定像素位置的深度值

    Args:
        px, py: 像素坐标
        depth_map: 深度图 (H, W)，单位 mm
        mask: 二值掩码 (H, W)，用于验证位置是否在坑槽内

    Returns:
        z: 深度值 (mm)
    """
    if depth_map is None or depth_map.size == 0:
        return 0.0

    h, w = depth_map.shape[:2]

    # 边界检查
    if px < 0 or px >= w or py < 0 or py >= h:
        # 返回深度图的有效值的中位数
        valid_depth = depth_map[depth_map > 0]
        return float(np.median(valid_depth)) if valid_depth.size > 0 else 0.0

    z = float(depth_map[py, px])

    # 如果深度无效（0 或 NaN），返回周围有效值
    if z <= 0 or np.isnan(z):
        # 搜索周围 5x5 邻域的有效值
        y_start = max(0, py - 2)
        y_end = min(h, py + 3)
        x_start = max(0, px - 2)
        x_end = min(w, px + 3)
        neighborhood = depth_map[y_start:y_end, x_start:x_end]
        valid_vals = neighborhood[(neighborhood > 0) & ~np.isnan(neighborhood)]
        if valid_vals.size > 0:
            z = float(np.median(valid_vals))
        else:
            z = 0.0

    return z


def _compute_representative_depth(
    depth_map: Optional[np.ndarray],
    mask: Optional[np.ndarray] = None,
) -> Optional[float]:
    """计算代表性深度值 (mm)，用于 mm -> 像素单位换算。

    Args:
        depth_map: 深度图 (H, W)，单位 mm
        mask: 二值掩码 (H, W)，用于将深度统计限制在坑槽区域

    Returns:
        有效深度的中位数 (mm)；无有效深度时返回 None
    """
    if depth_map is None or depth_map.size == 0:
        return None

    d = depth_map.astype(np.float64)
    valid = (d > 0) & ~np.isnan(d)
    if mask is not None and mask.shape == d.shape:
        valid &= (mask > 0)

    vals = d[valid]
    if vals.size == 0:
        # 掩码区域无有效深度时，退化为全图有效深度
        vals = d[(d > 0) & ~np.isnan(d)]

    return float(np.median(vals)) if vals.size > 0 else None


def _footprint_radius_mm_to_px(
    footprint_radius_mm: float,
    fx: float,
    fy: float,
    representative_depth_mm: Optional[float],
) -> float:
    """将放料半径从毫米换算为像素。

    换算公式:
        px = mm * f / Z
        其中 f = (fx + fy) / 2 为平均焦距（像素），Z 为代表深度（mm）。

    Args:
        footprint_radius_mm: 放料半径（mm）
        fx, fy: 相机焦距（像素）
        representative_depth_mm: 代表深度（mm），可为 None

    Returns:
        放料半径（像素）；深度无效时原样返回（此时调用方按像素理解）
    """
    if representative_depth_mm is None or representative_depth_mm <= 0:
        return float(footprint_radius_mm)

    f = (fx + fy) / 2.0
    if f <= 0:
        return float(footprint_radius_mm)

    return float(footprint_radius_mm) * f / representative_depth_mm
