"""
min_circle_pit.polygon_builder

多边形区域构建模块
支持实心多边形和环形坑槽
"""

import numpy as np
from shapely.geometry import Polygon, MultiPolygon
from shapely.validation import make_valid
from dataclasses import dataclass, field
from typing import List, Union


@dataclass
class Region:
    """区域数据（像素坐标系）"""
    polygon: Polygon                    # shapely 多边形
    outer: np.ndarray                 # 外轮廓坐标 (N, 2)，像素单位
    inners: List[np.ndarray] = field(default_factory=list)  # 内轮廓列表，像素单位
    is_ring: bool = False            # 是否环形坑槽
    is_valid: bool = True            # 几何是否合法
    error_msg: str = ""              # 错误信息
    # 离散 mask 数据（用于全局搜索）
    mask: np.ndarray = None          # 二值 mask (H, W)
    pixel_coords: np.ndarray = None  # 有效像素坐标列表 (M, 2)
    resolution: float = 1.0          # 分辨率（已废弃，仅用于兼容）
    # 深度图数据
    depth_map: np.ndarray = None     # 原始深度图 (H, W)
    depth_weights: np.ndarray = None # 归一化深度权重图 (H, W)，值越大越深/权重越高


def build_region(contour_data, tolerance: float = 1.0,
                mask: np.ndarray = None,
                depth_weight_factor: float = 2.0) -> Region:
    """
    从轮廓数据构建区域

    参数
    ----
    contour_data : ContourData
        轮廓数据
    tolerance : float
        简化容差
    mask : np.ndarray, optional
        二值 mask (H, W)，用于离散搜索。
        如果为 None，会使用 contour_data.mask（如果有）
    depth_weight_factor : float
        深度权重因子，默认 2.0
        深度权重 = 1.0 + depth_weight_factor * 归一化深度
        即：最深区域权重 = 1 + 2 = 3.0，最浅区域权重 = 1.0

    返回
    ----
    region : Region
        区域数据
    """
    outer = contour_data.outer
    inners = contour_data.inners

    # 如果没有传入 mask，使用 contour_data 中的 mask
    if mask is None:
        mask = contour_data.mask

    # 判断是否环形
    is_ring = len(inners) > 0

    # 构建多边形
    try:
        if is_ring:
            # 环形坑槽：外轮廓 - 内轮廓
            # 确保内轮廓方向正确（顺时针为孔洞）
            inners_corrected = [_ensure_clockwise(inner) for inner in inners]
            polygon = Polygon(outer, holes=inners_corrected)
        else:
            # 实心多边形
            polygon = Polygon(outer)

        # 几何合法性检查
        if not polygon.is_valid:
            # 尝试修复
            polygon = make_valid(polygon)
            if not polygon.is_valid:
                return Region(
                    polygon=polygon,
                    outer=outer,
                    inners=inners,
                    is_ring=is_ring,
                    is_valid=False,
                    error_msg="多边形无效且无法修复"
                )

        # 处理 mask 数据
        pixel_coords = None
        if mask is not None:
            # 提取有效像素坐标（像素单位）
            pixel_coords = _extract_pixel_coords(mask)

        # 处理深度图数据
        depth_map = None
        depth_weights = None
        if contour_data.depth_map is not None:
            depth_map = contour_data.depth_map
            # 计算归一化深度权重
            depth_weights = _compute_depth_weights(
                depth_map, mask,
                depth_weight_factor=depth_weight_factor
            )

        return Region(
            polygon=polygon,
            outer=outer,
            inners=inners,
            is_ring=is_ring,
            is_valid=True,
            mask=mask,
            pixel_coords=pixel_coords,
            resolution=contour_data.resolution,
            depth_map=depth_map,
            depth_weights=depth_weights
        )

    except Exception as e:
        return Region(
            polygon=None,
            outer=outer,
            inners=inners,
            is_ring=is_ring,
            is_valid=False,
            error_msg=str(e)
        )


def _extract_pixel_coords(mask: np.ndarray) -> np.ndarray:
    """
    从 mask 提取有效像素坐标

    参数
    ----
    mask : np.ndarray
        二值 mask (H, W)

    返回
    ----
    coords : np.ndarray, shape (M, 2)
        有效像素中心的坐标（像素单位）
    """
    # 获取前景像素坐标
    ys, xs = np.where(mask > 0)

    # 像素坐标（不进行单位转换）
    coords = np.column_stack([
        xs.astype(np.float64),  # x 坐标（像素）
        ys.astype(np.float64)   # y 坐标（像素）
    ])

    return coords


def _compute_depth_weights(depth_map: np.ndarray, mask: np.ndarray,
                           depth_weight_factor: float = 2.0) -> np.ndarray:
    """
    计算归一化深度权重图

    在 mask 区域内归一化深度，然后转换为权重
    深度越大（越深）权重越高

    参数
    ----
    depth_map : np.ndarray
        原始深度图 (H, W)
    mask : np.ndarray
        二值 mask (H, W)
    depth_weight_factor : float
        深度权重因子，默认 2.0

    返回
    ----
    depth_weights : np.ndarray
        深度权重图 (H, W)
        weight = 1.0 + depth_weight_factor * normalized_depth
    """
    if depth_map is None:
        return None

    H, W = mask.shape[:2]
    if depth_map.shape[:2] != (H, W):
        raise ValueError(f"深度图尺寸 {depth_map.shape} 与 mask 尺寸 {mask.shape} 不匹配")

    # 只在 mask 区域内计算深度统计
    mask_pixels = depth_map[mask > 0]

    if len(mask_pixels) == 0:
        return np.ones_like(depth_map, dtype=np.float64)

    min_depth = mask_pixels.min()
    max_depth = mask_pixels.max()
    depth_range = max_depth - min_depth

    # 初始化权重图为全1
    depth_weights = np.ones_like(depth_map, dtype=np.float64)

    # 在 mask 区域内归一化深度并计算权重
    if depth_range > 0:
        # 归一化深度 [0, 1]
        normalized = (depth_map - min_depth) / depth_range
        # 深度权重 = 1 + factor * 归一化深度
        # 最深 = 1 + factor，最浅 = 1
        depth_weights[mask > 0] = 1.0 + depth_weight_factor * normalized[mask > 0]

    return depth_weights


def _ensure_clockwise(points: np.ndarray) -> tuple:
    """
    确保轮廓为顺时针方向（shapely 孔洞要求）

    shapely 使用右手定则：
    - 逆时针（area > 0）表示外边界
    - 顺时针（area < 0）表示孔洞

    参数
    ----
    points : np.ndarray, shape (N, 2)
        轮廓坐标

    返回
    ----
    coords : tuple
        正确顺序的坐标列表
    """
    # 计算面积判断方向
    x = points[:, 0]
    y = points[:, 1]
    area = 0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])

    coords = [(float(p[0]), float(p[1])) for p in points]

    # shapely 孔洞需要顺时针（area < 0）
    # 如果当前是逆时针（area > 0），需要反转
    if area > 0:
        coords = coords[::-1]

    # 闭合多边形
    if len(coords) > 0 and coords[0] != coords[-1]:
        coords.append(coords[0])

    return tuple(coords)


def get_ring_region_points(region: Region, num_points: int = 1000) -> np.ndarray:
    """
    获取环形区域的采样点（用于算法处理）

    参数
    ----
    region : Region
        区域数据
    num_points : int
        采样点数量

    返回
    ----
    points : np.ndarray, shape (M, 2)
        采样点坐标
    """
    if not region.is_ring:
        # 实心多边形，直接采样
        return _sample_points_in_polygon(region.polygon, num_points)

    # 环形区域：外边界内采样，排除内边界
    outer_polygon = Polygon(region.outer)
    outer_points = _sample_points_in_polygon(outer_polygon, num_points * 2)

    if len(region.inners) == 0 or len(outer_points) == 0:
        return outer_points

    # 排除内边界内的点
    inner_polygons = [Polygon(inner) for inner in region.inners]

    valid_points = []
    for p in outer_points:
        point = Polygon([p])
        is_inside_inner = any(inner.contains(point) for inner in inner_polygons)
        if not is_inside_inner:
            valid_points.append(p)

    return np.array(valid_points) if valid_points else outer_points


def _sample_points_in_polygon(polygon: Polygon, num_points: int) -> np.ndarray:
    """
    在多边形内随机采样点

    参数
    ----
    polygon : Polygon
        shapely 多边形
    num_points : int
        采样点数量

    返回
    ----
    points : np.ndarray, shape (num_points, 2)
        采样点坐标
    """
    min_x, min_y, max_x, max_y = polygon.bounds
    x_range = max_x - min_x
    y_range = max_y - min_y

    # 如果多边形太小，返回空
    if x_range <= 0 or y_range <= 0:
        return np.zeros((0, 2))

    points = []
    max_attempts = num_points * 10

    for _ in range(max_attempts):
        x = min_x + np.random.uniform(0, 1) * x_range
        y = min_y + np.random.uniform(0, 1) * y_range

        if polygon.contains_point((x, y)):
            points.append([x, y])

        if len(points) >= num_points:
            break

    return np.array(points) if points else np.zeros((0, 2))


def simplify_contour(points: np.ndarray, tolerance: float = 1.0) -> np.ndarray:
    """
    简化轮廓

    参数
    ----
    points : np.ndarray, shape (N, 2)
        轮廓坐标
    tolerance : float
        简化容差

    返回
    ----
    simplified : np.ndarray
        简化后的轮廓
    """
    from shapely.geometry import LineString

    if len(points) < 3:
        return points

    # 构建线串
    coords = [(float(p[0]), float(p[1])) for p in points]
    if coords[0] != coords[-1]:
        coords.append(coords[0])

    line = LineString(coords)
    simplified_line = line.simplify(tolerance, preserve_topology=True)

    return np.array(simplified_line.coords)[:-1]  # 去除重复的首尾点
