"""
min_circle_pit.contour_reader

轮廓读取模块
支持: 二值图像、坐标文件、numpy文件

功能：
- RETR_TREE 层级解析
- 根据轮廓深度奇偶判断实体和孔洞
- 多连通坑槽识别
- 小面积噪声轮廓过滤
- 像素坐标系（不进行单位转换）

注意：
- 坐标始终使用像素单位
- 单位转换由外层（如 fill_point.py）负责
- 深度图中的 Z 值已经是实际 mm 距离
"""

import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict
import cv2


@dataclass
class ContourData:
    """轮廓数据（像素坐标系）"""
    outer: np.ndarray              # 外轮廓坐标 (N, 2)，像素单位
    inners: List[np.ndarray] = field(default_factory=list)  # 内轮廓列表，像素单位
    resolution: float = 1.0       # 分辨率 (保留，仅用于兼容，单位：像素/像素，无意义)
    image_size: Tuple[int, int] = (0, 0)  # 图像尺寸 (宽, 高)
    mask: np.ndarray = None       # 二值 mask (H, W)
    depth_map: np.ndarray = None  # 深度图 (H, W)，与 mask 尺寸相同，值越大越深
    depth: int = 0               # 轮廓深度（0=最外层，1=第一层孔洞/凸起，2=第二层...）


@dataclass
class PotholeData:
    """单个坑槽数据（像素坐标系）"""
    outer: np.ndarray             # 坑槽外边界，像素单位
    inners: List[np.ndarray] = field(default_factory=list)  # 坑槽内孔洞
    area: float = 0.0            # 坑槽面积（像素）
    is_ring: bool = False        # 是否是环形（包含内孔洞）


@dataclass
class MultiPotholeResult:
    """多坑槽识别结果"""
    potholes: List[PotholeData]  # 坑槽列表
    total_area: float = 0.0      # 总面积


def read_contour(input_path: str, min_area: float = 100,
                resolution: float = 1.0,
                depth_map_path: str = None) -> ContourData:
    """
    统一读取轮廓接口

    参数
    ----
    input_path : str
        输入文件路径
    min_area : float
        最小连通域面积阈值（用于过滤噪声）
    resolution : float
        分辨率（已废弃，保留参数仅用于兼容，坐标始终为像素单位）
    depth_map_path : str, optional
        深度图文件路径，支持 png、npy、tif 格式

    返回
    ----
    contour_data : ContourData
        轮廓数据（像素坐标系）
    """
    path = Path(input_path)
    suffix = path.suffix.lower()

    if suffix in ['.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif']:
        contour_data = _read_from_image(input_path, min_area, resolution)
    elif suffix in ['.txt', '.csv']:
        contour_data = _read_from_text(input_path)
    elif suffix == '.npy':
        contour_data = _read_from_npy(input_path)
    else:
        raise ValueError(f"不支持的格式: {suffix}")

    # 加载深度图（如果有）
    if depth_map_path is not None:
        contour_data.depth_map = read_depth_map(depth_map_path)

    return contour_data


def read_depth_map(depth_path: str) -> np.ndarray:
    """
    读取深度图

    参数
    ----
    depth_path : str
        深度图文件路径

    返回
    ----
    depth_map : np.ndarray
        深度图，值越大表示越深
    """
    path = Path(depth_path)
    suffix = path.suffix.lower()

    if suffix == '.npy':
        depth = np.load(depth_path)
    elif suffix in ['.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif']:
        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise ValueError(f"无法读取深度图: {depth_path}")
        # 如果是三通道，取第一个通道
        if len(depth.shape) > 2:
            depth = depth[:, :, 0]
    else:
        raise ValueError(f"不支持的深度图格式: {suffix}")

    # 归一化到 [0, 1] 范围（在 mask 区域内）
    # 值越大表示越深
    return depth.astype(np.float64)


def _read_from_image(image_path: str, min_area: float = 100,
                    resolution: float = 1.0) -> ContourData:
    """
    从二值图像提取轮廓

    参数
    ----
    image_path : str
        图像路径
    min_area : float
        最小连通域面积阈值
    resolution : float
        分辨率（已废弃，保留参数仅用于兼容）

    返回
    ----
    contour_data : ContourData
        轮廓数据（像素坐标系）
    """
    # 读取图像
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"无法读取图像: {image_path}")

    height, width = img.shape[:2]
    image_size = (width, height)

    # 二值化
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

    # RETR_TREE 层级提取
    contours, hierarchy = cv2.findContours(
        binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        raise ValueError(f"未找到轮廓: {image_path}")

    # 过滤小面积连通域（噪声过滤）
    contours, hierarchy = _filter_noise_contours(contours, hierarchy, min_area)

    if len(contours) == 0:
        raise ValueError(f"过滤后无有效轮廓: {image_path}")

    # 解析层级关系，识别坑槽
    contour_list = _parse_hierarchy_by_depth(contours, hierarchy)

    # 坐标保持在像素单位（不进行单位转换）
    outer = contour_list.outer
    inners = contour_list.inners

    return ContourData(
        outer=outer,
        inners=inners,
        resolution=1.0,  # 保留字段但无意义
        image_size=image_size,
        mask=binary,
        depth=contour_list.depth
    )


def _filter_noise_contours(contours, hierarchy, min_area: float):
    """
    过滤小面积噪声轮廓

    参数
    ----
    contours : list
        OpenCV 轮廓列表
    hierarchy : ndarray
        轮廓层级关系
    min_area : float
        最小面积阈值

    返回
    ----
    filtered_contours, filtered_hierarchy
    """
    if hierarchy is None or len(contours) == 0:
        return contours, hierarchy

    # 处理 hierarchy 维度
    if hierarchy.ndim == 3:
        hierarchy = hierarchy[0]
    elif hierarchy.ndim == 2:
        pass  # 已经是 2D
    else:
        return contours, hierarchy  # 异常情况

    valid_indices = []

    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        if area >= min_area:
            valid_indices.append(i)

    if len(valid_indices) == len(contours):
        return contours, hierarchy

    # 过滤
    filtered_contours = [contours[i] for i in valid_indices]

    # 重建层级关系
    idx_map = {old_idx: new_idx for new_idx, old_idx in enumerate(valid_indices)}
    filtered_hierarchy = []

    for i, h in enumerate(hierarchy):
        if i in valid_indices:
            new_h = list(h)
            for key in [0, 1, 2, 3]:  # next, previous, child, parent
                if h[key] != -1 and h[key] in idx_map:
                    new_h[key] = idx_map[h[key]]
                else:
                    new_h[key] = -1
            filtered_hierarchy.append(new_h)

    if len(filtered_hierarchy) > 0:
        filtered_hierarchy = np.array(filtered_hierarchy, dtype=np.int64)
    else:
        filtered_hierarchy = None

    return filtered_contours, filtered_hierarchy


def _parse_hierarchy_by_depth(contours, hierarchy) -> ContourData:
    """
    根据轮廓深度（奇偶）判断实体和孔洞

    RETR_TREE 层级解析：
    - 深度0（偶数）：最外层轮廓 = 实体边界
    - 深度1（奇数）：第一层子轮廓 = 孔洞
    - 深度2（偶数）：第二层子轮廓 = 凸起/子坑槽
    - ...

    原理：
    - 外轮廓.depth = 0（偶数）-> 实体
    - 外轮廓的子轮廓.depth = 1（奇数）-> 孔洞
    - 孔洞的子轮廓.depth = 2（偶数）-> 凸起（在孔洞内部）
    - ...

    参数
    ----
    contours : list
        OpenCV 轮廓列表
    hierarchy : ndarray
        轮廓层级关系 [next, previous, child, parent]

    返回
    ----
    contour_data : ContourData
        分类后的轮廓数据
    """
    if len(contours) == 0:
        return ContourData(outer=np.array([]), inners=[], depth=0)

    if len(contours) == 1:
        outer = _contour_to_array(contours[0])
        return ContourData(outer=outer, inners=[], depth=0)

    hierarchy = hierarchy[0] if hierarchy.ndim == 3 else hierarchy

    # 计算每个轮廓的深度
    depths = _compute_contour_depths(contours, hierarchy)

    # 按深度分类
    # 深度为0的轮廓是实体外边界
    # 深度为1的轮廓是孔洞
    # 深度为2+的是子结构

    # 找到所有根节点（depth=0）
    outer_contours = []
    hole_contours = []

    for i, (contour, depth) in enumerate(zip(contours, depths)):
        if depth == 0:
            outer_contours.append((i, contour))
        elif depth == 1:
            hole_contours.append((i, contour))

    if len(outer_contours) == 0:
        # 异常情况：用面积最大的作为外轮廓
        areas = [cv2.contourArea(c) for c in contours]
        max_idx = np.argmax(areas)
        outer = _contour_to_array(contours[max_idx])
        return ContourData(outer=outer, inners=[], depth=0)

    # 选取最大的外轮廓作为主坑槽
    # （如果有多个坑槽，选取面积最大的）
    if len(outer_contours) > 1:
        areas = [cv2.contourArea(c) for _, c in outer_contours]
        main_idx = np.argmax(areas)
        main_outer_idx, main_outer = outer_contours[main_idx]
    else:
        main_outer_idx, main_outer = outer_contours[0]

    # 收集属于主坑槽的孔洞
    # 孔洞的parent是主外轮廓
    inners = []
    for idx, contour in hole_contours:
        h = hierarchy[idx]
        parent = h[3]
        if parent == main_outer_idx:
            inners.append((_contour_to_array(contour), cv2.contourArea(contour)))

    # 按面积排序（大的在前）
    inners.sort(key=lambda x: x[1], reverse=True)
    inners = [inner_arr for inner_arr, _ in inners]

    return ContourData(
        outer=_contour_to_array(main_outer),
        inners=inners,
        depth=0
    )


def _compute_contour_depths(contours, hierarchy) -> List[int]:
    """
    计算每个轮廓的深度

    参数
    ----
    contours : list
        轮廓列表
    hierarchy : ndarray
        层级关系

    返回
    ----
    depths : List[int]
        每个轮廓的深度
    """
    if hierarchy is None or len(contours) == 0:
        return []

    # 确保 hierarchy 是正确的格式
    if hierarchy.ndim == 3:
        hierarchy = hierarchy[0]  # 去掉第一维

    n = len(contours)
    depths = [-1] * n

    def compute_depth(idx: int) -> int:
        """递归计算深度"""
        if depths[idx] != -1:
            return depths[idx]

        h = hierarchy[idx]
        parent = h[3]

        if parent == -1:
            depths[idx] = 0
        else:
            depths[idx] = compute_depth(parent) + 1

        return depths[idx]

    for i in range(n):
        if depths[i] == -1:
            compute_depth(i)

    return depths


def _identify_multi_potholes(contours, hierarchy) -> MultiPotholeResult:
    """
    多连通坑槽识别

    通过分析 RETR_TREE 层级，识别多个独立的坑槽

    参数
    ----
    contours : list
        轮廓列表
    hierarchy : ndarray
        层级关系

    返回
    ----
    result : MultiPotholeResult
        多坑槽识别结果
    """
    if len(contours) == 0:
        return MultiPotholeResult(potholes=[], total_area=0.0)

    hierarchy = hierarchy[0] if hierarchy.ndim == 3 else hierarchy
    depths = _compute_contour_depths(contours, hierarchy)

    # 找出所有深度为0的轮廓（根坑槽）
    root_indices = [i for i, d in enumerate(depths) if d == 0]

    potholes = []
    total_area = 0.0

    for root_idx in root_indices:
        root_contour = contours[root_idx]

        # 收集该坑槽的所有孔洞（深度为1且parent是root）
        inners = []
        for i, (contour, depth) in enumerate(zip(contours, depths)):
            if depth == 1:
                h = hierarchy[i]
                if h[3] == root_idx:
                    inners.append(_contour_to_array(contour))

        # 计算坑槽面积
        from shapely.geometry import Polygon
        outer_points = _contour_to_array(root_contour)

        # 如果有孔洞，用Polygon计算挖去孔洞后的面积
        if len(inners) > 0:
            outer_poly = Polygon(outer_points)
            inner_polys = [Polygon(inner) for inner in inners]
            # 环形坑槽面积 = 外面积 - 内面积
            area = outer_poly.area - sum(p.area for p in inner_polys)
            is_ring = True
        else:
            area = cv2.contourArea(root_contour)
            is_ring = False

        pothole = PotholeData(
            outer=outer_points,
            inners=inners,
            area=float(area),
            is_ring=is_ring
        )
        potholes.append(pothole)
        total_area += float(area)

    return MultiPotholeResult(potholes=potholes, total_area=total_area)


def _contour_to_array(contour) -> np.ndarray:
    """
    OpenCV 轮廓转换为 numpy 数组

    参数
    ----
    contour : ndarray
        OpenCV 轮廓

    返回
    ----
    points : np.ndarray, shape (N, 2)
        坐标数组（像素单位）
    """
    points = contour.squeeze()
    if points.ndim == 1:
        points = points.reshape(1, -1)
    return points.astype(np.float64)


def _read_from_text(text_path: str) -> ContourData:
    """
    从文本文件读取轮廓坐标

    参数
    ----
    text_path : str
        文本文件路径

    返回
    ----
    contour_data : ContourData
        轮廓数据
    """
    path = Path(text_path)

    if path.suffix == '.csv':
        points = np.loadtxt(text_path, delimiter=',', dtype=np.float64)
    else:
        points = np.loadtxt(text_path, delimiter=None, dtype=np.float64)

    if points.ndim == 1:
        points = points.reshape(1, -1)

    return ContourData(outer=points, inners=[])


def _read_from_npy(npy_path: str) -> ContourData:
    """
    从 numpy 文件读取轮廓坐标

    参数
    ----
    npy_path : str
        numpy 文件路径

    返回
    ----
    contour_data : ContourData
        轮廓数据
    """
    data = np.load(npy_path)

    if isinstance(data, list):
        if len(data) == 0:
            raise ValueError("numpy 文件为空")
        outer = np.array(data[0])
        inners = [np.array(d) for d in data[1:]] if len(data) > 1 else []
    elif isinstance(data, np.ndarray):
        if data.ndim == 2:
            outer = data
            inners = []
        elif data.ndim == 3:
            outer = data[0]
            inners = [data[i] for i in range(1, len(data))]
        else:
            raise ValueError(f"numpy 数据维度不正确: {data.ndim}")
    else:
        raise ValueError("numpy 文件格式不正确")

    return ContourData(outer=outer, inners=inners)
