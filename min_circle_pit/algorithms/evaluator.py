"""
algorithms.evaluator - 统一评价器
==================================

提供统一的指标定义和精确评价入口

关键设计原则：
1. 算法内部可以使用不同的搜索评分策略
2. 最终结果必须使用统一的精确评价器
3. 所有指标使用相同的定义和分母

指标定义：
- unique_coverage_ratio = 坑槽内被至少一个圆覆盖的面积 / 坑槽总面积
- weighted_coverage_ratio = 被覆盖坑槽区域的权重总和 / 坑槽全部权重总和
- residual_ratio = 1 - unique_coverage_ratio
- overflow_ratio = 圆并集落在坑槽外的面积 / 圆并集总面积
- overlap_ratio = 被两个及以上圆重复覆盖的面积 / 圆并集总面积

适应度：
- fitness = 最大化 weighted_coverage_ratio - 惩罚项
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from ..polygon_builder import Region
from ..filler_calculator import FillerConfig


# =============================================================================
# 评价指标数据结构
# =============================================================================

@dataclass
class FitnessMetrics:
    """
    统一评价指标

    所有指标都基于相同的定义和分母，确保算法可比性
    """
    # 覆盖率相关
    unique_coverage_ratio: float = 0.0   # 唯一覆盖率（坑槽内被覆盖面积/坑槽面积）
    weighted_coverage_ratio: float = 0.0   # 加权覆盖率（考虑深度权重）
    residual_ratio: float = 1.0           # 残余率 = 1 - unique_coverage_ratio

    # 越界与重叠
    overflow_ratio: float = 0.0           # 越界率（越界面积/圆并集面积）
    overlap_ratio: float = 0.0            # 重叠率（重叠面积/圆并集面积）

    # 解信息
    n_points: int = 0                    # 放料点数量
    covered_area: float = 0.0             # 实际覆盖面积
    overflow_area: float = 0.0           # 越界面积
    overlap_area: float = 0.0            # 重叠面积

    # 适应度
    fitness: float = 0.0                  # 综合适应度

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典（兼容旧接口）"""
        return {
            "unique_coverage_ratio": self.unique_coverage_ratio,
            "weighted_coverage_ratio": self.weighted_coverage_ratio,
            "residual_ratio": self.residual_ratio,
            "overflow_ratio": self.overflow_ratio,
            "overlap_ratio": self.overlap_ratio,
            "n_points": self.n_points,
            "covered_area": self.covered_area,
            "overflow_area": self.overflow_area,
            "overlap_area": self.overlap_area,
            "fitness": self.fitness,
            # 兼容旧名称
            "coverage_ratio": self.unique_coverage_ratio,
        }


# =============================================================================
# 圆形模板缓存
# =============================================================================

class FootprintKernelCache:
    """
    放料圆模板缓存

    由于放料圆半径固定、形状固定，只改变圆心位置，
    因此可以预计算模板并进行卷积加速

    预计算内容：
    - disk_kernel: 圆形栅格模板
    - kernel_area: 模板面积
    - valid_center_mask: 有效圆心掩码
    - distance_map: 到模板边缘的距离
    """

    def __init__(
        self,
        radius: float,
        resolution: float = 1.0,
        bounds: Optional[Tuple[float, float, float, float]] = None
    ):
        """
        初始化模板缓存

        参数
        ----
        radius : float
            放料圆半径
        resolution : float
            栅格分辨率（mm/像素）
        bounds : tuple, optional
            边界 (min_x, min_y, max_x, max_y)
        """
        self.radius = radius
        self.resolution = resolution
        self.bounds = bounds

        # 计算模板大小
        self.kernel_size = int(np.ceil(radius * 2 / resolution)) + 2
        self.kernel_radius = self.kernel_size // 2

        # 生成圆形模板
        self.disk_kernel = self._create_disk_kernel()

        # 模板面积（像素数 × 分辨率²）
        self.kernel_area = np.sum(self.disk_kernel) * (resolution ** 2)

    def _create_disk_kernel(self) -> np.ndarray:
        """创建圆形栅格模板"""
        y, x = np.ogrid[:self.kernel_size, :self.kernel_size]
        dist = np.sqrt((x - self.kernel_radius)**2 + (y - self.kernel_radius)**2)
        kernel = (dist <= self.radius / self.resolution).astype(float)
        return kernel

    def get_kernel(self) -> np.ndarray:
        """获取圆形模板"""
        return self.disk_kernel

    def get_kernel_area(self) -> float:
        """获取模板面积"""
        return self.kernel_area


# =============================================================================
# 几何精确评价器
# =============================================================================

class GeometryFitnessEvaluator:
    """
    几何精确评价器

    使用 Shapely 进行精确的几何计算，确保评价准确性

    评价流程：
    1. 构建所有放料圆
    2. 计算圆并集
    3. 计算各项指标
    4. 综合适应度
    """

    def __init__(self, region: Region, config: FillerConfig):
        self.region = region
        self.config = config
        self.footprint_radius = config.footprint_radius
        self.footprint_area = np.pi * config.footprint_radius ** 2
        self.pit_area = region.polygon.area

        # 适应度权重（可配置）
        self.w_unique = 1.0
        self.w_weighted = 1.0
        self.w_overflow = -0.5
        self.w_overlap = -0.3
        self.w_points = -0.01  # 固定点数时设为0

        # 深度权重（如果可用）
        self.use_depth_weight = config.depth_weight_factor > 0 if hasattr(config, 'depth_weight_factor') else False
        self.depth_weight_factor = getattr(config, 'depth_weight_factor', 0.0)

        # 深度加权覆盖率的像素级预计算（region.depth_weights 已归一化为 [1, 1+β]）
        self._pixel_xs = None
        self._pixel_ys = None
        self._pixel_weights = None
        self._total_pixel_weight = 0.0
        if self.use_depth_weight and region.depth_weights is not None and region.pixel_coords is not None:
            xs = region.pixel_coords[:, 0].astype(np.int64)
            ys = region.pixel_coords[:, 1].astype(np.int64)
            H, W = region.depth_weights.shape[:2]
            valid = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
            if np.any(valid):
                self._pixel_xs = xs[valid]
                self._pixel_ys = ys[valid]
                self._pixel_weights = region.depth_weights[self._pixel_ys, self._pixel_xs].astype(np.float64)
                self._total_pixel_weight = float(self._pixel_weights.sum())

    def _compute_weighted_coverage_ratio(self, positions: List[Tuple[float, float]]) -> Optional[float]:
        """计算深度加权覆盖率 = 被覆盖缺陷区域的深度权重之和 / 缺陷区域深度权重总和"""
        if self._pixel_weights is None or self._total_pixel_weight <= 0:
            return None
        if not positions:
            return 0.0
        covered = np.zeros(self._pixel_xs.shape[0], dtype=bool)
        r2 = self.footprint_radius ** 2
        for x, y in positions:
            d2 = (self._pixel_xs - x) ** 2 + (self._pixel_ys - y) ** 2
            covered |= (d2 <= r2)
        return float(self._pixel_weights[covered].sum()) / self._total_pixel_weight

    def evaluate(
        self,
        positions: List[Tuple[float, float]],
        return_details: bool = False
    ) -> float | Tuple[float, FitnessMetrics]:
        """
        评估放料方案

        参数
        ----
        positions : List[Tuple[float, float]]
            放料点坐标列表
        return_details : bool
            是否返回详细指标

        返回
        ----
        fitness : float
            适应度值（如果 return_details=False）
        (fitness, metrics) : tuple
            适应度和详细指标（如果 return_details=True）
        """
        if not positions:
            metrics = FitnessMetrics()
            return (0.0, metrics) if return_details else 0.0

        n_points = len(positions)

        # 构建放料圆
        footprints = []
        for x, y in positions:
            footprint = Point(x, y).buffer(self.footprint_radius)
            footprints.append(footprint)

        # 圆并集
        union = unary_union(footprints) if footprints else Polygon()

        # ===== 计算覆盖指标 =====
        # 坑槽内被覆盖的面积
        covered_in_pit = union.intersection(self.region.polygon)
        covered_area = covered_in_pit.area
        unique_coverage_ratio = covered_area / self.pit_area if self.pit_area > 0 else 0

        # ===== 计算越界指标 =====
        # 越界面积 = 圆并集 - 坑槽部分
        overflow_geom = union.difference(self.region.polygon)
        overflow_area = overflow_geom.area
        union_area = union.area
        overflow_ratio = overflow_area / union_area if union_area > 0 else 0

        # ===== 计算重叠指标 =====
        # 重叠面积 = Σ圆面积 - 并集面积
        total_circle_area = n_points * self.footprint_area
        overlap_area = total_circle_area - union_area
        overlap_area = max(0, overlap_area)  # 防止负数
        overlap_ratio = overlap_area / total_circle_area if total_circle_area > 0 else 0

        # ===== 计算加权覆盖 =====
        # 深度权重在 region.depth_weights 中已归一化；此处按像素栅格计算深度加权覆盖率
        weighted_coverage_ratio = self._compute_weighted_coverage_ratio(positions)
        if weighted_coverage_ratio is None:
            # 无深度权重时退化为唯一覆盖率
            weighted_coverage_ratio = unique_coverage_ratio

        # ===== 构建指标 =====
        metrics = FitnessMetrics(
            unique_coverage_ratio=unique_coverage_ratio,
            weighted_coverage_ratio=weighted_coverage_ratio,
            residual_ratio=1.0 - unique_coverage_ratio,
            overflow_ratio=overflow_ratio,
            overlap_ratio=overlap_ratio,
            n_points=n_points,
            covered_area=covered_area,
            overflow_area=overflow_area,
            overlap_area=overlap_area,
        )

        # ===== 计算适应度 =====
        # 固定点数时 w_points = 0
        w_points = self.w_points if self.config.n_points == 0 else 0.0

        fitness = (
            self.w_unique * unique_coverage_ratio +
            self.w_weighted * weighted_coverage_ratio +
            self.w_overflow * overflow_ratio +
            self.w_overlap * overlap_ratio +
            w_points * n_points
        )

        metrics.fitness = fitness

        return (fitness, metrics) if return_details else fitness

    def evaluate_detailed(
        self,
        positions: List[Tuple[float, float]]
    ) -> Dict[str, Any]:
        """
        详细评估（返回字典格式，兼容旧接口）
        """
        _, metrics = self.evaluate(positions, return_details=True)
        return metrics.to_dict()


# =============================================================================
# 栅格快速评价器（用于搜索阶段加速）
# =============================================================================

class RasterFitnessEvaluator:
    """
    栅格快速评价器

    使用 NumPy 卷积进行快速近似评价，适用于搜索阶段

    搜索阶段使用此评价器，最终输出必须使用 GeometryFitnessEvaluator
    """

    def __init__(
        self,
        region: Region,
        config: FillerConfig,
        resolution: float = 2.0
    ):
        self.region = region
        self.config = config
        self.resolution = resolution
        self.footprint_radius = config.footprint_radius

        # 创建模板缓存
        self.kernel_cache = FootprintKernelCache(
            radius=config.footprint_radius,
            resolution=resolution
        )

        # 预计算区域掩码和权重
        self._prepare_region_data()

    def _prepare_region_data(self):
        """预计算区域数据"""
        bounds = self.region.polygon.bounds
        self.bounds = bounds

        # 计算栅格尺寸
        min_x, min_y, max_x, max_y = bounds
        self.grid_shape = (
            int(np.ceil((max_y - min_y) / self.resolution)) + 1,
            int(np.ceil((max_x - min_x) / self.resolution)) + 1
        )

        # 创建坑槽掩码
        self.region_mask = np.zeros(self.grid_shape, dtype=bool)
        self.depth_weights = np.ones(self.grid_shape, dtype=float)

        # 填充掩码（使用采样点判断）
        step = self.resolution
        for i, y in enumerate(np.arange(min_y, max_y, step)):
            for j, x in enumerate(np.arange(min_x, max_x, step)):
                if self.region.polygon.contains(Point(x, y)):
                    self.region_mask[i, j] = True

        # 深度权重（如果可用）
        if self.region.depth_weights is not None:
            # 使用最近邻采样
            self.depth_weights = np.ones(self.grid_shape, dtype=float)

        self.total_pixels = np.sum(self.region_mask)
        self.total_weight = np.sum(self.depth_weights[self.region_mask])

    def evaluate_grid(
        self,
        coverage_count: np.ndarray
    ) -> Dict[str, float]:
        """
        基于覆盖计数图评估

        参数
        ----
        coverage_count : np.ndarray
            覆盖计数图，每个位置被几个圆覆盖

        返回
        ----
        dict: 评价指标
        """
        # 有效覆盖（至少被一个圆覆盖）
        covered = (coverage_count > 0) & self.region_mask

        # 唯一覆盖面积
        covered_pixels = np.sum(covered)
        unique_coverage_ratio = covered_pixels / self.total_pixels if self.total_pixels > 0 else 0

        # 加权覆盖
        covered_depth = self.depth_weights * covered
        weighted_coverage_ratio = np.sum(covered_depth) / self.total_weight if self.total_weight > 0 else 0

        # 重叠面积（被2个及以上圆覆盖）
        overlap = (coverage_count > 1) & self.region_mask
        overlap_pixels = np.sum(overlap)
        overlap_ratio = overlap_pixels / self.total_pixels if self.total_pixels > 0 else 0

        # 残余率
        residual_ratio = 1.0 - unique_coverage_ratio

        return {
            "unique_coverage_ratio": unique_coverage_ratio,
            "weighted_coverage_ratio": weighted_coverage_ratio,
            "residual_ratio": residual_ratio,
            "overlap_ratio": overlap_ratio,
            "covered_pixels": covered_pixels,
            "overlap_pixels": overlap_pixels,
        }

    def positions_to_grid(
        self,
        positions: List[Tuple[float, float]]
    ) -> np.ndarray:
        """
        将位置列表转换为覆盖计数图

        参数
        ----
        positions : List[Tuple[float, float]]

        返回
        ----
        coverage_count : np.ndarray
        """
        coverage_count = np.zeros(self.grid_shape, dtype=np.int32)
        kernel = self.kernel_cache.get_kernel()
        kr = self.kernel_cache.kernel_radius

        min_x, min_y, _, _ = self.bounds

        for x, y in positions:
            # 计算圆心在栅格中的位置
            gx = int((x - min_x) / self.resolution)
            gy = int((y - min_y) / self.resolution)

            # 添加模板
            kx1 = max(0, gx - kr)
            kx2 = min(self.grid_shape[1], gx + kr + 1)
            ky1 = max(0, gy - kr)
            ky2 = min(self.grid_shape[0], gy + kr + 1)

            # 模板对应区域
            tx1 = kr - (gx - kx1)
            tx2 = kr + (kx2 - gx - 1)
            ty1 = kr - (gy - ky1)
            ty2 = kr + (ky2 - gy - 1)

            if tx1 < 0 or ty1 < 0 or tx2 > kernel.shape[1] or ty2 > kernel.shape[0]:
                continue

            try:
                coverage_count[ky1:ky2, kx1:kx2] += kernel[ty1:ty2, tx1:tx2].astype(np.int32)
            except:
                continue

        return coverage_count


# =============================================================================
# 候选点缓存（用于 ACO 等离散算法）
# =============================================================================

class CandidateCache:
    """
    候选点缓存

    预计算每个候选点的覆盖信息，避免重复计算
    """

    def __init__(
        self,
        region: Region,
        config: FillerConfig,
        grid_step: float = 2.0
    ):
        self.region = region
        self.config = config
        self.footprint_radius = config.footprint_radius

        # 生成候选点
        self.candidate_points = self._generate_candidates(grid_step)
        self.n_candidates = len(self.candidate_points)

        # 预计算每个候选点的指标
        self._precompute_candidate_metrics()

    def _generate_candidates(self, grid_step: float) -> List[Tuple[float, float]]:
        """生成候选点"""
        bounds = self.region.polygon.bounds
        min_x, min_y, max_x, max_y = bounds
        padding = self.footprint_radius * 2.0 / 3.0

        candidates = []
        x = min_x
        while x <= max_x:
            y = min_y
            while y <= max_y:
                point = Point(x, y)
                if self.region.polygon.contains(point):
                    dist = self.region.polygon.exterior.distance(point)
                    if dist >= padding:
                        candidates.append((x, y))
                y += grid_step
            x += grid_step

        return candidates

    def _precompute_candidate_metrics(self):
        """预计算候选点指标"""
        self.inside_area = np.zeros(self.n_candidates)
        self.overflow_area = np.zeros(self.n_candidates)
        self.is_valid = np.ones(self.n_candidates, dtype=bool)

        for i, (x, y) in enumerate(self.candidate_points):
            footprint = Point(x, y).buffer(self.footprint_radius)

            # 坑槽内面积
            inside = footprint.intersection(self.region.polygon)
            self.inside_area[i] = inside.area

            # 越界面积
            overflow = footprint.difference(self.region.polygon)
            self.overflow_area[i] = overflow.area

            # 无效候选（完全越界或完全在坑槽外）
            if inside.is_empty:
                self.is_valid[i] = False

    def get_valid_mask(self) -> np.ndarray:
        """获取有效候选掩码"""
        return self.is_valid

    def get_inside_area(self, indices: np.ndarray) -> np.ndarray:
        """获取指定候选的坑槽内面积"""
        return self.inside_area[indices]

    def get_overflow_area(self, indices: np.ndarray) -> np.ndarray:
        """获取指定候选的越界面积"""
        return self.overflow_area[indices]

    def get_positions(self, indices: np.ndarray) -> List[Tuple[float, float]]:
        """获取指定索引对应的位置"""
        return [self.candidate_points[i] for i in indices]
