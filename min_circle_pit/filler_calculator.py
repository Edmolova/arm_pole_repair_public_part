"""
min_circle_pit.filler_calculator

填料计算模块 - 动态贪心覆盖算法 V3

功能：计算坑槽放料点的最优分布

算法特点：
- 放料半径由设备/材料参数决定（固定值）
- 加权覆盖：中心区域优先
- Lazy Greedy：次模函数优化，减少重复计算
- 栅格化：numpy位运算加速覆盖计算

评分策略：
- 主排序：加权覆盖（中心权重更高）
- 次级排序：越界率、重叠、间距、边界距离
"""

import numpy as np
from shapely.geometry import Point, Polygon, MultiPolygon
from shapely.ops import unary_union
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Set
import heapq
import time

from .polygon_builder import Region


# =============================================================================
# 配置参数
# =============================================================================

@dataclass
class FillerConfig:
    """
    放料配置参数

    控制算法行为的各项参数

    放料参数（根据设备/材料设置）：
    - footprint_radius: 放料范围半径（设备参数，固定值）
    - min_footprint_radius: 最小放料半径
    - max_footprint_radius: 最大放料半径

    放料数量控制：
    - n_points: 放料点个数（精确控制）
    - max_iterations: 最大迭代次数上限（与 n_points 配合使用）

    停止条件（当 n_points 未设置时生效）：
    - min_residual_ratio: 残余率阈值（达到此阈值时停止），默认5%

    搜索精度：
    - grid_resolution: 网格搜索精度（越小越精细但越慢），默认2.0

    分布策略：
    - center_preference: 中心偏好权重 [0, 1]，第一个点倾向坑槽中心的程度
    - uniformity_weight: 均匀性权重 [0, 1]，后续点均匀分布的程度
    - overlap_penalty_weight: 重叠惩罚权重 [0, 1]，防止点扎堆

    深度图加权（当有深度图时生效）：
    - depth_weight_factor: 深度权重因子 [0, 3]
      权重 = 1 + depth_weight_factor × 归一化深度
      = 0 时：深度无影响
      = 2.0 时：最深区域权重=3.0，最浅=1.0

    越界控制：
    - allow_overflow: 是否允许越界
    - overflow_tolerance: 越界容忍度（越界面积/圆面积的比值阈值）
    """
    # --- 放料参数 ---
    footprint_radius: float = 15.0      # 放料范围半径（设备参数，固定值）
    min_footprint_radius: float = 5.0    # 最小放料半径
    max_footprint_radius: float = 50.0  # 最大放料半径

    # --- 放料数量控制 ---
    n_points: int = 0                    # 放料点个数（0表示自动确定）
    max_iterations: int = 20             # 最大迭代次数上限

    # --- 停止条件 ---
    min_residual_ratio: float = 0.05    # 残余率阈值（5%以下停止，仅在n_points=0时生效）

    # --- 搜索精度 ---
    grid_resolution: float = 2.0        # 网格搜索精度（越小越精细）

    # --- 分布策略 ---
    center_preference: float = 0.2       # 中心偏好权重 [0, 1]，第一个点倾向坑槽中心的程度
    uniformity_weight: float = 0.99      # 均匀性权重 [0, 1]，后续点均匀分布的程度
    overlap_penalty_weight: float = 0.5  # 重叠惩罚权重 [0, 1]，0=不惩罚，1=完全按均匀性

    # --- 深度图加权 ---
    depth_weight_factor: float = 2.0    # 深度权重因子 [0, 3]，0表示不使用深度加权

    # --- 越界控制 ---
    allow_overflow: bool = True         # 是否允许少量越界
    overflow_tolerance: float = 0.1      # 越界容忍度（10%）

    # --- PSO 通用参数（固定 PSO 与自适应增量 PSO 共用） ---
    pso_n_particles: int = 30           # 粒子群规模
    pso_max_iter: int = 100             # 固定 PSO 的最大迭代次数
    pso_w: float = 0.7                  # 惯性权重
    pso_c1: float = 1.5                 # 个体学习因子
    pso_c2: float = 1.5                 # 社会学习因子
    pso_v_max: float = 5.0              # 最大速度

    # --- 自适应增量 PSO (DWPP) 参数 ---
    adaptive_min_points: int = 1        # 起始放料点数
    adaptive_max_points: int = 40       # 放料点数上限
    adaptive_budget_base: int = 30      # 每阶段基础迭代预算
    adaptive_budget_max: int = 80       # 每阶段迭代预算上限
    adaptive_stagnation_tol: float = 0.005  # 停滞判定阈值（残余率改善低于此值视为停滞）
    adaptive_stagnation_budget: int = 15    # 停滞时追加的迭代预算
    adaptive_rollback: bool = True      # 是否启用点数回退


# =============================================================================
# 数据结构
# =============================================================================

@dataclass
class FillingStep:
    """
    单步放料结果

    属性：
    - cx, cy: 放料中心坐标
    - footprint_radius: 放料半径
    - covered_area: 本步覆盖的区域面积（与残余区域的交集）
    - new_coverage: 本步新增覆盖面积（与残余区域交集，等于covered_area）
    - residual_area: 放置后剩余未覆盖面积
    """
    cx: float                          # 放料中心 x 坐标
    cy: float                          # 放料中心 y 坐标
    footprint_radius: float            # 放料半径
    covered_area: float                # 本步覆盖的区域面积
    new_coverage: float                # 本步新增覆盖面积
    residual_area: float              # 剩余未覆盖面积


@dataclass
class FillingResult:
    """
    填料计算结果

    属性：
    - steps: 放料步骤列表
    - total_coverage_ratio: 总覆盖率（已覆盖面积/坑槽面积）
    - total_overflow_ratio: 总越界率（越界面积/坑槽面积）
    - total_overlap_ratio: 总重叠率（重叠面积/圆并集面积）
    - residual_ratio: 残余率（未覆盖面积/坑槽面积）
    - n_iterations: 实际迭代次数
    - converged: 是否收敛（达到残余率阈值时为True）
    """
    steps: List[FillingStep] = field(default_factory=list)  # 放料步骤列表
    total_coverage_ratio: float = 0.0   # 总覆盖率
    total_overflow_ratio: float = 0.0   # 总越界率
    total_overlap_ratio: float = 0.0    # 总重叠率
    residual_ratio: float = 0.0         # 残余率
    n_iterations: int = 0               # 迭代次数
    converged: bool = False              # 是否收敛


# =============================================================================
# 辅助函数
# =============================================================================

def _distance_to_boundary(point: Point, polygon: Polygon) -> float:
    """
    计算点到polygon边界的最小距离

    参数
    ----
    point : Point
        查询点
    polygon : Polygon
        多边形区域

    返回
    ----
    float
        到边界的最小距离
    """
    # 使用 exterior 的 distance
    return polygon.exterior.distance(point)


# =============================================================================
# Lazy Greedy 算法（基于栅格化）
# =============================================================================

def _create_circular_footprint_mask(
    cx: float, cy: float,
    footprint_radius: float,
    mask_shape: Tuple[int, int]
) -> np.ndarray:
    """
    创建圆形 footprint 的二值 mask

    参数
    ----
    cx, cy: 圆心坐标（像素坐标）
    footprint_radius: 圆半径（像素单位）
    mask_shape: mask 高宽 (H, W)

    返回
    ----
    np.ndarray: 二值 mask (H, W)
    """
    H, W = mask_shape
    # 像素坐标（cx, cy 已经是像素单位）
    px, py = cx, cy
    pr = footprint_radius

    # 创建网格
    y, x = np.ogrid[:H, :W]
    # 计算距离平方
    dist_sq = (x - px) ** 2 + (y - py) ** 2
    # 创建圆形 mask
    footprint_mask = (dist_sq <= pr ** 2).astype(np.uint8)

    return footprint_mask


def _compute_marginal_gain(
    candidate_idx: int,
    covered_set: Set[int],
    candidate_pixels: List[np.ndarray],
    pixel_weights: np.ndarray
) -> float:
    """
    计算候选点的边际增益

    参数
    ----
    candidate_idx: 候选点索引
    covered_set: 已覆盖的像素索引集合
    candidate_pixels: 各候选点的像素集合列表
    pixel_weights: 各像素的权重

    返回
    ----
    float: 边际增益（加权覆盖新增）
    """
    new_pixels = candidate_pixels[candidate_idx] - covered_set
    if len(new_pixels) == 0:
        return 0.0

    # 计算加权增益
    gain = np.sum(pixel_weights[new_pixels])
    return gain


class LazyGreedyOptimizer:
    """
    Lazy Greedy 优化器

    使用次模函数的性质：边际增益递减
    通过优先队列延迟更新，减少冗余计算
    """

    def __init__(
        self,
        candidates: List[Tuple[float, float]],  # 候选点列表 (cx, cy)
        pixel_weights: np.ndarray,             # 像素权重
        candidate_pixel_sets: List[np.ndarray], # 候选点覆盖的像素索引
        existing_centers: List[Tuple[float, float]] = None
    ):
        self.candidates = candidates
        self.pixel_weights = pixel_weights
        self.candidate_pixel_sets = candidate_pixel_sets
        self.n_candidates = len(candidates)

        # 已选择的点索引集合
        self.selected: Set[int] = set()
        # 已覆盖的像素集合
        self.covered: Set[int] = set()

        # 优先队列：(负增益, 候选索引, 版本号)
        # 用版本号处理同一个候选点多次入队
        self.queue = []
        self.version = [0] * self.n_candidates

        # 初始化队列：计算所有候选点的初始增益
        for i in range(self.n_candidates):
            gain = _compute_marginal_gain(i, self.covered, candidate_pixel_sets, pixel_weights)
            heapq.heappush(self.queue, (-gain, i, self.version[i]))

    def select_next(self) -> Tuple[int, float]:
        """
        选择下一个最优候选点（Lazy Greedy）

        返回
        ----
        (candidate_idx, gain): 被选中的候选点索引和其边际增益
        """
        while self.queue:
            neg_gain, idx, ver = heapq.heappop(self.queue)

            # 如果版本不匹配，说明这个条目已经过期
            if ver != self.version[idx]:
                continue

            # 重新计算边际增益（因为可能有其他点被选中）
            new_gain = _compute_marginal_gain(
                idx, self.covered, self.candidate_pixel_sets, self.pixel_weights
            )

            # 如果增益没变（版本相同），则这就是最优解
            if abs(new_gain + neg_gain) < 1e-9:
                # 更新状态
                self.selected.add(idx)
                self.covered.update(self.candidate_pixel_sets[idx])
                return idx, new_gain

            # 否则更新增益，重新入队
            self.version[idx] += 1
            heapq.heappush(self.queue, (-new_gain, idx, self.version[idx]))

        return -1, 0.0  # 没有更多候选

    def get_coverage(self) -> float:
        """获取当前总加权覆盖"""
        return np.sum(self.pixel_weights[list(self.covered)])


# =============================================================================
# 后处理算法
# =============================================================================

def _local_refinement(
    steps: List,
    region: Region,
    config: FillerConfig,
    grid_step: float,
    fine_step: float,
    footprint_area: float
) -> List:
    """
    局部重定位：对每个点进行两轮局部搜索优化位置

    每次迭代：
    1. 临时移除该点
    2. 在该点附近搜索更优位置（新增覆盖更大、重叠更小）
    3. 如果找到更优位置则更新

    参数
    ----
    steps : List[FillingStep]
        放料步骤列表
    region : Region
        坑槽区域
    config : FillerConfig
        配置参数
    grid_step : float
        粗网格步长
    fine_step : float
        细网格步长
    footprint_area : float
        放料圆面积

    返回
    ----
    List[FillingStep]: 优化后的放料步骤列表
    """
    if len(steps) < 2:
        return steps

    # 预计算坑槽中心和权重参数
    pit_centroid = region.polygon.centroid
    center_x, center_y = pit_centroid.x, pit_centroid.y

    pit_bounds = region.polygon.bounds
    max_dist_to_edge = max(
        np.sqrt((pit_bounds[0] - center_x)**2 + (pit_bounds[1] - center_y)**2),
        np.sqrt((pit_bounds[2] - center_x)**2 + (pit_bounds[1] - center_y)**2),
        np.sqrt((pit_bounds[0] - center_x)**2 + (pit_bounds[3] - center_y)**2),
        np.sqrt((pit_bounds[2] - center_x)**2 + (pit_bounds[3] - center_y)**2)
    )
    max_dist_to_edge = max(max_dist_to_edge, 1.0)

    center_weight = 2.0
    depth_weights = region.depth_weights

    def query_depth_weight(wx: float, wy: float) -> float:
        """查询指定位置的深度权重（wx, wy 已经是像素坐标）"""
        if depth_weights is None:
            return 1.0
        H, W = depth_weights.shape[:2]
        col = int(wx)  # wx 已经是像素坐标
        row = int(wy)  # wy 已经是像素坐标
        if 0 <= row < H and 0 <= col < W:
            return depth_weights[row, col]
        return 1.0

    def compute_weighted_coverage_at(wx: float, wy: float, residual: 'Polygon') -> float:
        """计算指定位置的新增加权覆盖"""
        footprint = Point(wx, wy).buffer(config.footprint_radius)
        intersection = footprint.intersection(residual)
        if intersection.is_empty:
            return 0.0

        bounds = intersection.bounds
        min_bx, min_by, max_bx, max_by = bounds

        total_weighted_area = 0.0
        sample_count = 0

        sx = min_bx
        while sx <= max_bx:
            sy = min_by
            while sy <= max_by:
                p = Point(sx, sy)
                if intersection.contains(p):
                    dist = np.sqrt((sx - center_x)**2 + (sy - center_y)**2)
                    spatial_weight = 1.0 + center_weight * (1.0 - dist / max_dist_to_edge)
                    depth_weight = query_depth_weight(sx, sy)
                    total_weight = spatial_weight * depth_weight
                    total_weighted_area += total_weight
                    sample_count += 1
                sy += grid_step
            sx += grid_step

        if sample_count == 0:
            return intersection.area

        avg_weight = total_weighted_area / sample_count
        return intersection.area * avg_weight

    def evaluate_position(wx: float, wy: float, other_steps: List['FillingStep'], residual: 'Polygon') -> Tuple[float, float]:
        """
        评估位置优劣：新增覆盖 - 重叠惩罚

        返回: (effective_coverage, overlap)
        """
        footprint = Point(wx, wy).buffer(config.footprint_radius)

        # 新增覆盖（使用残余区域计算）
        new_coverage = compute_weighted_coverage_at(wx, wy, residual)

        # 重叠面积
        overlap = 0.0
        for other in other_steps:
            other_footprint = Point(other.cx, other.cy).buffer(config.footprint_radius)
            overlap += footprint.intersection(other_footprint).area

        # 有效覆盖 = 新增覆盖 - 重叠惩罚
        overlap_ratio = overlap / footprint_area if footprint_area > 0 else 0
        penalty_weight = config.overlap_penalty_weight
        effective = new_coverage * (1 - overlap_ratio * penalty_weight)

        return effective, overlap

    # 两轮局部重定位
    for round_num in range(2):
        improved = False

        for i in range(len(steps)):
            # 临时移除当前点
            temp_steps = steps[:i] + steps[i+1:]

            # 计算临时残余区域
            temp_footprints = [Point(s.cx, s.cy).buffer(config.footprint_radius) for s in temp_steps]
            temp_union = unary_union(temp_footprints) if temp_footprints else None

            if temp_union is not None:
                temp_residual = region.polygon.difference(temp_union)
                if temp_residual.is_empty:
                    temp_residual = Polygon()
                elif isinstance(temp_residual, MultiPolygon):
                    temp_residual = max(temp_residual.geoms, key=lambda p: p.area)
            else:
                temp_residual = region.polygon

            # 在原位置附近搜索更优位置
            orig = steps[i]
            best_x, best_y = orig.cx, orig.cy
            best_effective, best_overlap = evaluate_position(orig.cx, orig.cy, temp_steps, temp_residual)

            # 细网格搜索
            search_range = grid_step * 2
            fx = orig.cx - search_range
            while fx <= orig.cx + search_range:
                fy = orig.cy - search_range
                while fy <= orig.cy + search_range:
                    if region.polygon.contains(Point(fx, fy)):
                        eff, ov = evaluate_position(fx, fy, temp_steps, temp_residual)

                        # 优先选择有效覆盖更大，其次重叠更小
                        if eff > best_effective or (eff == best_effective and ov < best_overlap):
                            best_effective = eff
                            best_overlap = ov
                            best_x, best_y = fx, fy
                    fy += fine_step
                fx += fine_step

            # 如果找到更优位置则更新
            if (best_x != orig.cx or best_y != orig.cy):
                steps[i] = FillingStep(
                    cx=best_x,
                    cy=best_y,
                    footprint_radius=config.footprint_radius,
                    covered_area=0,  # 会在后续计算
                    new_coverage=0,
                    residual_area=0
                )
                improved = True

        if not improved:
            break  # 如果本轮没有改进则提前结束

    return steps


def _remove_redundant_points(
    steps: List,
    region: Region,
    config: FillerConfig,
    footprint_area: float
) -> List:
    """
    删除无效点：独占覆盖面积低于圆面积20%的点

    独占覆盖 = 该点覆盖但其他点不覆盖的区域

    参数
    ----
    steps : List[FillingStep]
        放料步骤列表
    region : Region
        坑槽区域
    config : FillerConfig
        配置参数
    footprint_area : float
        放料圆面积

    返回
    ----
    List[FillingStep]: 删除无效点后的放料步骤列表
    """
    if len(steps) < 2:
        return steps

    min_exclusive_ratio = 0.2  # 独占面积阈值：圆面积的20%
    min_exclusive_area = footprint_area * min_exclusive_ratio

    valid_steps = []

    for i, step in enumerate(steps):
        # 计算该点的独占覆盖面积
        current_footprint = Point(step.cx, step.cy).buffer(config.footprint_radius)

        # 其他点的覆盖
        other_footprints = [
            Point(s.cx, s.cy).buffer(config.footprint_radius)
            for j, s in enumerate(steps) if j != i
        ]

        if other_footprints:
            other_union = unary_union(other_footprints)
            # 独占覆盖 = 该点覆盖 - 其他点覆盖（即该点独有的部分）
            exclusive = current_footprint.difference(other_union)
            exclusive_area = exclusive.area if not exclusive.is_empty else 0
        else:
            exclusive_area = current_footprint.intersection(region.polygon).area

        # 如果独占覆盖面积足够大，保留该点
        if exclusive_area >= min_exclusive_area:
            valid_steps.append(step)
        else:
            # 该点是冗余的，跳过
            pass

    return valid_steps


# =============================================================================
# 核心算法
# =============================================================================

def _calculate_filler_geometry(
    region: Region,
    config: Optional[FillerConfig] = None,
    show_progress: bool = False
) -> FillingResult:
    """
    PSO (Particle Swarm Optimization) 粒子群优化算法

    算法流程：
    1. 初始化粒子群（随机放置 n_points 个放料点）
    2. 迭代优化：
       a. 计算每个粒子的适应度
       b. 更新个人最优和全局最优
       c. 更新粒子速度和位置
       d. 边界处理
    3. 返回全局最优解

    评分策略：
    - 覆盖率 = (圆 ∩ 残余) / 坑槽面积
    - 深度加权：更深区域获得更高权重
    - score = 覆盖率 × 深度权重

    参数
    ----
    region : Region
        坑槽区域数据
    config : FillerConfig, optional
        放料配置参数（默认使用FillerConfig()）

    返回
    ----
    result : FillingResult
        填料计算结果
    """
    if config is None:
        config = FillerConfig()

    # 检查区域有效性
    if not region.is_valid or region.polygon is None:
        return FillingResult(converged=False)

    # 如果有深度图但没有预计算深度权重，使用配置的 depth_weight_factor 计算
    if region.depth_weights is None and region.depth_map is not None:
        from ..polygon_builder import _compute_depth_weights
        region.depth_weights = _compute_depth_weights(
            region.depth_map,
            region.mask,
            depth_weight_factor=config.depth_weight_factor
        )

    # 坑槽区域面积
    pit_area = region.polygon.area

    # 残余区域初始为整个坑槽
    residual_polygon = region.polygon

    steps: List[FillingStep] = []
    n_iterations = 0
    total_overflow = 0.0

    # 确定最大迭代次数
    max_iters = config.n_points if config.n_points > 0 else config.max_iterations

    # 进度显示初始化
    pbar = None
    if show_progress:
        from tqdm import tqdm
        pbar = tqdm(total=max_iters, desc="贪心迭代", unit="iter")

    # ---------- Step 1: 生成候选网格（只生成一次）----------
    # 搜索区域：坑槽边界箱内（后续会用 contains 和 boundary_dist 过滤）
    pit_bounds = region.polygon.bounds
    search_min_x = pit_bounds[0]
    search_min_y = pit_bounds[1]
    search_max_x = pit_bounds[2]
    search_max_y = pit_bounds[3]

    # 粗网格候选点（第一阶段）
    coarse_grid = []
    grid_step = config.grid_resolution  # 网格步长
    x = search_min_x
    while x <= search_max_x:
        y = search_min_y
        while y <= search_max_y:
            # 只保留在mask内部的点
            if region.polygon.contains(Point(x, y)):
                coarse_grid.append((x, y))
            y += grid_step
        x += grid_step

    # 细网格步长（第二阶段）
    fine_step = grid_step / 3  # 更细的网格

    # 放料圆参数
    footprint_area = np.pi * config.footprint_radius ** 2
    diameter = 2.0 * config.footprint_radius

    # ---------- 预计算坑槽中心和权重参数 ----------
    pit_centroid = region.polygon.centroid
    center_x, center_y = pit_centroid.x, pit_centroid.y

    # 到边界最大距离（用于归一化）
    max_dist_to_edge = max(
        np.sqrt((search_min_x - center_x)**2 + (search_min_y - center_y)**2),
        np.sqrt((search_max_x - center_x)**2 + (search_min_y - center_y)**2),
        np.sqrt((search_min_x - center_x)**2 + (search_max_y - center_y)**2),
        np.sqrt((search_max_x - center_x)**2 + (search_max_y - center_y)**2)
    )
    max_dist_to_edge = max(max_dist_to_edge, 1.0)

    # 中心权重系数
    center_weight = 2.0  # 中心权重 = 1 + center_weight * 边缘权重

    # 深度权重数据（如果有）
    depth_weights = region.depth_weights
    def _query_depth_weight(wx: float, wy: float) -> float:
        """
        查询指定坐标点的深度权重（像素坐标）

        参数
        ----
        wx, wy : float
            像素坐标

        返回
        ----
        float: 深度权重（如果无深度图则返回1.0）
        """
        if depth_weights is None:
            return 1.0

        # wx, wy 已经是像素坐标
        H, W = depth_weights.shape[:2]
        col = int(wx)
        row = int(wy)

        if 0 <= row < H and 0 <= col < W:
            return depth_weights[row, col]
        return 1.0

    def compute_weighted_coverage(footprint: 'Polygon', residual: 'Polygon') -> float:
        """
        计算加权覆盖面积

        权重 = 空间权重 × 深度权重
        - 空间权重：中心区域更高 (1.0 ~ 3.0)
        - 深度权重：坑槽越深越高 (1.0 ~ 3.0，默认)

        如果没有深度图，只使用空间权重
        """
        intersection = footprint.intersection(residual)
        if intersection.is_empty:
            return 0.0

        # 对交集区域采样计算加权平均
        # 使用较粗的采样以提高效率
        bounds = intersection.bounds
        min_bx, min_by, max_bx, max_by = bounds

        total_weighted_area = 0.0
        sample_step = grid_step  # 用网格步长采样

        sx = min_bx
        sample_count = 0
        while sx <= max_bx:
            sy = min_by
            while sy <= max_by:
                p = Point(sx, sy)
                if intersection.contains(p):
                    # 空间权重：距离中心越近权重越高
                    dist = np.sqrt((sx - center_x)**2 + (sy - center_y)**2)
                    spatial_weight = 1.0 + center_weight * (1.0 - dist / max_dist_to_edge)

                    # 深度权重（如果有）
                    depth_weight = _query_depth_weight(sx, sy)

                    # 总权重 = 空间权重 × 深度权重
                    total_weight = spatial_weight * depth_weight
                    total_weighted_area += total_weight
                    sample_count += 1
                sy += sample_step
            sx += sample_step

        # 如果没有采样到，用原始面积估算
        if sample_count == 0:
            return intersection.area

        # 将加权面积转换为等效原始面积
        # avg_weight = total_weighted_area / sample_count
        # 等效原始面积 = 加权面积 / avg_weight
        avg_weight = total_weighted_area / sample_count
        equivalent_area = intersection.area * avg_weight

        return equivalent_area

    while n_iterations < max_iters:
        n_iterations += 1

        # 收集已有放料点中心
        existing_centers = [(s.cx, s.cy) for s in steps]

        # ---------- Step 2a: 计算每个候选点的新增覆盖 ----------
        candidate_data = []
        for cx, cy in coarse_grid:
            footprint = Point(cx, cy).buffer(config.footprint_radius)
            raw_coverage = footprint.intersection(residual_polygon).area

            if raw_coverage > 0:
                # 计算到边界的安全距离
                boundary_dist = _distance_to_boundary(Point(cx, cy), region.polygon)

                # 硬约束：越界距离 > 半径/3 的点无效
                # 越界距离 = max(0, footprint_radius - boundary_dist)
                # 无效条件：越界距离 > footprint_radius / 3
                # 即：boundary_dist < footprint_radius * 2/3
                max_allowable_boundary_dist = config.footprint_radius * 2.0 / 3.0
                if boundary_dist < max_allowable_boundary_dist:
                    # 越界太多，跳过此候选点，继续寻找其他符合约束的点
                    continue

                # 计算越界面积
                overflow_area = footprint.difference(region.polygon).area
                overflow_ratio = overflow_area / footprint_area if footprint_area > 0 else 0

                # 如果不允许越界且越界率>0，跳过
                if not config.allow_overflow and overflow_ratio > 0:
                    continue

                # 计算加权覆盖
                weighted_coverage = compute_weighted_coverage(footprint, residual_polygon)

                # 计算与已有圆的重叠面积
                overlap_with_existing = 0.0
                if existing_centers:
                    for ecx, ecy in existing_centers:
                        existing_footprint = Point(ecx, ecy).buffer(config.footprint_radius)
                        overlap = footprint.intersection(existing_footprint).area
                        overlap_with_existing += overlap

                # 计算到最近已有点的距离
                min_dist_to_existing = float('inf')
                for ecx, ecy in existing_centers:
                    dist = np.sqrt((cx - ecx)**2 + (cy - ecy)**2)
                    min_dist_to_existing = min(min_dist_to_existing, dist)

                # 存储：(cx, cy, weighted_coverage, raw_coverage, overflow_ratio, overlap_with_existing, min_dist, boundary_dist)
                candidate_data.append((
                    cx, cy, weighted_coverage, raw_coverage,
                    overflow_ratio, overlap_with_existing,
                    min_dist_to_existing if existing_centers else diameter * 10,
                    boundary_dist
                ))

        # 如果没有找到符合硬约束的候选点，放宽约束重新搜索
        if not candidate_data:
            # 放宽约束：使用边界距离 >= 半径 * 1/3（越界距离 <= 2/3 半径）
            min_boundary_dist = config.footprint_radius / 3.0

            for cx, cy in coarse_grid:
                footprint = Point(cx, cy).buffer(config.footprint_radius)
                raw_coverage = footprint.intersection(residual_polygon).area

                if raw_coverage > 0:
                    boundary_dist = _distance_to_boundary(Point(cx, cy), region.polygon)

                    # 放宽约束后的检查
                    if boundary_dist < min_boundary_dist:
                        continue

                    overflow_area = footprint.difference(region.polygon).area
                    overflow_ratio = overflow_area / footprint_area if footprint_area > 0 else 0

                    if not config.allow_overflow and overflow_ratio > 0:
                        continue

                    weighted_coverage = compute_weighted_coverage(footprint, residual_polygon)

                    overlap_with_existing = 0.0
                    if existing_centers:
                        for ecx, ecy in existing_centers:
                            existing_footprint = Point(ecx, ecy).buffer(config.footprint_radius)
                            overlap = footprint.intersection(existing_footprint).area
                            overlap_with_existing += overlap

                    min_dist_to_existing = float('inf')
                    for ecx, ecy in existing_centers:
                        dist = np.sqrt((cx - ecx)**2 + (cy - ecy)**2)
                        min_dist_to_existing = min(min_dist_to_existing, dist)

                    candidate_data.append((
                        cx, cy, weighted_coverage, raw_coverage,
                        overflow_ratio, overlap_with_existing,
                        min_dist_to_existing if existing_centers else diameter * 10,
                        boundary_dist
                    ))

        if not candidate_data:
            break

        # ---------- Step 2b: 两阶段细化 ----------
        # 按加权覆盖排序找最优粗网格点
        best_coarse = max(candidate_data, key=lambda c: c[2])
        best_cx, best_cy = best_coarse[0], best_coarse[1]

        # 在该点附近做细网格搜索
        fine_candidates = []
        fx = best_cx - grid_step
        while fx <= best_cx + grid_step:
            fy = best_cy - grid_step
            while fy <= best_cy + grid_step:
                if region.polygon.contains(Point(fx, fy)):
                    footprint = Point(fx, fy).buffer(config.footprint_radius)
                    raw_coverage = footprint.intersection(residual_polygon).area

                    if raw_coverage > 0:
                        # 计算到边界的安全距离
                        boundary_dist = _distance_to_boundary(Point(fx, fy), region.polygon)

                        # 硬约束：越界距离 > 半径/3 的点无效
                        max_allowable_boundary_dist = config.footprint_radius * 2.0 / 3.0
                        if boundary_dist < max_allowable_boundary_dist:
                            fy += fine_step
                            continue

                        # 计算越界面积
                        overflow_area = footprint.difference(region.polygon).area
                        overflow_ratio = overflow_area / footprint_area if footprint_area > 0 else 0

                        # 如果不允许越界且越界率>0，跳过
                        if not config.allow_overflow and overflow_ratio > 0:
                            fy += fine_step
                            continue

                        weighted_coverage = compute_weighted_coverage(footprint, residual_polygon)

                        overlap_with_existing = 0.0
                        if existing_centers:
                            for ecx, ecy in existing_centers:
                                existing_footprint = Point(ecx, ecy).buffer(config.footprint_radius)
                                overlap = footprint.intersection(existing_footprint).area
                                overlap_with_existing += overlap

                        min_dist_to_existing = float('inf')
                        for ecx, ecy in existing_centers:
                            dist = np.sqrt((fx - ecx)**2 + (fy - ecy)**2)
                            min_dist_to_existing = min(min_dist_to_existing, dist)

                        fine_candidates.append((
                            fx, fy, weighted_coverage, raw_coverage,
                            overflow_ratio, overlap_with_existing,
                            min_dist_to_existing if existing_centers else diameter * 10,
                            boundary_dist
                        ))
                fy += fine_step
            fx += fine_step

        # ---------- Step 2c: 选择最优（主排序 + 次级排序）----------
        # 主排序：有效覆盖 = 加权覆盖 × 重叠折扣 × 越界折扣
        # 次级排序（平局打破）：越界率、重叠、间距、边界距离
        penalty_weight = config.overlap_penalty_weight

        def effective_coverage(c):
            # c = (cx, cy, weighted_coverage, raw_coverage, overflow_ratio, overlap, min_dist, boundary_dist)
            wc = c[2]
            overflow_ratio = c[4]
            overlap_ratio = c[5] / footprint_area if footprint_area > 0 else 0

            # 如果不允许越界，越界率 > 0 则有效覆盖归零
            if not config.allow_overflow and overflow_ratio > 0:
                return 0.0

            # 重叠折扣：线性惩罚
            overlap_discount = 1.0 - overlap_ratio * penalty_weight

            # 越界折扣：使用二次函数，超过tolerance时惩罚急剧增大
            if overflow_ratio > config.overflow_tolerance:
                # 超出tolerance的部分使用二次惩罚
                excess = overflow_ratio - config.overflow_tolerance
                # (1 + excess)^2 > 1，越大折扣越多
                overflow_discount = 1.0 / (1.0 + excess ** 2)
            else:
                # 未超过tolerance，线性折扣
                overflow_discount = 1.0 - overflow_ratio * penalty_weight

            return wc * overlap_discount * overflow_discount

        def sort_key(c):
            # c = (cx, cy, weighted_coverage, raw_coverage, overflow_ratio, overlap, min_dist, boundary_dist)
            ec = effective_coverage(c)
            return (
                ec,       # 有效覆盖（主排序）
                -c[4],   # overflow_ratio（越小越好）
                -c[5],   # overlap（越小越好）
                c[6],    # min_dist（越大越好）
                c[7]     # boundary_dist（越大越好）
            )

        all_candidates = candidate_data + fine_candidates
        best = max(all_candidates, key=sort_key)
        best_center = np.array([best[0], best[1]])
        best_weighted_coverage = best[2]
        best_raw_coverage = best[3]

        # ---------- Step 3: 放置放料点 ----------
        footprint = Point(best_center[0], best_center[1]).buffer(config.footprint_radius)

        # 计算越界面积
        overflow_area = footprint.difference(region.polygon).area
        total_overflow += overflow_area

        # 更新残余区域
        residual_polygon = residual_polygon.difference(footprint)

        # 处理残余区域可能是MultiPolygon的情况
        if isinstance(residual_polygon, MultiPolygon):
            residual_polygon = max(residual_polygon.geoms, key=lambda p: p.area)
        elif residual_polygon.is_empty:
            residual_polygon = Polygon()

        # 记录本步
        current_residual = residual_polygon.area
        residual_ratio = current_residual / pit_area if pit_area > 0 else 0

        step = FillingStep(
            cx=best_center[0],
            cy=best_center[1],
            footprint_radius=config.footprint_radius,
            covered_area=best_raw_coverage,
            new_coverage=best_raw_coverage,
            residual_area=current_residual
        )
        steps.append(step)

        # 报告进度
        if pbar:
            pbar.update(1)
            pbar.set_postfix_str(f"覆盖={1-residual_ratio:.1%} 残余={residual_ratio:.1%}")
            remaining = 0

        if pbar:
            pbar.set_postfix_str(f"覆盖={1-residual_ratio:.1%} 残余={residual_ratio:.1%}")
            pbar.update(1)

        # 检查停止条件
        # n_points > 0 时，达到目标数量即停止
        # n_points == 0 时，根据残余率停止
        if config.n_points > 0:
            if len(steps) >= config.n_points:
                break
        else:
            if residual_ratio < config.min_residual_ratio:
                break
            if current_residual < 1.0:  # 残余面积太小
                break

    # ========== 后处理：局部重定位 ==========
    if pbar:
        pbar.set_postfix_str("局部重定位...")
    steps = _local_refinement(steps, region, config, grid_step, fine_step, footprint_area)

    # ========== 后处理：删除冗余点 ==========
    if pbar:
        pbar.set_postfix_str("删除冗余点...")
    steps = _remove_redundant_points(steps, region, config, footprint_area)

    # 计算最终统计
    total_overflow_ratio = total_overflow / pit_area if pit_area > 0 else 0
    final_residual = residual_polygon.area if not residual_polygon.is_empty else 0
    final_residual_ratio = final_residual / pit_area if pit_area > 0 else 0

    # 判断收敛：达到目标点数或残余率低于阈值
    converged = (len(steps) >= config.n_points) if config.n_points > 0 else (final_residual_ratio < config.min_residual_ratio)

    return FillingResult(
        steps=steps,
        total_coverage_ratio=1.0 - final_residual_ratio,
        total_overflow_ratio=total_overflow_ratio,
        residual_ratio=final_residual_ratio,
        n_iterations=n_iterations,
        converged=converged
    )


def compute_residual_polygon(
    steps: List[FillingStep],
    pit_polygon: Polygon
) -> Polygon:
    """
    根据已完成的放料步骤计算残余区域

    参数
    ----
    steps : List[FillingStep]
        已完成的放料步骤
    pit_polygon : Polygon
        原始坑槽区域

    返回
    ----
    residual : Polygon
        残余区域
    """
    if not steps:
        return pit_polygon

    # 构建所有放料圆的并集
    footprints = [
        Point(step.cx, step.cy).buffer(step.footprint_radius)
        for step in steps
    ]
    union = unary_union(footprints)

    # 残余 = 坑槽 - 覆盖区域
    residual = pit_polygon.difference(union)

    if isinstance(residual, MultiPolygon):
        return max(residual.geoms, key=lambda p: p.area)

    return residual if not residual.is_empty else Polygon()


def calculate_filler(
    region: Region,
    config: Optional[FillerConfig] = None,
    show_progress: bool = False
) -> FillingResult:
    """
    填料计算入口函数 - 统一调用 algorithms 模块

    注意：此函数代理到 algorithms.calculate_filler，保持接口一致性
    """
    from .algorithms import calculate_filler as algo_calculate_filler
    return algo_calculate_filler(region, config, show_progress=show_progress)
