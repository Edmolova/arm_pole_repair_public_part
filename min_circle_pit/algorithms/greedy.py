"""
algorithms.greedy - 贪心算法实现
=================================

基于网格搜索的贪心覆盖算法

性能优化：
- 使用 RasterFitnessEvaluator 进行快速评分
- 使用候选点缓存
- 最终输出使用 GeometryFitnessEvaluator 精确评价
"""

import numpy as np
from typing import Optional, List, Tuple
from shapely.geometry import Point, Polygon, MultiPolygon
from shapely.ops import unary_union

from ..polygon_builder import Region
from ..filler_calculator import FillerConfig
from ..logger import get_logger
from .base import (
    AlgorithmBase,
    FitnessFunction,
    Solution,
    OptimizationResult
)
from .evaluator import RasterFitnessEvaluator, CandidateCache, GeometryFitnessEvaluator


class GreedySolver(AlgorithmBase):
    """
    贪心覆盖算法求解器

    算法流程：
    1. 生成候选网格（一次生成，每轮复用）
    2. 迭代放置放料点：
       a. 快速预筛选（基于圆心到残余区域距离）
       b. 对候选点计算有效覆盖
       c. 选择最优候选点
    3. 后处理：冗余点删除

    注意：
    - 搜索阶段使用 RasterFitnessEvaluator 进行快速评分
    - 最终输出使用 GeometryFitnessEvaluator 进行精确评价
    """

    def __init__(
        self,
        region: Region,
        config: FillerConfig,
        seed: Optional[int] = None,
        output_dir: Optional[str] = None
    ):
        super().__init__(region, config, seed, output_dir)

        # 预计算
        self.footprint_area = np.pi * config.footprint_radius ** 2
        self.diameter = 2.0 * config.footprint_radius
        self.footprint_radius = config.footprint_radius

        # 网格参数
        self.grid_step = config.grid_resolution
        self.fine_step = max(self.grid_step / 3, 0.5)  # 避免过细

        # 中心权重参数
        pit_centroid = region.polygon.centroid
        self.center_x = pit_centroid.x
        self.center_y = pit_centroid.y

        # 预计算坑槽边界
        self.pit_bounds = region.polygon.bounds

        # 预生成候选网格
        self.candidate_points = self._generate_candidate_points()
        self.logger.debug(f"候选点数量: {len(self.candidate_points)}")

        # 快速评价器（用于搜索阶段）
        self.raster_evaluator = RasterFitnessEvaluator(
            region, config, resolution=config.grid_resolution
        )

        # 精确评价器（用于最终结果）
        self.geometry_evaluator = GeometryFitnessEvaluator(region, config)

    def _generate_candidate_points(self) -> List[Tuple[float, float]]:
        """生成候选点列表"""
        min_x, min_y, max_x, max_y = self.pit_bounds
        padding = self.footprint_radius * 2.0 / 3.0

        candidates = []
        x = min_x
        while x <= max_x:
            y = min_y
            while y <= max_y:
                # 检查是否在多边形内且距边界足够远
                point = Point(x, y)
                if self.region.polygon.contains(point):
                    dist_to_edge = self.region.polygon.exterior.distance(point)
                    if dist_to_edge >= padding:
                        candidates.append((x, y))
                y += self.grid_step
            x += self.grid_step

        return candidates

    def _quick_coverage_estimate(
        self,
        cx: float,
        cy: float,
        residual: Polygon
    ) -> float:
        """
        快速覆盖估计（不精确但很快）

        使用圆与残余区域的交集面积作为快速估计
        """
        footprint = Point(cx, cy).buffer(self.footprint_radius)
        try:
            intersection = footprint.intersection(residual)
            if intersection.is_empty:
                return 0.0
            return intersection.area
        except:
            return 0.0

    def _compute_weighted_coverage_fast(
        self,
        cx: float,
        cy: float,
        residual: Polygon
    ) -> float:
        """
        快速加权覆盖计算（优化版）

        使用少量采样点估计加权覆盖
        """
        footprint = Point(cx, cy).buffer(self.footprint_radius)
        try:
            intersection = footprint.intersection(residual)
            if intersection.is_empty:
                return 0.0

            # 使用简化的加权计算
            area = intersection.area

            # 简单的空间权重（中心区域略高）
            dist_to_center = np.sqrt((cx - self.center_x)**2 + (cy - self.center_y)**2)
            max_dist = max(
                np.sqrt((self.pit_bounds[0] - self.center_x)**2 + (self.pit_bounds[1] - self.center_y)**2),
                np.sqrt((self.pit_bounds[2] - self.center_x)**2 + (self.pit_bounds[3] - self.center_y)**2)
            )
            spatial_weight = 1.0 + 0.5 * (1.0 - dist_to_center / max(max_dist, 1.0))

            return area * spatial_weight
        except:
            return 0.0

    def _compute_overlap_penalty(
        self,
        cx: float,
        cy: float,
        existing_centers: List[Tuple[float, float]]
    ) -> float:
        """
        计算与已有点的重叠惩罚（优化版）

        使用圆心距离估算重叠面积
        """
        if not existing_centers:
            return 0.0

        penalty = 0.0
        min_dist = float('inf')

        for ecx, ecy in existing_centers:
            dist = np.sqrt((cx - ecx)**2 + (cy - ecy)**2)
            min_dist = min(min_dist, dist)

            # 重叠惩罚（基于圆心距离）
            if dist < self.diameter:
                overlap_ratio = 1.0 - dist / self.diameter
                penalty += overlap_ratio * self.footprint_area

        return penalty

    def _optimize(self, show_progress: bool = False) -> OptimizationResult:
        """执行贪心优化（优化版）"""
        max_iters = self.config.n_points if self.config.n_points > 0 else self.config.max_iterations

        steps: List[Solution] = []
        residual_polygon = self.region.polygon
        n_iterations = 0

        # 预计算常量
        max_allowable = self.footprint_radius * 2.0 / 3.0
        diameter = self.diameter

        # 获取进度条
        pbar = None
        if show_progress:
            try:
                from tqdm import tqdm
                pbar = tqdm(total=max_iters, desc="Greedy")
            except ImportError:
                pass

        while n_iterations < max_iters:
            n_iterations += 1

            existing_centers = [s.positions[0] for s in steps]

            # ========== Step 1: 快速预筛选候选点 ==========
            # 排除明显不合格的候选点
            valid_indices = []
            for i, (cx, cy) in enumerate(self.candidate_points):
                # 快速排除：到残余区域距离检查
                dist_to_edge = self.region.polygon.exterior.distance(Point(cx, cy))
                if dist_to_edge < max_allowable * 0.5:
                    continue

                # 排除与已有点过于接近的
                too_close = False
                for ecx, ecy in existing_centers:
                    if np.sqrt((cx - ecx)**2 + (cy - ecy)**2) < self.footprint_radius:
                        too_close = True
                        break
                if too_close:
                    continue

                valid_indices.append(i)

            if not valid_indices:
                break

            # ========== Step 2: 评估有效候选点 ==========
            candidate_scores = []

            for i in valid_indices:
                cx, cy = self.candidate_points[i]

                # 快速覆盖估计
                raw_coverage = self._quick_coverage_estimate(cx, cy, residual_polygon)
                if raw_coverage <= 0:
                    continue

                # 边界距离约束
                boundary_dist = self.region.polygon.exterior.distance(Point(cx, cy))
                if boundary_dist < max_allowable:
                    continue

                # 加权覆盖
                weighted_coverage = self._compute_weighted_coverage_fast(cx, cy, residual_polygon)

                # 重叠惩罚
                overlap_penalty = self._compute_overlap_penalty(cx, cy, existing_centers)

                # 有效覆盖 = 加权覆盖 - 重叠惩罚
                effective_coverage = weighted_coverage - overlap_penalty * 0.5

                # 越界检查
                footprint = Point(cx, cy).buffer(self.footprint_radius)
                overflow_area = footprint.difference(self.region.polygon).area
                overflow_ratio = overflow_area / self.footprint_area if self.footprint_area > 0 else 0

                if not self.config.allow_overflow and overflow_ratio > 0:
                    continue

                # 越界惩罚
                if overflow_ratio > self.config.overflow_tolerance:
                    effective_coverage *= (1.0 - overflow_ratio)

                candidate_scores.append((
                    cx, cy, effective_coverage, weighted_coverage,
                    raw_coverage, overlap_penalty, boundary_dist
                ))

            # 如果没有有效候选，放宽条件重试
            if not candidate_scores:
                for i in valid_indices:
                    cx, cy = self.candidate_points[i]

                    raw_coverage = self._quick_coverage_estimate(cx, cy, residual_polygon)
                    if raw_coverage <= 0:
                        continue

                    boundary_dist = self.region.polygon.exterior.distance(Point(cx, cy))
                    if boundary_dist < max_allowable * 0.3:
                        continue

                    weighted_coverage = self._compute_weighted_coverage_fast(cx, cy, residual_polygon)
                    overlap_penalty = self._compute_overlap_penalty(cx, cy, existing_centers)
                    effective_coverage = weighted_coverage - overlap_penalty * 0.3

                    footprint = Point(cx, cy).buffer(self.footprint_radius)
                    overflow_area = footprint.difference(self.region.polygon).area
                    overflow_ratio = overflow_area / self.footprint_area if self.footprint_area > 0 else 0

                    if not self.config.allow_overflow and overflow_ratio > 0:
                        continue

                    candidate_scores.append((
                        cx, cy, effective_coverage, weighted_coverage,
                        raw_coverage, overlap_penalty, boundary_dist
                    ))

            if not candidate_scores:
                break

            # ========== Step 3: 选择最优 ==========
            # 按有效覆盖排序
            candidate_scores.sort(key=lambda c: c[2], reverse=True)

            best_cx, best_cy = candidate_scores[0][0], candidate_scores[0][1]

            # ========== Step 4: 细网格细化（可选）============
            # 只对前10个候选进行细网格搜索
            best_score = candidate_scores[0][2]
            for candidate in candidate_scores[:10]:
                cx, cy = candidate[0], candidate[1]

                # 在周围做细网格搜索
                fine_candidates = []
                fx = cx - self.grid_step
                while fx <= cx + self.grid_step:
                    fy = cy - self.grid_step
                    while fy <= cy + self.grid_step:
                        point = Point(fx, fy)
                        if self.region.polygon.contains(point):
                            dist_to_edge = self.region.polygon.exterior.distance(point)
                            if dist_to_edge >= max_allowable:
                                raw_cov = self._quick_coverage_estimate(fx, fy, residual_polygon)
                                if raw_cov > 0:
                                    w_cov = self._compute_weighted_coverage_fast(fx, fy, residual_polygon)
                                    overlap = self._compute_overlap_penalty(fx, fy, existing_centers)
                                    effective = w_cov - overlap * 0.5

                                    if effective > best_score:
                                        best_score = effective
                                        best_cx, best_cy = fx, fy

                        fy += self.fine_step
                    fx += self.fine_step

            # ========== Step 5: 放置并更新 ==========
            footprint = Point(best_cx, best_cy).buffer(self.footprint_radius)
            residual_polygon = residual_polygon.difference(footprint)

            if isinstance(residual_polygon, MultiPolygon):
                residual_polygon = max(residual_polygon.geoms, key=lambda p: p.area)
            elif residual_polygon.is_empty:
                residual_polygon = Polygon()

            steps.append(Solution(positions=[(best_cx, best_cy)]))

            # 保存中间结果
            if self.result_saver is not None:
                current_positions = [pos for step in steps for pos in step.positions]
                current_stats = {
                    "coverage_ratio": 1.0 - residual_polygon.area / self.region.polygon.area if self.region.polygon.area > 0 else 0,
                    "residual_ratio": residual_polygon.area / self.region.polygon.area if self.region.polygon.area > 0 else 0,
                    "n_points": len(steps)
                }
                self.result_saver.save_iteration(
                    iteration=n_iterations,
                    positions=current_positions,
                    fitness=self.geometry_evaluator.evaluate(current_positions),
                    stats=current_stats
                )

            if pbar:
                coverage = 1.0 - residual_polygon.area / self.region.polygon.area if self.region.polygon.area > 0 else 0
                pbar.set_postfix({
                    '点': len(steps),
                    '覆盖': f'{coverage:.1%}'
                })
                pbar.update(1)

            # 检查停止条件
            residual_ratio = residual_polygon.area / self.region.polygon.area if self.region.polygon.area > 0 else 0

            if self.config.n_points > 0:
                if len(steps) >= self.config.n_points:
                    break
            else:
                if residual_ratio < self.config.min_residual_ratio:
                    break
                if residual_polygon.area < 1.0:
                    break

        if pbar:
            pbar.close()

        # ========== 后处理 ==========
        steps = self._remove_redundant(steps)

        # 构建结果
        positions = [pos for step in steps for pos in step.positions]
        self.n_evaluations = n_iterations * len(self.candidate_points)

        residual_ratio = residual_polygon.area / self.region.polygon.area if self.region.polygon.area > 0 else 0

        result = OptimizationResult(
            solution=Solution(positions=positions),
            fitness=self.fitness_fn.evaluate(positions),
            n_evaluations=self.n_evaluations,
            converged=residual_ratio < self.config.min_residual_ratio if self.config.n_points == 0 else len(steps) >= self.config.n_points
        )

        # 保存最终结果
        if self.result_saver is not None:
            final_stats = {
                "coverage_ratio": result.fitness,
                "residual_ratio": residual_ratio,
                "n_points": len(positions)
            }
            self.result_saver.save_final(
                positions=positions,
                fitness=result.fitness,
                stats=final_stats,
                elapsed_time=0.0
            )

        return result

    def _remove_redundant(self, steps: List[Solution]) -> List[Solution]:
        """删除冗余点"""
        if len(steps) < 2:
            return steps

        min_exclusive_area = self.footprint_area * 0.15

        valid_steps = []
        for i, step in enumerate(steps):
            x, y = step.positions[0]
            current_footprint = Point(x, y).buffer(self.footprint_radius)

            other_positions = [
                steps[j].positions[0]
                for j in range(len(steps)) if j != i
            ]

            if other_positions:
                other_footprints = [
                    Point(ox, oy).buffer(self.footprint_radius)
                    for ox, oy in other_positions
                ]
                other_union = unary_union(other_footprints)
                exclusive = current_footprint.difference(other_union)
                exclusive_area = exclusive.area if not exclusive.is_empty else 0
            else:
                exclusive_area = current_footprint.intersection(self.region.polygon).area

            if exclusive_area >= min_exclusive_area:
                valid_steps.append(step)

        return valid_steps
