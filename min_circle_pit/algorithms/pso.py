"""
algorithms.pso - 粒子群优化算法实现
====================================

PSO (Particle Swarm Optimization) 算法

算法原理：
- 初始化一群随机粒子（候选解）
- 每个粒子有位置和速度，在解空间飞行
- 粒子根据个人最优和全局最优调整位置
- 迭代寻优

适用场景：
- 连续空间的优化问题
- 需要全局搜索能力
- 对参数敏感度较低

参数说明：
- n_particles: 粒子群规模（默认30）
- max_iter: 最大迭代次数
- w: 惯性权重（默认0.7）
- c1: 个体学习因子（默认1.5）
- c2: 社会学习因子（默认1.5）
"""

import numpy as np
from typing import Optional, List, Tuple
from shapely.geometry import Point, Polygon, MultiPolygon
from shapely.ops import unary_union

from ..polygon_builder import Region
from ..filler_calculator import FillerConfig
from .base import (
    AlgorithmBase,
    FitnessFunction,
    Solution,
    OptimizationResult,
    clip_to_bounds,
    ensure_random_seed
)


class PSOSolver(AlgorithmBase):
    """
    粒子群优化算法求解器

    算法流程：
    1. 初始化粒子群（随机放置 n_points 个放料点）
    2. 迭代优化：
       a. 计算每个粒子的适应度
       b. 更新个人最优和全局最优
       c. 更新粒子速度和位置
       d. 边界处理
    3. 返回全局最优解
    """

    # PSO 默认参数
    DEFAULT_N_PARTICLES = 30
    DEFAULT_MAX_ITER = 100
    DEFAULT_W = 0.7       # 惯性权重
    DEFAULT_C1 = 1.5      # 个体学习因子
    DEFAULT_C2 = 1.5      # 社会学习因子
    DEFAULT_V_MAX = 5.0   # 最大速度

    def __init__(
        self,
        region: Region,
        config: FillerConfig,
        seed: Optional[int] = None,
        output_dir: Optional[str] = None
    ):
        super().__init__(region, config, seed, output_dir)

        # PSO 参数
        self.n_particles = getattr(config, 'pso_n_particles', self.DEFAULT_N_PARTICLES)
        self.max_iter = getattr(config, 'pso_max_iter', self.DEFAULT_MAX_ITER)
        self.w = getattr(config, 'pso_w', self.DEFAULT_W)
        self.c1 = getattr(config, 'pso_c1', self.DEFAULT_C1)
        self.c2 = getattr(config, 'pso_c2', self.DEFAULT_C2)
        self.v_max = getattr(config, 'pso_v_max', self.DEFAULT_V_MAX)

        # 放料点数量
        self.n_points = config.n_points if config.n_points > 0 else 10

        # 预计算
        self.footprint_area = np.pi * config.footprint_radius ** 2
        self.bounds = self._compute_bounds()

        # 深度权重
        self.depth_weights = region.depth_weights
        self.resolution = region.resolution

    def _compute_bounds(self) -> Tuple[float, float, float, float]:
        """计算搜索边界"""
        pit_bounds = self.region.polygon.bounds
        padding = self.config.footprint_radius
        return (
            pit_bounds[0] - padding,  # min_x
            pit_bounds[1] - padding,  # min_y
            pit_bounds[2] + padding,  # max_x
            pit_bounds[3] + padding   # max_y
        )

    def _generate_random_position(self) -> np.ndarray:
        """
        生成随机粒子位置

        返回
        ----
        np.ndarray: 位置数组，形状 (n_points * 2,)
            [x1, y1, x2, y2, ..., xn, yn]
        """
        min_x, min_y, max_x, max_y = self.bounds
        positions = np.zeros(self.n_points * 2)

        for i in range(self.n_points):
            # 找到有效位置
            valid = False
            attempts = 0
            while not valid and attempts < 100:
                x = self.rng.uniform(min_x, max_x)
                y = self.rng.uniform(min_y, max_y)

                # 检查是否在多边形内
                if self.region.polygon.contains(Point(x, y)):
                    # 检查边界距离
                    dist_to_edge = self.region.polygon.exterior.distance(Point(x, y))
                    if dist_to_edge >= self.config.footprint_radius * 2.0 / 3.0:
                        valid = True

                attempts += 1

            positions[i * 2] = x if valid else self.rng.uniform(min_x, max_x)
            positions[i * 2 + 1] = y if valid else self.rng.uniform(min_y, max_y)

        return positions

    def _clip_to_bounds(self, positions: np.ndarray) -> np.ndarray:
        """将粒子位置限制在边界内"""
        min_x, min_y, max_x, max_y = self.bounds
        clipped = np.clip(positions, [min_x, min_y] * self.n_points,
                         [max_x, max_y] * self.n_points)
        return clipped

    def _clip_to_polygon(self, positions: np.ndarray) -> np.ndarray:
        """
        将粒子位置限制在多边形内

        如果某点移出多边形，则重新随机放置
        """
        clipped = positions.copy()
        min_x, min_y, max_x, max_y = self.bounds

        for i in range(self.n_points):
            x, y = clipped[i * 2], clipped[i * 2 + 1]
            point = Point(x, y)

            # 如果不在多边形内，重新随机放置
            if not self.region.polygon.contains(point):
                for _ in range(50):
                    new_x = self.rng.uniform(min_x, max_x)
                    new_y = self.rng.uniform(min_y, max_y)
                    new_point = Point(new_x, new_y)
                    if self.region.polygon.contains(new_point):
                        clipped[i * 2] = new_x
                        clipped[i * 2 + 1] = new_y
                        break

        return clipped

    def _positions_to_list(self, positions: np.ndarray) -> List[Tuple[float, float]]:
        """将位置数组转换为坐标列表"""
        result = []
        for i in range(self.n_points):
            result.append((float(positions[i * 2]), float(positions[i * 2 + 1])))
        return result

    def _compute_velocity(
        self,
        velocity: np.ndarray,
        position: np.ndarray,
        pbest: np.ndarray,
        gbest: np.ndarray
    ) -> np.ndarray:
        """
        计算粒子速度

        v = w * v + c1 * r1 * (pbest - x) + c2 * r2 * (gbest - x)
        """
        r1 = self.rng.random(self.n_points * 2)
        r2 = self.rng.random(self.n_points * 2)

        cognitive = self.c1 * r1 * (pbest - position)
        social = self.c2 * r2 * (gbest - position)

        new_velocity = self.w * velocity + cognitive + social

        # 限制速度
        new_velocity = np.clip(new_velocity, -self.v_max, self.v_max)

        return new_velocity

    def _optimize(self, show_progress: bool = False) -> OptimizationResult:
        """执行 PSO 优化"""
        # 初始化粒子群
        particles = np.array([
            self._generate_random_position() for _ in range(self.n_particles)
        ])
        velocities = np.array([
            self.rng.uniform(-self.v_max, self.v_max, self.n_points * 2)
            for _ in range(self.n_particles)
        ])

        # 初始化个人最优和全局最优
        fitness_fn = FitnessFunction(self.region, self.config)
        pbest_positions = particles.copy()
        pbest_fitness = np.array([
            fitness_fn.evaluate(self._positions_to_list(p))
            for p in particles
        ])

        gbest_idx = np.argmax(pbest_fitness)
        gbest_position = particles[gbest_idx].copy()
        gbest_fitness = pbest_fitness[gbest_idx]

        # 进度条
        if show_progress:
            try:
                from tqdm import tqdm
                pbar = tqdm(total=self.max_iter, desc="PSO")
            except ImportError:
                pbar = None
                show_progress = False

        # 迭代
        n_iterations = 0
        for iteration in range(self.max_iter):
            n_iterations += 1

            # 更新粒子
            for i in range(self.n_particles):
                # 计算新速度
                velocities[i] = self._compute_velocity(
                    velocities[i], particles[i], pbest_positions[i], gbest_position
                )

                # 更新位置
                particles[i] += velocities[i]

                # 边界处理
                particles[i] = self._clip_to_bounds(particles[i])
                particles[i] = self._clip_to_polygon(particles[i])

                # 计算适应度
                positions_list = self._positions_to_list(particles[i])
                current_fitness = fitness_fn.evaluate(positions_list)

                # 更新个人最优
                if current_fitness > pbest_fitness[i]:
                    pbest_fitness[i] = current_fitness
                    pbest_positions[i] = particles[i].copy()

                    # 更新全局最优
                    if current_fitness > gbest_fitness:
                        gbest_fitness = current_fitness
                        gbest_position = particles[i].copy()

            # 保存中间结果
            if self.result_saver is not None:
                best_positions_list = self._positions_to_list(gbest_position)
                current_stats = {
                    "best_fitness": float(gbest_fitness),
                    "avg_fitness": float(np.mean(pbest_fitness)),
                    "iteration": n_iterations
                }
                self.result_saver.save_iteration(
                    iteration=n_iterations,
                    positions=best_positions_list,
                    fitness=gbest_fitness,
                    stats=current_stats
                )

            if show_progress and pbar:
                pbar.set_postfix({
                    'best': f'{gbest_fitness:.4f}',
                    'n_pts': self.n_points
                })
                pbar.update(1)

        if show_progress and pbar:
            pbar.close()

        # 构建结果
        best_positions = self._positions_to_list(gbest_position)
        self.n_evaluations = n_iterations * self.n_particles

        # 计算收敛指标
        residual_polygon = self._compute_residual(best_positions)
        residual_ratio = residual_polygon.area / self.region.polygon.area \
            if self.region.polygon.area > 0 else 0

        # 保存最终结果
        if self.result_saver is not None:
            final_stats = {
                "coverage_ratio": 1.0 - residual_ratio,
                "residual_ratio": residual_ratio,
                "n_points": len(best_positions)
            }
            self.result_saver.save_final(
                positions=best_positions,
                fitness=gbest_fitness,
                stats=final_stats,
                elapsed_time=0.0
            )

        result = OptimizationResult(
            solution=Solution(positions=best_positions),
            fitness=gbest_fitness,
            n_evaluations=self.n_evaluations,
            converged=residual_ratio < self.config.min_residual_ratio
        )

        return result

    def _compute_residual(self, positions: List[Tuple[float, float]]) -> Polygon:
        """计算残余区域"""
        footprints = [
            Point(x, y).buffer(self.config.footprint_radius)
            for x, y in positions
        ]

        if not footprints:
            return self.region.polygon

        union = unary_union(footprints)
        residual = self.region.polygon.difference(union)

        if residual.is_empty:
            return Polygon()
        elif isinstance(residual, MultiPolygon):
            return max(residual.geoms, key=lambda p: p.area)
        return residual
