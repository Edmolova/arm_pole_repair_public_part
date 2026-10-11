"""
algorithms.adaptive_pso - 热启动自适应增量 PSO (DWPP)
======================================================

深度加权放料点布置 (Depth-Weighted Point Placement, DWPP) 算法。

以 PSO 为主要位置优化器，通过四项机制实现「放料点数 + 位姿」的协同优化，
在满足残余率约束 (residual_ratio <= min_residual_ratio) 的前提下尽可能减少放料点数：

1. 残余驱动的点数扩展 (residual-driven point expansion)
   从 adaptive_min_points 个放料点出发，若残余率高于阈值，则逐点增加放料点数。

2. 跨维度种群热启动 (cross-dimension warm start)
   扩点时继承上一阶段的最优结构（pbest/gbest），仅对新增维度随机初始化，
   使新阶段从接近最优解的位置出发，而非完全冷启动。

3. 自适应计算预算 (adaptive computation budget)
   每个阶段的基础迭代预算固定；若连续阶段残余率改善低于停滞阈值，
   则追加迭代预算以帮助跳出局部最优。

4. 点数回退 (point rollback)
   满足残余率约束后，尝试移除贡献最小的放料点并短程精修位姿；
   若移除后仍满足约束则接受，否则保留原解。

设计原则：
- 最终结果统一通过 GeometryFitnessEvaluator 精确评价；
- 搜索内部复用 PSOSolver 的速度/位置更新算子；
- 所有超参通过 FillerConfig 下发，保证单一数据源与可复现性。
"""

import numpy as np
from typing import List, Tuple

from shapely.geometry import Point
from shapely.ops import unary_union

from ..polygon_builder import Region
from ..filler_calculator import FillerConfig
from .base import (
    FitnessFunction,
    Solution,
    OptimizationResult,
)
from .pso import PSOSolver


class AdaptivePSOSolver(PSOSolver):
    """
    热启动自适应增量 PSO 求解器（DWPP）

    算法流程：
    1. 以 adaptive_min_points 个放料点冷启动初始化种群；
    2. 运行单阶段 PSO 精修位姿，评估残余率；
    3. 若残余率 > min_residual_ratio：
       a. 检测停滞程度，自适应分配下一阶段迭代预算；
       b. 放料点数 +1，跨维度热启动新种群；
       c. 返回步骤 2；
    4. 若残余率 <= min_residual_ratio：
       a. 若启用回退，移除贡献最小的放料点并短程精修；
       b. 重复回退直至再移除一点即违反约束；
    5. 返回最少放料点数与最优位姿。
    """

    def __init__(
        self,
        region: Region,
        config: FillerConfig,
        seed: int | None = None,
        output_dir: str | None = None
    ):
        super().__init__(region, config, seed, output_dir)

        # 自适应增量参数
        self.min_points = max(1, int(getattr(config, 'adaptive_min_points', 1)))
        self.max_points = max(self.min_points, int(getattr(config, 'adaptive_max_points', 40)))
        self.budget_base = int(getattr(config, 'adaptive_budget_base', 30))
        self.budget_max = max(self.budget_base, int(getattr(config, 'adaptive_budget_max', 80)))
        self.stagnation_tol = float(getattr(config, 'adaptive_stagnation_tol', 0.005))
        self.stagnation_budget = int(getattr(config, 'adaptive_stagnation_budget', 15))
        self.rollback_enabled = bool(getattr(config, 'adaptive_rollback', True))

        self.tau = config.min_residual_ratio

        # 固定点数模式（n_points > 0）：退化为单阶段固定 PSO
        self.fixed_mode = config.n_points > 0
        if self.fixed_mode:
            self.n_points = config.n_points

    # ------------------------------------------------------------------
    # 单阶段 PSO（可热启动）
    # ------------------------------------------------------------------
    def _run_stage(
        self,
        particles: np.ndarray,
        velocities: np.ndarray,
        budget: int
    ) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """运行单阶段 PSO，支持热启动种群。

        参数
        ----
        particles : (P, n*2) 初始种群
        velocities : (P, n*2) 初始速度
        budget : int 本阶段迭代次数

        返回
        ----
        gbest_position, gbest_fitness, particles, velocities, pbest_positions, pbest_fitness
        """
        self.n_points = particles.shape[1] // 2
        fitness_fn = FitnessFunction(self.region, self.config)

        pbest_positions = particles.copy()
        pbest_fitness = np.array([
            fitness_fn.evaluate(self._positions_to_list(p)) for p in particles
        ])
        gbest_idx = int(np.argmax(pbest_fitness))
        gbest_position = particles[gbest_idx].copy()
        gbest_fitness = float(pbest_fitness[gbest_idx])

        for _ in range(int(budget)):
            for i in range(self.n_particles):
                velocities[i] = self._compute_velocity(
                    velocities[i], particles[i], pbest_positions[i], gbest_position
                )
                particles[i] = particles[i] + velocities[i]
                particles[i] = self._clip_to_bounds(particles[i])
                particles[i] = self._clip_to_polygon(particles[i])

                cur_fit = fitness_fn.evaluate(self._positions_to_list(particles[i]))
                if cur_fit > pbest_fitness[i]:
                    pbest_fitness[i] = cur_fit
                    pbest_positions[i] = particles[i].copy()
                    if cur_fit > gbest_fitness:
                        gbest_fitness = cur_fit
                        gbest_position = particles[i].copy()

        self.n_evaluations += int(budget) * self.n_particles
        return gbest_position, gbest_fitness, particles, velocities, pbest_positions, pbest_fitness

    # ------------------------------------------------------------------
    # 初始化与热启动
    # ------------------------------------------------------------------
    def _init_population(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """冷启动初始化 n 个放料点的种群"""
        self.n_points = n
        particles = np.array([
            self._generate_random_position() for _ in range(self.n_particles)
        ])
        velocities = np.array([
            self.rng.uniform(-self.v_max, self.v_max, n * 2)
            for _ in range(self.n_particles)
        ])
        return particles, velocities

    def _generate_single_point(self) -> np.ndarray:
        """在坑槽多边形内生成一个有效随机点"""
        min_x, min_y, max_x, max_y = self.bounds
        for _ in range(100):
            x = self.rng.uniform(min_x, max_x)
            y = self.rng.uniform(min_y, max_y)
            if self.region.polygon.contains(Point(x, y)):
                return np.array([x, y])
        return np.array([self.rng.uniform(min_x, max_x), self.rng.uniform(min_y, max_y)])

    def _best_new_point(self, gbest_position: np.ndarray) -> np.ndarray:
        """在残余区域放置最优新点（取残余多边形代表点）"""
        residual = self._compute_residual(self._positions_to_list(gbest_position))
        if residual.is_empty or residual.area <= 0:
            return self._generate_single_point()
        p = residual.representative_point()
        return np.array([p.x, p.y])

    def _expand_warm_start(
        self,
        particles: np.ndarray,
        velocities: np.ndarray,
        pbest_positions: np.ndarray,
        gbest_position: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """跨维度热启动：放料点数 n -> n+1。

        - 精英粒子继承 gbest 的 n 点结构 + 残余区域最优新点；
        - 其余粒子继承各自 pbest 的 n 点结构 + 随机新点；
        - 速度仅对新增维度随机初始化。
        """
        p = particles.shape[0]
        new_points = np.array([self._generate_single_point() for _ in range(p)])
        new_points[0] = self._best_new_point(gbest_position)

        new_particles = np.concatenate([pbest_positions, new_points], axis=1)
        new_particles[0] = np.concatenate([gbest_position, new_points[0]])

        new_velocities = np.concatenate([
            velocities,
            self.rng.uniform(-self.v_max, self.v_max, (p, 2)),
        ], axis=1)
        return new_particles, new_velocities

    # ------------------------------------------------------------------
    # 评价辅助
    # ------------------------------------------------------------------
    def _residual_ratio(self, positions: List[Tuple[float, float]]) -> float:
        """计算给定方案的真实残余率（与 GeometryFitnessEvaluator 定义一致）。

        注意：这里使用放料圆并集覆盖坑槽后的真实残余面积，而非
        PSOSolver._compute_residual 返回的最大残余分量，避免停止条件被低估。
        """
        if not positions:
            return 1.0
        residual_area = self._compute_residual_area(positions)
        return residual_area / self.region.polygon.area if self.region.polygon.area > 0 else 0.0

    def _compute_residual_area(self, positions: List[Tuple[float, float]]) -> float:
        """计算未被放料圆覆盖的坑槽总面积（残余面积）。"""
        footprints = [Point(x, y).buffer(self.config.footprint_radius) for x, y in positions]
        union = unary_union(footprints)
        residual = self.region.polygon.difference(union)
        return 0.0 if residual.is_empty else float(residual.area)

    @staticmethod
    def _positions_array(positions: List[Tuple[float, float]]) -> np.ndarray:
        return np.array([c for xy in positions for c in xy], dtype=float)

    # ------------------------------------------------------------------
    # 点数回退
    # ------------------------------------------------------------------
    def _refine(self, positions: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """对给定点数做短程 PSO 精修（warm-start，小幅扰动）"""
        n = len(positions)
        if n == 0:
            return positions
        self.n_points = n
        base = self._positions_array(positions)
        p = self.n_particles
        particles = np.tile(base, (p, 1)) + self.rng.normal(
            0.0, self.config.footprint_radius * 0.3, (p, n * 2)
        )
        particles[0] = base
        velocities = self.rng.uniform(-self.v_max, self.v_max, (p, n * 2))
        budget = max(5, self.budget_base // 2)
        gbest_pos, _, _, _, _, _ = self._run_stage(particles, velocities, budget)
        return self._positions_to_list(gbest_pos)

    def _rollback(
        self,
        positions: List[Tuple[float, float]],
        n: int
    ) -> Tuple[List[Tuple[float, float]], int]:
        """满足约束后回退冗余放料点，同时短程精修位姿"""
        while n > self.min_points:
            best_idx: int | None = None
            best_res: float | None = None
            for i in range(n):
                reduced = positions[:i] + positions[i + 1:]
                r = self._residual_ratio(reduced)
                if r <= self.tau and (best_res is None or r < best_res):
                    best_res, best_idx = r, i
            if best_idx is None:
                break

            candidate = positions[:best_idx] + positions[best_idx + 1:]
            refined = self._refine(candidate)
            # 精修后仍可能违反约束，此时保留原解并结束回退
            if self._residual_ratio(refined) > self.tau:
                break
            positions = refined
            n -= 1
        return positions, n

    # ------------------------------------------------------------------
    # 自适应预算
    # ------------------------------------------------------------------
    def _stage_budget(self, stagnation: int) -> int:
        """根据停滞程度自适应分配本阶段迭代预算"""
        budget = self.budget_base + stagnation * self.stagnation_budget
        return max(1, min(int(budget), self.budget_max))

    # ------------------------------------------------------------------
    # 主优化循环
    # ------------------------------------------------------------------
    def _optimize(self, show_progress: bool = False) -> OptimizationResult:
        # 固定点数模式：委托父类固定 PSO
        if self.fixed_mode:
            return super()._optimize(show_progress)

        n = self.min_points
        particles, velocities = self._init_population(n)

        best_positions: List[Tuple[float, float]] = []
        best_residual = 1.0
        prev_residual = 1.0
        stagnation = 0

        gbest_position: np.ndarray | None = None

        while n <= self.max_points:
            budget = self._stage_budget(stagnation)
            gbest_position, _, particles, velocities, pbest_positions, _ = self._run_stage(
                particles, velocities, budget
            )

            positions = self._positions_to_list(gbest_position)
            residual = self._residual_ratio(positions)
            best_positions = positions
            best_residual = residual

            if residual <= self.tau:
                if self.rollback_enabled:
                    positions, n = self._rollback(positions, n)
                    best_positions = positions
                    best_residual = self._residual_ratio(positions)
                break

            # 停滞检测
            improvement = prev_residual - residual
            if improvement < self.stagnation_tol:
                stagnation += 1
            else:
                stagnation = 0
            prev_residual = residual

            # 点数扩展 + 跨维度热启动
            n += 1
            particles, velocities = self._expand_warm_start(
                particles, velocities, pbest_positions, gbest_position
            )

        return OptimizationResult(
            solution=Solution(positions=best_positions),
            fitness=0.0,
            n_evaluations=self.n_evaluations,
            converged=best_residual <= self.tau,
        )
