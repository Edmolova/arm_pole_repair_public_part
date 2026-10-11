"""
algorithms.base - 算法基类和通用函数
====================================

定义统一的算法接口和通用数据结构

重要：
- 算法内部搜索可以使用自己的快速评价
- 最终结果必须使用 GeometryFitnessEvaluator 进行统一精确评价
"""

import time
import json
import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Callable, Dict, Any
from pathlib import Path
from datetime import datetime
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from ..polygon_builder import Region
from ..filler_calculator import FillerConfig, FillingStep
from ..logger import get_logger
from .evaluator import GeometryFitnessEvaluator


# =============================================================================
# 数据结构
# =============================================================================

@dataclass
class Solution:
    """
    优化问题的解

    属性：
    - positions: 放料点坐标列表 [(x1,y1), (x2,y2), ...]
    - n_points: 放料点数量
    """
    positions: List[Tuple[float, float]]
    n_points: int = 0

    def __post_init__(self):
        if self.n_points == 0:
            self.n_points = len(self.positions)


@dataclass
class OptimizationResult:
    """
    优化结果

    属性：
    - solution: 最优解
    - fitness: 适应度值（搜索阶段使用，可能不精确）
    - n_evaluations: 适应度评估次数
    - elapsed_time: 运行时间(秒)
    - converged: 是否收敛
    """
    solution: Solution
    fitness: float = 0.0
    n_evaluations: int = 0
    elapsed_time: float = 0.0
    converged: bool = False


# =============================================================================
# 适应度函数（兼容旧接口，内部使用统一评价器）
# =============================================================================

class FitnessFunction:
    """
    适应度函数 - 兼容旧接口

    内部使用 GeometryFitnessEvaluator 进行评价
    """

    def __init__(self, region: Region, config: FillerConfig):
        self.region = region
        self.config = config
        self.evaluator = GeometryFitnessEvaluator(region, config)

    def evaluate(self, positions: List[Tuple[float, float]]) -> float:
        """
        评估给定放料方案的质量

        参数
        ----
        positions : List[(x, y)]
            放料点坐标列表

        返回
        ----
        fitness : float
            适应度值（越高越好）
        """
        return self.evaluator.evaluate(positions, return_details=False)

    def evaluate_detailed(self, positions: List[Tuple[float, float]]) -> dict:
        """
        详细评估（用于结果分析）

        返回
        ----
        stats : dict
            包含 coverage_ratio, overflow_ratio, overlap_ratio, n_points 等
        """
        return self.evaluator.evaluate_detailed(positions)


# =============================================================================
# 算法基类
# =============================================================================

class AlgorithmBase(ABC):
    """
    优化算法基类

    所有算法必须实现：
    - _optimize(): 执行优化
    - _generate_initial(): 生成初始解
    """

    def __init__(
        self,
        region: Region,
        config: FillerConfig,
        seed: Optional[int] = None,
        output_dir: Optional[str] = None
    ):
        self.region = region
        self.config = config
        self.fitness_fn = FitnessFunction(region, config)
        self.rng = np.random.default_rng(seed)
        self.n_evaluations = 0

        # 边界约束
        self.bounds = self._compute_bounds()

        # 获取logger
        self.logger = get_logger(self.__class__.__name__)

        # 结果保存器
        self.output_dir = output_dir
        self.result_saver = None
        if output_dir is not None:
            algo_name = self.__class__.__name__.replace("Solver", "").lower()
            self.result_saver = AlgorithmResultSaver(
                output_dir=output_dir,
                algorithm_name=algo_name,
                save_interval=1
            )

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

    @abstractmethod
    def _optimize(self, show_progress: bool = False) -> OptimizationResult:
        """
        执行优化算法（子类实现）

        返回
        ----
        result : OptimizationResult
            优化结果
        """
        pass

    def optimize(self, show_progress: bool = False) -> OptimizationResult:
        """
        执行优化（带计时）

        返回
        ----
        result : OptimizationResult
            优化结果
        """
        algo_name = self.__class__.__name__.replace("Solver", "").lower()
        self.logger.info(f"[{algo_name.upper()}] 开始优化")
        self.logger.debug(f"  坑槽面积: {self.region.polygon.area:.2f}")
        self.logger.debug(f"  放料半径: {self.config.footprint_radius}")
        self.logger.debug(f"  放料面积: {np.pi * self.config.footprint_radius ** 2:.2f}")

        start_time = time.time()
        result = self._optimize(show_progress)
        result.elapsed_time = time.time() - start_time

        self.logger.info(
            f"[{algo_name.upper()}] 优化完成 | "
            f"适应度={result.fitness:.4f} | "
            f"点数={len(result.solution.positions)} | "
            f"收敛={result.converged} | "
            f"耗时={result.elapsed_time:.3f}s"
        )

        return result

    def to_filling_result(self, opt_result: OptimizationResult) -> 'FillingResult':
        """
        将优化结果转换为 FillingResult

        参数
        ----
        opt_result : OptimizationResult

        返回
        ----
        result : FillingResult
        """
        from ..filler_calculator import FillingResult

        positions = opt_result.solution.positions

        # 构建放料步骤
        steps = []
        for i, (cx, cy) in enumerate(positions):
            step = FillingStep(
                cx=cx,
                cy=cy,
                footprint_radius=self.config.footprint_radius,
                covered_area=0,  # 简化计算
                new_coverage=0,
                residual_area=0
            )
            steps.append(step)

        # 详细评估
        stats = self.fitness_fn.evaluate_detailed(positions)

        return FillingResult(
            steps=steps,
            total_coverage_ratio=stats["coverage_ratio"],
            total_overflow_ratio=stats["overflow_ratio"],
            total_overlap_ratio=stats.get("overlap_ratio", 0.0),
            residual_ratio=stats["residual_ratio"],
            n_iterations=opt_result.n_evaluations,
            converged=opt_result.converged
        )


# =============================================================================
# 算法结果保存器
# =============================================================================

class AlgorithmResultSaver:
    """
    算法迭代过程结果保存器

    功能：
    - 实时保存算法迭代过程中的中间结果
    - 每代/每步保存一次，避免最后一次性保存丢失数据
    - 文件命名规范，带时间戳

    保存的文件结构：
    output_dir/
    ├── iterations/
    │   ├── {algo}_iter_001.json   # 第1代/步的结果
    │   ├── {algo}_iter_002.json   # 第2代/步的结果
    │   └── ...
    └── final/
        └── {algo}_final.json       # 最终结果
    """

    def __init__(
        self,
        output_dir: str,
        algorithm_name: str,
        save_interval: int = 1
    ):
        """
        初始化结果保存器

        参数
        ----
        output_dir : str
            输出目录
        algorithm_name : str
            算法名称（用于文件名）
        save_interval : int
            保存间隔（每N代/步保存一次）
        """
        self.output_dir = Path(output_dir)
        self.algorithm_name = algorithm_name
        self.save_interval = save_interval
        self.iteration_count = 0

        # 创建子目录
        self.iterations_dir = self.output_dir / "iterations"
        self.final_dir = self.output_dir / "final"

        # 创建目录
        self.iterations_dir.mkdir(parents=True, exist_ok=True)
        self.final_dir.mkdir(parents=True, exist_ok=True)

        # 生成时间戳
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 获取logger
        self.logger = get_logger(f"{algorithm_name}.saver")

        self.logger.info(f"结果保存目录: {self.output_dir}")

    def save_iteration(
        self,
        iteration: int,
        positions: List[Tuple[float, float]],
        fitness: float,
        stats: Dict[str, Any]
    ) -> None:
        """
        保存单次迭代结果

        参数
        ----
        iteration : int
            当前迭代次数
        positions : List[Tuple[float, float]]
            当前解的放料点位置
        fitness : float
            当前适应度
        stats : Dict[str, Any]
            其他统计数据
        """
        self.iteration_count += 1

        # 根据保存间隔决定是否保存
        if self.iteration_count % self.save_interval != 0:
            return

        # 构建数据
        data = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "iteration": iteration,
            "algorithm": self.algorithm_name,
            "fitness": float(fitness),
            "n_points": len(positions),
            "positions": [
                {"cx": float(x), "cy": float(y)}
                for x, y in positions
            ],
            "stats": stats
        }

        # 文件名：{algo}_iter_{序号:04d}.json
        filename = f"{self.algorithm_name}_iter_{iteration:04d}.json"
        filepath = self.iterations_dir / filename

        # 实时写入（force_flush 由调用者保证）
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        self.logger.debug(f"保存迭代 {iteration} 结果到 {filepath}")

    def save_final(
        self,
        positions: List[Tuple[float, float]],
        fitness: float,
        stats: Dict[str, Any],
        elapsed_time: float = 0.0
    ) -> Path:
        """
        保存最终结果

        参数
        ----
        positions : List[Tuple[float, float]]
            最终解的放料点位置
        fitness : float
            最终适应度
        stats : Dict[str, Any]
            其他统计数据
        elapsed_time : float
            总耗时

        返回
        ----
        Path
            保存的文件路径
        """
        data = {
            "timestamp": self.timestamp,
            "final_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "algorithm": self.algorithm_name,
            "fitness": float(fitness),
            "elapsed_time": float(elapsed_time),
            "n_iterations": self.iteration_count,
            "n_points": len(positions),
            "positions": [
                {"cx": float(x), "cy": float(y)}
                for x, y in positions
            ],
            "stats": stats
        }

        # 文件名：{algo}_final_{timestamp}.json
        filename = f"{self.algorithm_name}_final_{self.timestamp}.json"
        filepath = self.final_dir / filename

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        self.logger.info(f"保存最终结果到 {filepath}")

        return filepath


# =============================================================================
# 辅助函数
# =============================================================================

def ensure_random_seed(seed: Optional[int]) -> np.random.Generator:
    """
    确保随机种子

    参数
    ----
    seed : int, optional

    返回
    ----
    rng : np.random.Generator
    """
    return np.random.default_rng(seed)


def clip_to_bounds(
    x: float, y: float,
    bounds: Tuple[float, float, float, float]
) -> Tuple[float, float]:
    """
    将点限制在边界内

    参数
    ----
    x, y : float
        原始坐标
    bounds : (min_x, min_y, max_x, max_y)

    返回
    ----
    (x, y) : tuple
        裁剪后的坐标
    """
    min_x, min_y, max_x, max_y = bounds
    return (
        max(min_x, min(max_x, x)),
        max(min_y, min(max_y, y))
    )


def generate_random_position(
    bounds: Tuple[float, float, float, float],
    rng: np.random.Generator
) -> Tuple[float, float]:
    """
    在边界内生成随机位置

    参数
    ----
    bounds : (min_x, min_y, max_x, max_y)
    rng : np.random.Generator

    返回
    ----
    (x, y) : tuple
    """
    min_x, min_y, max_x, max_y = bounds
    x = rng.uniform(min_x, max_x)
    y = rng.uniform(min_y, max_y)
    return (x, y)


def distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """计算两点距离"""
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
