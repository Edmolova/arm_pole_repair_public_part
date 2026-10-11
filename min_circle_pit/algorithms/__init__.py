"""
algorithms - 放料点优化算法框架
==============================

统一的放料点优化算法接口

支持的算法：
- greedy: 贪心算法（基准）
- pso: 粒子群优化算法
- dwpp: 热启动自适应增量 PSO（depth-weighted point placement）

使用方式：
    from min_circle_pit.algorithms import calculate_filler

    # 贪心算法
    result = calculate_filler(region, config, algorithm="greedy")

    # PSO
    result = calculate_filler(region, config, algorithm="pso")

    # DWPP
    result = calculate_filler(region, config, algorithm="dwpp")

    # 固定随机种子
    result = calculate_filler(region, config, algorithm="pso", seed=42)

算法说明：
=========

1. 贪心算法 (Greedy)
   原理：每次选择能覆盖最多残余区域的放料点
   时间复杂度：O(n * m * k)，n=迭代次数，m=候选点数，k=已有点数
   优点：快速、简单、结果稳定
   缺点：容易陷入局部最优
   适用场景：快速求解、基准对比

2. 粒子群优化 (PSO)
   原理：模拟鸟群觅食行为，通过粒子飞行搜索最优解
   时间复杂度：O(g * p)，g=迭代次数，p=粒子数
   优点：全局搜索能力强、参数少
   缺点：对离散问题效率较低、参数敏感
   适用场景：连续空间优化、需要全局搜索

3. 热启动自适应增量 PSO (DWPP)
   原理：以残余率驱动放料点增量扩展，跨维度热启动 + 自适应预算 + 回滚
   优点：放料点随缺陷几何自适应、覆盖率高、预算可控
   适用场景：深度加权的坑槽放料点规划
"""

from .base import (
    AlgorithmBase,
    FitnessFunction,
    Solution,
    OptimizationResult
)
from .greedy import GreedySolver
from .pso import PSOSolver
from .adaptive_pso import AdaptivePSOSolver
from .factory import calculate_filler, register_solver, list_algorithms
from .evaluator import (
    FitnessMetrics,
    GeometryFitnessEvaluator,
    RasterFitnessEvaluator,
    FootprintKernelCache,
    CandidateCache,
)

__all__ = [
    # 核心
    "AlgorithmBase",
    "FitnessFunction",
    "Solution",
    "OptimizationResult",
    # 算法
    "GreedySolver",
    "PSOSolver",
    "AdaptivePSOSolver",
    # 工厂
    "calculate_filler",
    "register_solver",
    "list_algorithms",
    # 评价器
    "FitnessMetrics",
    "GeometryFitnessEvaluator",
    "RasterFitnessEvaluator",
    "FootprintKernelCache",
    "CandidateCache",
]
