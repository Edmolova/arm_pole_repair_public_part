"""
algorithms.factory - 算法工厂与统一接口
========================================

提供统一的算法调用接口，支持多算法切换

主要功能：
- calculate_filler: 统一入口函数
- register_solver: 注册新算法
- list_algorithms: 列出可用算法

使用方式：
    from min_circle_pit.algorithms import calculate_filler

    # 贪心算法（默认）
    result = calculate_filler(region, config)

    # 指定算法
    result = calculate_filler(region, config, algorithm="greedy")
    result = calculate_filler(region, config, algorithm="pso")
    result = calculate_filler(region, config, algorithm="dwpp")

    # 固定随机种子
    result = calculate_filler(region, config, algorithm="pso", seed=42)

注意：
- DWPP（热启动自适应增量 PSO）支持 "dwpp" / "adaptive_pso" 两个别名
"""

from typing import Optional, Dict, Type
import time

from ..polygon_builder import Region
from ..filler_calculator import FillerConfig, FillingResult, FillingStep
from ..logger import get_logger, AlgorithmLogger
from .base import AlgorithmBase, FitnessFunction, OptimizationResult, Solution
from .evaluator import GeometryFitnessEvaluator

# 获取模块logger
logger = get_logger(__name__)

# 算法注册表
_ALGORITHM_REGISTRY: Dict[str, Type[AlgorithmBase]] = {}


def register_solver(name: str, solver_class: Type[AlgorithmBase]) -> None:
    """
    注册算法求解器

    参数
    ----
    name : str
        算法名称（不区分大小写）
    solver_class : Type[AlgorithmBase]
        算法类（必须继承 AlgorithmBase）
    """
    _ALGORITHM_REGISTRY[name.lower()] = solver_class
    logger.debug(f"注册算法: {name} -> {solver_class.__name__}")


def list_algorithms() -> list:
    """
    列出所有已注册的算法

    返回
    ----
    list: 算法名称列表
    """
    return list(_ALGORITHM_REGISTRY.keys())


def _get_default_algorithm() -> str:
    """获取默认算法名称"""
    return "pso"


def calculate_filler(
    region: Region,
    config: Optional[FillerConfig] = None,
    algorithm: str = "pso",
    seed: Optional[int] = None,
    show_progress: bool = False,
    output_dir: Optional[str] = None
) -> FillingResult:
    """
    填料计算统一入口函数

    参数
    ----
    region : Region
        坑槽区域数据
    config : FillerConfig, optional
        放料配置参数
    algorithm : str, optional
        算法名称，可选值：
        - "greedy": 贪心算法
        - "pso": 粒子群优化算法（默认）
        - "dwpp": 热启动自适应增量 PSO（也支持 "adaptive_pso" 别名）
    seed : int, optional
        随机种子，用于复现结果
    show_progress : bool, optional
        是否显示进度条（默认False）
    output_dir : str, optional
        结果输出目录（保存迭代中间结果）

    返回
    ----
    FillingResult
        填料计算结果

    使用说明
    --------
    1. 精确控制放料点数：
       config = FillerConfig(n_points=5)
       result = calculate_filler(region, config)

    2. 自动模式（根据残余率停止）：
       config = FillerConfig(n_points=0, min_residual_ratio=0.05)
       result = calculate_filler(region, config)

    3. 指定算法：
       result = calculate_filler(region, config, algorithm="pso", seed=42)

    4. 显示进度条：
       result = calculate_filler(region, config, show_progress=True)

    5. 保存中间结果：
       result = calculate_filler(region, config, output_dir="./output/pothole_001")
    """
    if config is None:
        config = FillerConfig()

    # 获取算法类
    algo_name = algorithm.lower()

    if algo_name not in _ALGORITHM_REGISTRY:
        available = ", ".join(list_algorithms())
        raise ValueError(
            f"未知算法: '{algorithm}'. 可用算法: {available}"
        )

    solver_class = _ALGORITHM_REGISTRY[algo_name]

    # 获取实际的 filler_config
    filler_cfg = config.filler_config if hasattr(config, 'filler_config') else config

    # 创建算法日志记录器
    algo_logger = AlgorithmLogger(algo_name, {
        "footprint_radius": filler_cfg.footprint_radius,
        "n_points": filler_cfg.n_points,
        "seed": seed,
        "output_dir": output_dir
    })

    logger.info(f"开始执行算法: {algo_name.upper()}, 放料半径={filler_cfg.footprint_radius}, 点数={filler_cfg.n_points}")

    start_time = time.time()

    try:
        # 创建求解器并执行
        solver = solver_class(region, filler_cfg, seed=seed, output_dir=output_dir)
        opt_result = solver.optimize(show_progress=show_progress)

        elapsed = time.time() - start_time

        # ===== 最终精确评价（使用统一的 GeometryFitnessEvaluator） =====
        evaluator = GeometryFitnessEvaluator(region, filler_cfg)
        positions = opt_result.solution.positions
        _, final_metrics = evaluator.evaluate(positions, return_details=True)

        # 记录成功（使用精确评价结果）
        logger.info(
            f"算法执行完成: {algo_name.upper()} | "
            f"覆盖率={final_metrics.unique_coverage_ratio:.2%} | "
            f"越界率={final_metrics.overflow_ratio:.2%} | "
            f"重叠率={final_metrics.overlap_ratio:.2%} | "
            f"点数={len(positions)} | "
            f"评估次数={opt_result.n_evaluations} | "
            f"耗时={elapsed:.3f}s"
        )

        # 转换为 FillingResult
        return solver.to_filling_result(opt_result)

    except Exception as e:
        elapsed = time.time() - start_time
        logger.error(f"算法执行失败: {algo_name.upper()}, 错误: {str(e)}, 耗时: {elapsed:.3f}s")
        raise


# 延迟导入并注册内置算法
def _register_builtin_algorithms():
    """注册内置算法"""
    from .greedy import GreedySolver
    from .pso import PSOSolver
    from .adaptive_pso import AdaptivePSOSolver

    register_solver("greedy", GreedySolver)
    register_solver("pso", PSOSolver)
    # DWPP：热启动自适应增量 PSO，支持 "dwpp" / "adaptive_pso" 两个别名
    register_solver("dwpp", AdaptivePSOSolver)
    register_solver("adaptive_pso", AdaptivePSOSolver)


# 模块加载时自动注册
_register_builtin_algorithms()
