"""
min_circle_pit.config_loader

配置加载模块

功能：
- 从 YAML 配置文件加载参数
- 转换为统一配置对象
- 支持所有算法参数
- 提供默认配置和配置验证

使用方法：
    from min_circle_pit import load_config, FillerConfig

    # 从文件加载（通用配置 + 算法配置）
    config = load_config("config/config.yaml")

    # 使用默认配置
    config = get_default_config()

    # 直接创建 FillerConfig
    config = FillerConfig(
        footprint_radius=20.0,
        min_residual_ratio=0.1,
        ...
    )
"""

import os
import yaml
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass, field

from .filler_calculator import FillerConfig


# 默认配置文件路径
DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config" / "config.yaml"


@dataclass
class AlgorithmConfig:
    """
    算法特定配置

    包含所有算法的参数，可根据选择的算法访问对应参数
    """
    # 贪心算法参数
    greedy_local_refinement_rounds: int = 2
    greedy_min_exclusive_ratio: float = 0.2

    # PSO 参数
    pso_n_particles: int = 30
    pso_max_iter: int = 100
    pso_w: float = 0.7
    pso_c1: float = 1.5
    pso_c2: float = 1.5
    pso_v_max: float = 5.0

    # 自适应增量 PSO (DWPP) 参数
    adaptive_min_points: int = 1
    adaptive_max_points: int = 40
    adaptive_budget_base: int = 30
    adaptive_budget_max: int = 80
    adaptive_stagnation_tol: float = 0.005
    adaptive_stagnation_budget: int = 15
    adaptive_rollback: bool = True

    # GA 参数
    ga_pop_size: int = 50
    ga_n_generations: int = 100
    ga_crossover_rate: float = 0.8
    ga_mutation_rate: float = 0.1
    ga_elite_ratio: float = 0.1
    ga_tournament_size: int = 3

    # ACO 参数
    aco_n_ants: int = 30
    aco_n_iterations: int = 100
    aco_alpha: float = 1.0
    aco_beta: float = 2.0
    aco_rho: float = 0.5
    aco_Q: float = 1.0

    # BCO 参数
    bco_n_bees: int = 40
    bco_n_scout_bees: int = 10
    bco_n_iterations: int = 100
    bco_n_elite: int = 5
    bco_max_trials: int = 10
    bco_neighborhood_radius: float = 5.0


@dataclass
class UnifiedConfig:
    """
    统一配置对象

    包含：
    - filler_config: FillerConfig（通用放料参数）
    - algo_config: AlgorithmConfig（算法特定参数）
    - algorithm: str（默认算法）
    - seed: int（随机种子）
    """
    filler_config: FillerConfig = field(default_factory=FillerConfig)
    algo_config: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    algorithm: str = "greedy"
    seed: Optional[int] = 42


def load_config(config_path: Optional[str] = None) -> UnifiedConfig:
    """
    从 YAML 文件加载完整配置

    参数
    ----
    config_path : str, optional
        配置文件路径。如果为 None，使用默认路径。

    返回
    ----
    UnifiedConfig
        统一配置对象

    示例
    ----
    >>> config = load_config("config/config.yaml")
    >>> result = calculate_filler(region, config.filler_config, algorithm=config.algorithm)
    """
    if config_path is None:
        config_path = DEFAULT_CONFIG_PATH
    else:
        config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)

    return _parse_config(data)


def _parse_config(data: Dict[str, Any]) -> UnifiedConfig:
    """
    解析配置字典，转换为 UnifiedConfig

    参数
    ----
    data : Dict[str, Any]
        配置字典，来自 YAML 解析

    返回
    ----
    UnifiedConfig
        统一配置对象
    """
    # 提取各部分配置
    filler = data.get('filler', {})
    points = data.get('points', {})
    stop = data.get('stop', {})
    search = data.get('search', {})
    strategy = data.get('strategy', {})
    overflow = data.get('overflow', {})

    # 通用放料配置
    filler_config = FillerConfig(
        footprint_radius=filler.get('footprint_radius', 15.0),
        min_footprint_radius=filler.get('min_footprint_radius', 5.0),
        max_footprint_radius=filler.get('max_footprint_radius', 50.0),
        n_points=points.get('n_points', 0),
        max_iterations=points.get('max_iterations', 20),
        min_residual_ratio=stop.get('min_residual_ratio', 0.05),
        grid_resolution=search.get('grid_resolution', 2.0),
        center_preference=strategy.get('center_preference', 0.2),
        uniformity_weight=strategy.get('uniformity_weight', 0.99),
        overlap_penalty_weight=strategy.get('overlap_penalty_weight', 0.5),
        allow_overflow=overflow.get('allow_overflow', True),
        overflow_tolerance=overflow.get('overflow_tolerance', 0.1),
    )

    # 贪心算法参数
    greedy_cfg = data.get('greedy', {})

    # PSO 参数
    pso_cfg = data.get('pso', {})

    # 自适应增量 PSO (DWPP) 参数
    adaptive_cfg = data.get('adaptive', {}) or data.get('dwpp', {})

    # GA 参数
    ga_cfg = data.get('ga', {})

    # ACO 参数
    aco_cfg = data.get('aco', {})

    # BCO 参数
    bco_cfg = data.get('bco', {})

    # 算法特定配置
    algo_config = AlgorithmConfig(
        greedy_local_refinement_rounds=greedy_cfg.get('local_refinement_rounds', 2),
        greedy_min_exclusive_ratio=greedy_cfg.get('min_exclusive_ratio', 0.2),
        pso_n_particles=pso_cfg.get('n_particles', 30),
        pso_max_iter=pso_cfg.get('max_iter', 100),
        pso_w=pso_cfg.get('w', 0.7),
        pso_c1=pso_cfg.get('c1', 1.5),
        pso_c2=pso_cfg.get('c2', 1.5),
        pso_v_max=pso_cfg.get('v_max', 5.0),
        adaptive_min_points=adaptive_cfg.get('min_points', 1),
        adaptive_max_points=adaptive_cfg.get('max_points', 40),
        adaptive_budget_base=adaptive_cfg.get('budget_base', 30),
        adaptive_budget_max=adaptive_cfg.get('budget_max', 80),
        adaptive_stagnation_tol=adaptive_cfg.get('stagnation_tol', 0.005),
        adaptive_stagnation_budget=adaptive_cfg.get('stagnation_budget', 15),
        adaptive_rollback=adaptive_cfg.get('rollback', True),
        ga_pop_size=ga_cfg.get('pop_size', 50),
        ga_n_generations=ga_cfg.get('n_generations', 100),
        ga_crossover_rate=ga_cfg.get('crossover_rate', 0.8),
        ga_mutation_rate=ga_cfg.get('mutation_rate', 0.1),
        ga_elite_ratio=ga_cfg.get('elite_ratio', 0.1),
        ga_tournament_size=ga_cfg.get('tournament_size', 3),
        aco_n_ants=aco_cfg.get('n_ants', 30),
        aco_n_iterations=aco_cfg.get('n_iterations', 100),
        aco_alpha=aco_cfg.get('alpha', 1.0),
        aco_beta=aco_cfg.get('beta', 2.0),
        aco_rho=aco_cfg.get('rho', 0.5),
        aco_Q=aco_cfg.get('Q', 1.0),
        bco_n_bees=bco_cfg.get('n_bees', 40),
        bco_n_scout_bees=bco_cfg.get('n_scout_bees', 10),
        bco_n_iterations=bco_cfg.get('n_iterations', 100),
        bco_n_elite=bco_cfg.get('n_elite', 5),
        bco_max_trials=bco_cfg.get('max_trials', 10),
        bco_neighborhood_radius=bco_cfg.get('neighborhood_radius', 5.0),
    )

    # 算法选择
    algo_section = data.get('algorithm', {})
    algorithm = algo_section.get('default', 'greedy')
    seed = algo_section.get('seed')

    return UnifiedConfig(
        filler_config=filler_config,
        algo_config=algo_config,
        algorithm=algorithm,
        seed=seed
    )


def load_filler_config(config_path: Optional[str] = None) -> FillerConfig:
    """
    仅加载通用放料配置（向后兼容）

    参数
    ----
    config_path : str, optional
        配置文件路径

    返回
    ----
    FillerConfig
        放料配置对象
    """
    unified = load_config(config_path)
    return unified.filler_config


def get_default_config() -> UnifiedConfig:
    """
    获取默认统一配置

    返回
    ----
    UnifiedConfig
        默认统一配置
    """
    return UnifiedConfig()


# 为了向后兼容，也导出 FillerConfig 的默认创建函数
def get_default_filler_config() -> FillerConfig:
    """
    获取默认 FillerConfig（向后兼容）

    返回
    ----
    FillerConfig
        默认放料配置
    """
    return FillerConfig()


def validate_config(config: FillerConfig) -> tuple[bool, list[str]]:
    """
    验证配置参数的合法性

    参数
    ----
    config : FillerConfig
        要验证的配置

    返回
    ----
    (is_valid, errors)
        is_valid: 配置是否合法
        errors: 错误信息列表
    """
    errors = []

    # 放料半径检查
    if config.footprint_radius <= 0:
        errors.append(f"footprint_radius 必须 > 0，当前值: {config.footprint_radius}")
    if config.min_footprint_radius <= 0:
        errors.append(f"min_footprint_radius 必须 > 0，当前值: {config.min_footprint_radius}")
    if config.max_footprint_radius <= 0:
        errors.append(f"max_footprint_radius 必须 > 0，当前值: {config.max_footprint_radius}")
    if config.min_footprint_radius > config.max_footprint_radius:
        errors.append(f"min_footprint_radius > max_footprint_radius")

    # 放料数量检查
    if config.n_points < 0:
        errors.append(f"n_points 必须 >= 0，当前值: {config.n_points}")
    if config.max_iterations <= 0:
        errors.append(f"max_iterations 必须 > 0，当前值: {config.max_iterations}")

    # 停止条件检查
    if not 0 <= config.min_residual_ratio <= 1:
        errors.append(f"min_residual_ratio 必须在 [0, 1]，当前值: {config.min_residual_ratio}")

    # 搜索精度检查
    if config.grid_resolution <= 0:
        errors.append(f"grid_resolution 必须 > 0，当前值: {config.grid_resolution}")

    # 分布策略检查
    if not 0 <= config.center_preference <= 1:
        errors.append(f"center_preference 必须在 [0, 1]，当前值: {config.center_preference}")
    if not 0 <= config.uniformity_weight <= 1:
        errors.append(f"uniformity_weight 必须在 [0, 1]，当前值: {config.uniformity_weight}")
    if not 0 <= config.overlap_penalty_weight <= 1:
        errors.append(f"overlap_penalty_weight 必须在 [0, 1]，当前值: {config.overlap_penalty_weight}")

    # 越界控制检查
    if not 0 <= config.overflow_tolerance <= 1:
        errors.append(f"overflow_tolerance 必须在 [0, 1]，当前值: {config.overflow_tolerance}")

    return len(errors) == 0, errors


def print_config_info(config: FillerConfig) -> None:
    """
    打印配置信息（用于调试）

    参数
    ----
    config : FillerConfig
        配置对象
    """
    print("=" * 60)
    print("  放料配置参数")
    print("=" * 60)

    print("\n  【放料参数】")
    print(f"    footprint_radius:     {config.footprint_radius} mm")
    print(f"    min_footprint_radius: {config.min_footprint_radius} mm")
    print(f"    max_footprint_radius: {config.max_footprint_radius} mm")

    print("\n  【放料数量】")
    n_points_str = f"{config.n_points} 个" if config.n_points > 0 else "自动"
    print(f"    n_points:            {n_points_str}")
    print(f"    max_iterations:      {config.max_iterations} (上限)")

    print("\n  【停止条件】")
    print(f"    min_residual_ratio:  {config.min_residual_ratio:.1%}")

    print("\n  【搜索精度】")
    print(f"    grid_resolution:      {config.grid_resolution} mm")

    print("\n  【分布策略】")
    print(f"    center_preference:    {config.center_preference}")
    print(f"    uniformity_weight:     {config.uniformity_weight}")
    print(f"    overlap_penalty:      {config.overlap_penalty_weight}")

    print("\n  【越界控制】")
    print(f"    allow_overflow:       {config.allow_overflow}")
    print(f"    overflow_tolerance:   {config.overflow_tolerance:.1%}")

    print("=" * 60)


def print_unified_config_info(config: UnifiedConfig) -> None:
    """
    打印完整配置信息（用于调试）

    参数
    ----
    config : UnifiedConfig
        统一配置对象
    """
    print("=" * 70)
    print("  完整配置信息")
    print("=" * 70)

    # 通用配置
    print("\n【通用放料配置】")
    print_config_info(config.filler_config)

    # 算法选择
    print("\n【算法选择】")
    print(f"  默认算法: {config.algorithm}")
    print(f"  随机种子: {config.seed}")

    # 算法参数
    algo = config.algo_config
    print("\n【算法特定参数】")

    print("\n  [Greedy]")
    print(f"    local_refinement_rounds: {algo.greedy_local_refinement_rounds}")
    print(f"    min_exclusive_ratio:     {algo.greedy_min_exclusive_ratio}")

    print("\n  [PSO]")
    print(f"    n_particles: {algo.pso_n_particles}")
    print(f"    max_iter:   {algo.pso_max_iter}")
    print(f"    w:          {algo.pso_w}")
    print(f"    c1:         {algo.pso_c1}")
    print(f"    c2:         {algo.pso_c2}")
    print(f"    v_max:      {algo.pso_v_max}")

    print("\n  [Adaptive PSO (DWPP)]")
    print(f"    min_points:       {algo.adaptive_min_points}")
    print(f"    max_points:       {algo.adaptive_max_points}")
    print(f"    budget_base:      {algo.adaptive_budget_base}")
    print(f"    budget_max:       {algo.adaptive_budget_max}")
    print(f"    stagnation_tol:   {algo.adaptive_stagnation_tol}")
    print(f"    stagnation_budget:{algo.adaptive_stagnation_budget}")
    print(f"    rollback:         {algo.adaptive_rollback}")

    print("\n  [GA]")
    print(f"    pop_size:        {algo.ga_pop_size}")
    print(f"    n_generations:  {algo.ga_n_generations}")
    print(f"    crossover_rate:  {algo.ga_crossover_rate}")
    print(f"    mutation_rate:   {algo.ga_mutation_rate}")
    print(f"    elite_ratio:    {algo.ga_elite_ratio}")
    print(f"    tournament_size:{algo.ga_tournament_size}")

    print("\n  [ACO]")
    print(f"    n_ants:      {algo.aco_n_ants}")
    print(f"    n_iterations:{algo.aco_n_iterations}")
    print(f"    alpha:       {algo.aco_alpha}")
    print(f"    beta:        {algo.aco_beta}")
    print(f"    rho:         {algo.aco_rho}")
    print(f"    Q:           {algo.aco_Q}")

    print("\n  [BCO]")
    print(f"    n_bees:             {algo.bco_n_bees}")
    print(f"    n_scout_bees:      {algo.bco_n_scout_bees}")
    print(f"    n_iterations:       {algo.bco_n_iterations}")
    print(f"    n_elite:            {algo.bco_n_elite}")
    print(f"    max_trials:         {algo.bco_max_trials}")
    print(f"    neighborhood_radius: {algo.bco_neighborhood_radius}")

    print("\n" + "=" * 70)
