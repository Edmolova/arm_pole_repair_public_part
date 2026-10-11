"""
min_circle_pit

坑槽填料计算工具 - 动态贪心覆盖算法

算法：动态贪心覆盖
- 放料 footprint 半径由设备/材料参数决定（固定值）
- 每轮动态选择能覆盖最多残余区域的放料点
- 允许少量越界（溢料到非坑槽区域）
- 跟踪残余区域，迭代直到残余率低于阈值
- 支持深度图加权：优先填充坑槽最深的区域

主要接口:
- read_contour: 读取轮廓（二值图像），支持深度图
- read_depth_map: 读取深度图
- build_region: 构建多边形区域
- calculate_filler: 计算填料方案（动态贪心）
- load_config: 从 YAML 文件加载配置
- get_default_config: 获取默认配置
- export_pdf/export_result_txt/export_json: 导出结果

配置文件格式见: config/config.yaml

控制参数说明:
- footprint_radius: 放料范围半径（设备参数，固定值）
- n_points: 放料点个数（0表示自动）
- min_residual_ratio: 残余率阈值（达到此阈值时停止）
- max_iterations: 最大迭代次数上限
- grid_resolution: 网格搜索精度
- center_preference: 中心偏好权重 [0, 1]
- depth_weight_factor: 深度权重因子 [0, 3]
- allow_overflow: 是否允许越界
- overflow_tolerance: 越界容忍度
"""

from .contour_reader import read_contour, read_depth_map, ContourData, PotholeData, MultiPotholeResult
from .polygon_builder import build_region, Region
from .filler_calculator import (
    FillingResult,
    FillingStep,
    FillerConfig
)
from .algorithms import calculate_filler
from .config_loader import (
    load_config,
    get_default_config,
    validate_config,
    print_config_info,
    UnifiedConfig,
    AlgorithmConfig,
    print_unified_config_info
)
from .pdf_exporter import (
    export_pdf,
    export_result_txt,
    export_json
)
from .logger import (
    setup_logging,
    get_logger,
    get_algorithm_logger,
    AlgorithmLogger,
    ProgressLogger
)

__all__ = [
    # 核心功能
    "read_contour",
    "read_depth_map",
    "build_region",
    "calculate_filler",
    # 数据结构
    "ContourData",
    "PotholeData",
    "MultiPotholeResult",
    "Region",
    "FillingResult",
    "FillingStep",
    "FillerConfig",
    # 配置管理
    "load_config",
    "get_default_config",
    "validate_config",
    "print_config_info",
    "UnifiedConfig",
    "AlgorithmConfig",
    "print_unified_config_info",
    # 日志
    "setup_logging",
    "get_logger",
    "get_algorithm_logger",
    "AlgorithmLogger",
    "ProgressLogger",
    # 导出功能
    "export_pdf",
    "export_result_txt",
    "export_json",
]

__version__ = "0.9.0"
