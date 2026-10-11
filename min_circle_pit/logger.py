"""
min_circle_pit.logger

日志配置模块

提供统一的日志记录功能，用于跟踪算法执行、调试和生产监控

使用方式：
    from min_circle_pit.logger import get_logger, setup_logging

    # 获取logger
    logger = get_logger(__name__)

    # 或设置全局日志
    setup_logging(level="INFO", log_file="output/app.log")

    # 使用
    logger.info("算法开始执行")
    logger.debug(f"覆盖率: {coverage}")
"""

import logging
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime


# 默认日志格式
DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# 全局日志配置
_loggers = {}
_configured = False
_log_file: Optional[str] = None
_log_level = logging.INFO


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    log_format: Optional[str] = None,
    date_format: Optional[str] = None,
    force_flush: bool = True
) -> None:
    """
    设置全局日志配置

    参数
    ----
    level : str
        日志级别，可选值：DEBUG, INFO, WARNING, ERROR, CRITICAL
    log_file : str, optional
        日志文件路径。如果为 None，则只输出到控制台
    log_format : str, optional
        日志格式
    date_format : str, optional
        日期格式
    force_flush : bool
        是否强制刷新（流式写入），默认True
    """
    global _configured, _log_file, _log_level, _force_flush

    # 转换级别字符串
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    _log_level = numeric_level
    _log_file = log_file

    # 格式化
    fmt = log_format or DEFAULT_FORMAT
    date_fmt = date_format or DEFAULT_DATE_FORMAT
    formatter = logging.Formatter(fmt, date_fmt)

    # 根logger配置
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    # 清除现有handlers
    root_logger.handlers.clear()

    # 控制台handler（带缓冲刷新）
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    if force_flush:
        console_handler.flush = sys.stdout.flush
    root_logger.addHandler(console_handler)

    # 文件handler（无缓冲写入）
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        # 使用自定义无缓冲Handler
        class UnbufferedFileHandler(logging.FileHandler):
            def __init__(self, filename, mode='a', encoding='utf-8'):
                super().__init__(filename, mode, encoding)
            def emit(self, record):
                super().emit(record)
                self.flush()

        file_handler = UnbufferedFileHandler(log_file)
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """
    获取logger实例

    参数
    ----
    name : str
        logger名称，通常使用 __name__

    返回
    ----
    logging.Logger
        logger实例
    """
    global _configured

    # 如果未配置，自动配置
    if not _configured:
        setup_logging(level="INFO")

    return logging.getLogger(name)


def get_algorithm_logger(algorithm: str) -> logging.Logger:
    """
    获取算法专用logger

    参数
    ----
    algorithm : str
        算法名称

    返回
    ----
    logging.Logger
        算法logger实例
    """
    return get_logger(f"min_circle_pit.algorithms.{algorithm.lower()}")


class AlgorithmLogger:
    """
    算法执行日志记录器

    提供结构化的算法执行记录
    """

    def __init__(self, algorithm: str, config: dict = None):
        """
        初始化算法日志记录器

        参数
        ----
        algorithm : str
            算法名称
        config : dict, optional
            算法配置参数
        """
        self.algorithm = algorithm
        self.logger = get_algorithm_logger(algorithm)
        self.config = config or {}

    def start(self, n_points: int = 0, n_iterations: int = 0) -> None:
        """
        记录算法开始

        参数
        ----
        n_points : int
            放料点数量
        n_iterations : int
            最大迭代次数
        """
        self.logger.info("=" * 60)
        self.logger.info(f"算法开始: {self.algorithm.upper()}")
        self.logger.info("-" * 60)
        self.logger.info(f"  放料点数: {'自动' if n_points == 0 else n_points}")
        self.logger.info(f"  最大迭代: {n_iterations}")
        for key, value in self.config.items():
            self.logger.info(f"  {key}: {value}")
        self.logger.info("-" * 60)

    def iteration(
        self,
        iteration: int,
        coverage: float,
        residual: float,
        n_points: int,
        **kwargs
    ) -> None:
        """
        记录单次迭代

        参数
        ----
        iteration : int
            当前迭代
        coverage : float
            当前覆盖率
        residual : float
            当前残余率
        n_points : int
            当前点数
        **kwargs : dict
            其他信息
        """
        self.logger.info(
            f"  [{iteration:3d}] 点数: {n_points:2d} | "
            f"覆盖: {coverage:.2%} | 残余: {residual:.2%} | "
            + " | ".join(f"{k}={v}" for k, v in kwargs.items())
        )

    def step(
        self,
        step: int,
        x: float,
        y: float,
        new_coverage: float,
        total_coverage: float
    ) -> None:
        """
        记录单步放料

        参数
        ----
        step : int
            步骤编号
        x, y : float
            放料点坐标
        new_coverage : float
            本步新增覆盖
        total_coverage : float
            累计覆盖率
        """
        self.logger.debug(
            f"    Step {step:2d}: ({x:.2f}, {y:.2f}) | "
            f"新增: {new_coverage:.4f} | 累计: {total_coverage:.2%}"
        )

    def finish(
        self,
        success: bool,
        coverage: float,
        overflow: float,
        n_points: int,
        elapsed_time: float,
        message: str = ""
    ) -> None:
        """
        记录算法结束

        参数
        ----
        success : bool
            是否成功
        coverage : float
            最终覆盖率
        overflow : float
            最终越界率
        n_points : int
            实际放料点数
        elapsed_time : float
            耗时（秒）
        message : str, optional
            额外消息
        """
        status = "成功" if success else "失败"
        self.logger.info("-" * 60)
        self.logger.info(f"算法结束: {self.algorithm.upper()} | {status}")
        self.logger.info(
            f"  覆盖率: {coverage:.2%} | 越界率: {overflow:.2%} | "
            f"点数: {n_points} | 耗时: {elapsed_time:.3f}s"
        )
        if message:
            self.logger.info(f"  消息: {message}")
        self.logger.info("=" * 60)

    def error(self, error_msg: str, exc_info: bool = True) -> None:
        """
        记录错误

        参数
        ----
        error_msg : str
            错误消息
        exc_info : bool
            是否包含异常堆栈
        """
        self.logger.error(f"算法错误 [{self.algorithm}]: {error_msg}", exc_info=exc_info)

    def warning(self, warning_msg: str) -> None:
        """
        记录警告

        参数
        ----
        warning_msg : str
            警告消息
        """
        self.logger.warning(f"算法警告 [{self.algorithm}]: {warning_msg}")

    def debug(self, debug_msg: str) -> None:
        """
        记录调试信息

        参数
        ----
        debug_msg : str
            调试消息
        """
        self.logger.debug(f"[{self.algorithm}] {debug_msg}")


class ProgressLogger:
    """
    进度日志记录器

    用于记录批量处理进度
    """

    def __init__(self, name: str = "Batch"):
        """
        初始化进度日志记录器

        参数
        ----
        name : str
            任务名称
        """
        self.name = name
        self.logger = get_logger(f"min_circle_pit.progress.{name.lower()}")
        self.start_time = None
        self.total = 0
        self.current = 0

    def start(self, total: int, description: str = "") -> None:
        """
        记录任务开始

        参数
        ----
        total : int
            总任务数
        description : str
            任务描述
        """
        self.start_time = datetime.now()
        self.total = total
        self.current = 0

        elapsed = self.start_time.strftime("%Y-%m-%d %H:%M:%S")
        self.logger.info(f"{'=' * 60}")
        self.logger.info(f"{self.name} 开始 | 时间: {elapsed}")
        self.logger.info(f"  总数: {total}")
        if description:
            self.logger.info(f"  描述: {description}")
        self.logger.info(f"{'=' * 60}")

    def progress(self, current: int, success: int = 0, failed: int = 0, **kwargs) -> None:
        """
        记录进度

        参数
        ----
        current : int
            当前进度
        success : int
            成功数
        failed : int
            失败数
        **kwargs : dict
            其他信息
        """
        self.current = current
        pct = current / self.total * 100 if self.total > 0 else 0

        info = f"  [{current:4d}/{self.total:4d}] ({pct:5.1f}%)"
        info += f" | 成功: {success:3d} | 失败: {failed:3d}"

        for k, v in kwargs.items():
            info += f" | {k}: {v}"

        self.logger.info(info)

    def finish(self, success_count: int, failed_count: int, message: str = "") -> None:
        """
        记录任务结束

        参数
        ----
        success_count : int
            成功数
        failed_count : int
            失败数
        message : str, optional
            额外消息
        """
        end_time = datetime.now()
        elapsed = (end_time - self.start_time).total_seconds() if self.start_time else 0

        self.logger.info(f"{'=' * 60}")
        self.logger.info(f"{self.name} 结束")
        self.logger.info(f"  成功: {success_count} | 失败: {failed_count} | 总耗时: {elapsed:.2f}s")
        if message:
            self.logger.info(f"  消息: {message}")
        self.logger.info(f"{'=' * 60}")

    def error(self, item: str, error_msg: str) -> None:
        """
        记录错误项

        参数
        ----
        item : str
            项标识
        error_msg : str
            错误消息
        """
        self.logger.error(f"  [{item}] 错误: {error_msg}")


# 便捷函数
def log_algorithm_start(algorithm: str, **config) -> AlgorithmLogger:
    """创建算法日志记录器并记录开始"""
    logger = AlgorithmLogger(algorithm, config)
    logger.start(**config)
    return logger


def log_algorithm_finish(
    logger: AlgorithmLogger,
    success: bool = True,
    coverage: float = 0.0,
    overflow: float = 0.0,
    n_points: int = 0,
    elapsed_time: float = 0.0,
    message: str = ""
) -> None:
    """记录算法结束"""
    logger.finish(success, coverage, overflow, n_points, elapsed_time, message)
