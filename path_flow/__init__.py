"""
Path Flow - 最优传输流轨迹规划工具包 (Sinkhorn Flow)

本文公开 paper 2 的 ASF (Adaptive Sinkhorn Flow) 核心求解器：
- sinkhornflow.sinkhorn: 基于 Sinkhorn 最优传输 + LQR 的覆盖轨迹生成

依赖: jax, ott-jax, lqrax, tqdm, matplotlib, numpy
"""

__version__ = '0.0.2'
__author__ = 'xw'

from .sinkhornflow import sinkhorn, sinkhorn_div, utraj

__all__ = [
    '__version__',
    '__author__',
    'sinkhorn',
    'sinkhorn_div',
    'utraj',
]
