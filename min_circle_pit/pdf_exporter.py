"""
min_circle_pit.pdf_exporter

PDF 可视化导出模块
支持专业论文级绘图，Times New Roman 字体
"""

import numpy as np

# 设置非 GUI 后端（必须在导入 pyplot 之前设置，避免多线程 segfault）
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle as MplCircle, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
from typing import Optional, Tuple

from .polygon_builder import Region
from .filler_calculator import FillingResult, FillingStep


# 设置 Times New Roman 为默认字体（论文标准）
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.dpi'] = 300


def export_pdf(
    result: FillingResult,
    region: Region,
    output_path: str,
    show_depth: bool = False,
    depth_cmap: str = 'gray',
    hull_color: str = '#2E7D32',      # 深绿色
    circle_color: str = '#D32F2F',      # 红色
    inner_color: str = '#F57C00',      # 橙色
    overlap_color: str = '#1976D2',    # 蓝色（显示重叠）
    alpha: float = 0.4,
    dpi: int = 300,
    format: str = 'pdf'
) -> None:
    # 重置 rcParams 到默认状态，然后应用 Times New Roman
    plt.rcdefaults()
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman'],
        'font.size': 10,
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'figure.dpi': 300,
    })
    """
    导出 PDF 可视化结果（论文级质量）

    参数
    ----
    result : FillingResult
        填料计算结果
    region : Region
        区域数据
    output_path : str
        PDF 输出路径
    show_depth : bool
        是否叠加显示深度图
    depth_cmap : str
        深度图颜色映射
    hull_color : str
        外轮廓颜色
    circle_color : str
        放料圆颜色
    inner_color : str
        内轮廓颜色
    overlap_color : str
        重叠区域颜色
    alpha : float
        放料圆透明度
    dpi : int
        图像分辨率
    format : str
        输出格式 ('pdf', 'png', 'svg')
    """
    fig, ax = plt.subplots(figsize=(8, 8), dpi=dpi)

    # 设置背景色
    ax.set_facecolor('white')

    # 叠加深度图（如果可用）
    if show_depth and region.depth_weights is not None:
        _plot_depth_map(ax, region)

    # 绘制外轮廓
    outer = region.outer
    outer_closed = np.vstack([outer, outer[0]])  # 闭合
    ax.plot(outer_closed[:, 0], outer_closed[:, 1],
            color=hull_color, linewidth=2.5, label='Pothole Boundary')

    # 绘制内轮廓（如果有）
    if region.is_ring and len(region.inners) > 0:
        for inner in region.inners:
            inner_closed = np.vstack([inner, inner[0]])
            ax.plot(inner_closed[:, 0], inner_closed[:, 1],
                    color=inner_color, linewidth=2, linestyle='--', label='Inner Boundary')

    # 绘制放料圆覆盖区域
    if result.steps:
        # 绘制填充圆
        for i, step in enumerate(result.steps):
            circle_patch = MplCircle(
                (step.cx, step.cy),
                step.footprint_radius,
                color=circle_color,
                fill=True,
                alpha=alpha,
                linewidth=1.5,
                edgecolor='darkred'
            )
            ax.add_patch(circle_patch)

        # 绘制圆边框（更深色）
        for i, step in enumerate(result.steps):
            circle_outline = MplCircle(
                (step.cx, step.cy),
                step.footprint_radius,
                color=circle_color,
                fill=False,
                linewidth=1,
                edgecolor='darkred',
                alpha=0.8
            )
            ax.add_patch(circle_outline)

        # 绘制圆心
        cx_coords = [step.cx for step in result.steps]
        cy_coords = [step.cy for step in result.steps]
        ax.scatter(cx_coords, cy_coords, c='white', s=30, zorder=5,
                   edgecolors='black', linewidths=1)

        # 标注序号
        for i, step in enumerate(result.steps):
            ax.annotate(f'{i+1}', (step.cx, step.cy),
                       xytext=(3, 3), textcoords="offset points",
                       fontsize=8, fontweight='bold', color='black',
                       bbox=dict(boxstyle='circle,pad=0.2', facecolor='yellow', alpha=0.7))

    # 设置图形属性
    ax.set_aspect("equal")
    ax.set_xlabel("X (mm)", fontweight='normal')
    ax.set_ylabel("Y (mm)", fontweight='normal')

    # 获取边界用于设置视图
    bounds = region.polygon.bounds
    padding = 10  # 10mm 边距
    ax.set_xlim(bounds[0] - padding, bounds[2] + padding)
    ax.set_ylim(bounds[1] - padding, bounds[3] + padding)

    # 统计信息
    n_steps = len(result.steps)
    stats_text = (
        f'n = {n_steps}\n'
        f'Coverage = {result.total_coverage_ratio:.1%}\n'
        f'Overflow = {result.total_overflow_ratio:.1%}\n'
        f'Overlap = {result.total_overlap_ratio:.1%}'
    )

    # 在右下角添加统计信息框（使用 Times New Roman 字体）
    ax.text(0.98, 0.02, stats_text, transform=ax.transAxes,
             fontsize=9, verticalalignment='bottom', horizontalalignment='right',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='wheat', alpha=0.8),
             family='serif')

    # 去除边框，只保留坐标轴
    ax.spines['top'].set_visible(True)
    ax.spines['right'].set_visible(True)
    ax.spines['bottom'].set_visible(True)
    ax.spines['left'].set_visible(True)
    ax.grid(True, alpha=0.3, linestyle='--')

    # 保存
    plt.tight_layout()
    plt.savefig(output_path, format=format, bbox_inches='tight', dpi=dpi)
    plt.close()


def _plot_depth_map(ax, region: Region) -> None:
    """绘制深度图作为背景（坐标对齐到 polygon）"""
    if region.depth_weights is None or region.mask is None:
        return

    depth = region.depth_weights
    resolution = getattr(region, 'resolution', 1.0)

    # 获取坑槽边界（物理坐标）
    bounds = region.polygon.bounds  # (minx, miny, maxx, maxy)

    # mask 形状
    depth_h, depth_w = depth.shape

    # 计算 mask 对应的物理坐标范围
    # 假设 mask 左下角 (0,0) 对应物理坐标原点
    mask_extent = [
        0, depth_w * resolution,
        0, depth_h * resolution
    ]

    # 裁剪深度图，只保留 polygon 范围内的数据
    # 计算 polygon 在 mask 像素坐标中的范围
    pixel_minx = int(bounds[0] / resolution)
    pixel_miny = int(bounds[1] / resolution)
    pixel_maxx = int(bounds[2] / resolution)
    pixel_maxy = int(bounds[3] / resolution)

    # 确保在范围内
    pixel_minx = max(0, pixel_minx)
    pixel_miny = max(0, pixel_miny)
    pixel_maxx = min(depth_w, pixel_maxx)
    pixel_maxy = min(depth_h, pixel_maxy)

    # 裁剪深度图
    depth_cropped = depth[pixel_miny:pixel_maxy, pixel_minx:pixel_maxx]

    if depth_cropped.size == 0:
        return

    # 计算裁剪区域的物理坐标范围
    crop_extent = [
        pixel_minx * resolution,
        pixel_maxx * resolution,
        pixel_miny * resolution,
        pixel_maxy * resolution
    ]

    # 归一化深度
    depth_norm = (depth_cropped - depth_cropped.min()) / (depth_cropped.max() - depth_cropped.min() + 1e-8)

    ax.imshow(depth_norm, cmap='gray', extent=crop_extent,
              origin='lower', alpha=0.4, zorder=0)


def export_multi_algorithm_pdf(
    results: dict,
    region: Region,
    output_path: str,
    algorithm_names: dict = None,
    dpi: int = 300
) -> None:
    # 重置 rcParams 到默认状态，然后应用 Times New Roman
    plt.rcdefaults()
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman'],
        'font.size': 10,
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'figure.dpi': 300,
    })
    """
    导出多算法对比图（论文级质量）

    参数
    ----
    results : dict
        算法名称 -> FillingResult 的字典
    region : Region
        区域数据
    output_path : str
        PDF 输出路径
    algorithm_names : dict
        算法显示名称映射
    dpi : int
        图像分辨率
    """
    if algorithm_names is None:
        algorithm_names = {}

    n_algorithms = len(results)
    fig, axes = plt.subplots(2, (n_algorithms + 1) // 2, figsize=(4 * ((n_algorithms + 1) // 2), 8))
    axes = axes.flatten()

    # 统一边界
    bounds = region.polygon.bounds
    padding = 10

    for idx, (algo_name, result) in enumerate(results.items()):
        ax = axes[idx]
        ax.set_facecolor('white')

        # 绘制外轮廓
        outer = region.outer
        outer_closed = np.vstack([outer, outer[0]])
        ax.plot(outer_closed[:, 0], outer_closed[:, 1],
                color='#2E7D32', linewidth=2, label='Boundary')

        # 绘制内轮廓
        if region.is_ring and len(region.inners) > 0:
            for inner in region.inners:
                inner_closed = np.vstack([inner, inner[0]])
                ax.plot(inner_closed[:, 0], inner_closed[:, 1],
                        color='#F57C00', linewidth=1.5, linestyle='--')

        # 绘制放料圆
        if result.steps:
            for i, step in enumerate(result.steps):
                circle = MplCircle(
                    (step.cx, step.cy),
                    step.footprint_radius,
                    color='#D32F2F',
                    fill=True,
                    alpha=0.4,
                    linewidth=1,
                    edgecolor='darkred'
                )
                ax.add_patch(circle)

            # 圆心
            cx_coords = [step.cx for step in result.steps]
            cy_coords = [step.cy for step in result.steps]
            ax.scatter(cx_coords, cy_coords, c='white', s=20, zorder=5,
                       edgecolors='black', linewidths=0.5)

        # 设置坐标轴
        ax.set_aspect("equal")
        ax.set_xlim(bounds[0] - padding, bounds[2] + padding)
        ax.set_ylim(bounds[1] - padding, bounds[3] + padding)
        ax.grid(True, alpha=0.3, linestyle='--')

        # 标题和统计
        display_name = algorithm_names.get(algo_name, algo_name.upper())
        ax.set_title(f'{display_name}\n'
                    f'Coverage: {result.total_coverage_ratio:.1%} | '
                    f'Overflow: {result.total_overflow_ratio:.1%}',
                    fontsize=10, fontweight='bold')

        ax.set_xlabel('X (mm)', fontsize=8)
        ax.set_ylabel('Y (mm)', fontsize=8)

        ax.tick_params(labelsize=7)

    # 隐藏多余的子图
    for idx in range(len(results), len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, format='pdf', bbox_inches='tight', dpi=dpi)
    plt.close()


def export_result_txt(result: FillingResult, output_path: str) -> None:
    """
    导出结果到文本文件

    参数
    ----
    result : FillingResult
        填料计算结果
    output_path : str
        输出路径
    """
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"# Pothole Filling Result\n")
        f.write(f"# Algorithm: Dynamic Greedy Coverage\n")
        f.write(f"# Points: {len(result.steps)}\n")
        f.write(f"# Coverage: {result.total_coverage_ratio:.6f}\n")
        f.write(f"# Overflow: {result.total_overflow_ratio:.6f}\n")
        f.write(f"# Overlap: {result.total_overlap_ratio:.6f}\n")
        f.write(f"# Residual: {result.residual_ratio:.6f}\n")
        f.write(f"# Iterations: {result.n_iterations}\n")
        f.write(f"# Converged: {result.converged}\n")
        f.write(f"\n")

        for i, step in enumerate(result.steps):
            f.write(f"# Point {i+1}\n")
            f.write(f"cx_{i+1} = {step.cx:.6f}\n")
            f.write(f"cy_{i+1} = {step.cy:.6f}\n")
            f.write(f"radius_{i+1} = {step.footprint_radius:.6f}\n")
            f.write(f"covered_area_{i+1} = {step.covered_area:.6f}\n")

        f.write(f"\n")
        f.write(f"# JSON Format\n")
        f.write(f"{{\n")
        f.write(f'  "n_steps": {len(result.steps)},\n')
        f.write(f'  "coverage_ratio": {result.total_coverage_ratio},\n')
        f.write(f'  "overflow_ratio": {result.total_overflow_ratio},\n')
        f.write(f'  "overlap_ratio": {result.total_overlap_ratio},\n')
        f.write(f'  "residual_ratio": {result.residual_ratio},\n')
        f.write(f'  "converged": {str(result.converged).lower()},\n')
        f.write(f'  "steps": [\n')
        for i, step in enumerate(result.steps):
            comma = "," if i < len(result.steps) - 1 else ""
            f.write(f'    {{"cx": {step.cx}, "cy": {step.cy}, "radius": {step.footprint_radius}}}'
                   f'{comma}\n')
        f.write(f'  ]\n')
        f.write(f"}}\n")


def export_json(result: FillingResult, output_path: str) -> None:
    """
    导出结果到 JSON 文件

    参数
    ----
    result : FillingResult
        填料计算结果
    output_path : str
        输出路径
    """
    import json

    data = {
        "solver_type": "greedy_dynamic",
        "n_steps": len(result.steps),
        "coverage_ratio": result.total_coverage_ratio,
        "overflow_ratio": result.total_overflow_ratio,
        "overlap_ratio": result.total_overlap_ratio,
        "residual_ratio": result.residual_ratio,
        "n_iterations": result.n_iterations,
        "converged": result.converged,
        "steps": [
            {
                "cx": step.cx,
                "cy": step.cy,
                "radius": step.footprint_radius,
                "covered_area": step.covered_area
            }
            for step in result.steps
        ]
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
