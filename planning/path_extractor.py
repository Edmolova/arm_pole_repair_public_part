"""
path_extractor.py — 2D 路径提取模块

从分割 mask 提取有序路径点，支持两种方法：
1. Sinkhorn Flow (推荐): 使用 path_flow.sinkhornflow，适合轨迹生成
2. Sinkhorn OT: 标准最优传输排序，适合简单场景

用法:
    # Sinkhorn Flow (用于轨迹生成)
    from planning.path_extractor import extract_path_flow
    path_px = extract_path_flow(mask, num_samples=200, sinkhorn_T=100)

    # Sinkhorn OT (标准最优传输)
    from planning.path_extractor import extract_path
    path_px = extract_path(mask, method="sinkhorn")
"""

import numpy as np
import cv2
from typing import Optional, Tuple


def sinkhorn_ot(
    a: np.ndarray,
    b: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    epsilon: float = 0.01,
    max_iter: int = 100,
) -> np.ndarray:
    """Sinkhorn 最优传输算法

    Args:
        a: 源分布 (n,)
        b: 目标分布 (m,)
        x: 源点 (n, d)
        y: 目标点 (m, d)
        epsilon: 正则化参数
        max_iter: 最大迭代次数

    Returns:
        最优传输矩阵 (n, m)
    """
    n, m = len(a), len(b)
    assert len(x) == n and len(y) == m

    # 计算成本矩阵
    C = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=2)

    # Sinkhorn-Knopp 算法
    K = np.exp(-C / epsilon)

    u = np.ones(n)
    v = np.ones(m)

    for _ in range(max_iter):
        u_prev = u.copy()
        u = a / (K @ v + 1e-10)
        v = b / (K.T @ u + 1e-10)

        # 检查收敛
        if np.allclose(u, u_prev, rtol=1e-6):
            break

    P = np.diag(u) @ K @ np.diag(v)
    return P


def extract_path(
    mask: np.ndarray,
    method: str = "sinkhorn",
    sinkhorn_T: int = 100,
    max_samples: int = 200,
) -> np.ndarray:
    """从分割 mask 提取有序路径点

    Args:
        mask: 二值 mask (H, W), 255=前景
        method: "sinkhorn" 或 "naive"
        sinkhorn_T: Sinkhorn 迭代次数
        max_samples: 最大路径点数（控制轨迹分辨率）

    Returns:
        有序路径点 (N, 2), xy 像素坐标
    """
    ys, xs = np.where(mask == 255)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=float)

    h, w = mask.shape
    pts = np.column_stack([xs / w, ys / h]).astype(np.float32)

    n = len(pts)

    if method == "sinkhorn":
        # 采样以减少计算量
        if n > max_samples:
            indices = np.random.choice(n, max_samples, replace=False)
            pts_sampled = pts[indices]
        else:
            pts_sampled = pts
            indices = np.arange(n)

        n_s = len(pts_sampled)
        a = np.ones(n_s) / n_s
        b = np.ones(n_s) / n_s

        # 运行 Sinkhorn OT
        P = sinkhorn_ot(a, b, pts_sampled, pts_sampled, epsilon=0.01, max_iter=sinkhorn_T)

        # 按 OT 顺序排列
        row_indices = np.arange(n_s)
        col_indices = np.argmax(P, axis=1)
        ordered_sampled = pts_sampled[col_indices]

        # 如果采样了，需要映射回原始索引
        if n > max_samples:
            # 使用采样点的顺序作为原始点的顺序
            ordered = pts_sampled[np.argmax(P, axis=1)]
            # 恢复为原始坐标
            return ordered * np.array([w, h])
        else:
            ordered = pts_sampled[np.argmax(P, axis=1)]
            return ordered * np.array([w, h])

    else:
        # naive 方法：按 y 坐标排序
        order = np.lexsort((xs, ys))
        return np.column_stack([xs[order], ys[order]])


def extract_path_with_filter(
    mask: np.ndarray,
    min_area: int = 100,
    method: str = "sinkhorn",
    sinkhorn_T: int = 100,
    max_samples: int = 200,
) -> np.ndarray:
    """提取路径并过滤噪声

    Args:
        mask: 二值 mask (H, W)
        min_area: 最小连通区域面积
        method: 提取方法
        sinkhorn_T: Sinkhorn 迭代次数
        max_samples: 最大路径点数

    Returns:
        有序路径点 (N, 2)
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    if num_labels <= 1:
        return np.zeros((0, 2), dtype=float)

    valid_labels = [i for i in range(1, num_labels) if stats[i, cv2.CC_STAT_AREA] >= min_area]

    if not valid_labels:
        return np.zeros((0, 2), dtype=float)

    filtered_mask = np.zeros_like(mask)
    for label in valid_labels:
        filtered_mask[labels == label] = 255

    return extract_path(filtered_mask, method=method, sinkhorn_T=sinkhorn_T, max_samples=max_samples)


def _preprocess_mask(mask: np.ndarray) -> np.ndarray:
    """预处理 mask：去噪、提取主连通域、平滑轮廓

    1. 只做开运算去噪点（不做闭运算，保护环形/中空结构）
    2. 提取最大连通域
    3. 轮廓平滑（Douglas-Peucker）

    注意：对于环形区域，不做闭运算填孔，以保留中空结构。

    Args:
        mask: 二值 mask (H, W), 255=前景

    Returns:
        处理后的 mask (H, W)
    """
    # 确保是 uint8
    mask = mask.astype(np.uint8)

    # 1. 只做开运算去噪点（保护环形/中空结构）
    # kernel 大小根据图像分辨率自适应（约为图像宽度的 0.5%）
    h, w = mask.shape
    kernel_size = max(3, int(w * 0.005))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    # 只做开运算去噪点，不做闭运算（保护环形结构）
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # 2. 只保留最大连通域
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        # 找到最大连通域（index 0 是背景）
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = np.zeros_like(mask)
        mask[labels == largest_label] = 255

    # 3. 轮廓平滑（Douglas-Peucker）
    # 注意：对于环形/有孔洞的形状，使用 RETR_TREE 保留拓扑
    # 先检测是否有孔洞
    contours_ext, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours_tree, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    # 如果有内层轮廓（孔洞），说明是环形结构，保留原 mask
    has_holes = len(contours_tree) > len(contours_ext)

    if contours_ext and not has_holes:
        # 无孔洞：可以进行轮廓平滑和重建
        total_points = sum(len(cnt) for cnt in contours_ext)
        epsilon = max(2.0, total_points * 0.02)

        smoothed_contours = []
        for cnt in contours_ext:
            epsilon_scaled = epsilon * (len(cnt) / max(100, len(cnt)))
            approx = cv2.approxPolyDP(cnt, max(1.0, epsilon_scaled), True)
            smoothed_contours.append(approx)

        mask = np.zeros_like(mask)
        cv2.drawContours(mask, smoothed_contours, -1, 255, thickness=-1)
    # 有孔洞：保留原 mask 不做平滑，避免破坏拓扑

    return mask


def _compute_shape_features(mask: np.ndarray) -> dict:
    """计算形状特征（对噪声和旋转鲁棒）

    使用 PCA 分析主轴方向，而非 bbox 长宽比。
    对于环形区域，PCA 仍能给出有意义的主轴方向。

    Args:
        mask: 预处理后的二值 mask (H, W), 255=前景

    Returns:
        dict: 包含 area, perimeter, compactness, elongation, pca_ratio
    """
    # 获取前景像素坐标
    ys, xs = np.where(mask == 255)
    if len(xs) < 5:
        return {
            'area': 0,
            'perimeter': 0,
            'compactness': 0.5,
            'elongation': 1.0,
            'pca_ratio': 1.0,
        }

    pts = np.column_stack([xs, ys]).astype(np.float32)

    # 1. 面积（像素计数）
    area = len(xs)

    # 2. 轮廓周长
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = sum(cv2.arcLength(cnt, True) for cnt in contours) if contours else 0

    # 3. 紧凑度（对噪声鲁棒，因为用了预处理后的平滑轮廓）
    # 圆: compactness ≈ 1, 细长/不规则: compactness ≈ 0
    compactness = (4 * np.pi * area) / (perimeter ** 2 + 1e-10) if perimeter > 0 else 0.5

    # 4. PCA 主轴分析（对旋转不敏感）
    # 计算协方差矩阵
    cov = np.cov(pts[:, 0], pts[:, 1])
    eigenvalues, eigenvectors = np.linalg.eig(cov)

    # 按特征值降序排序
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # 主轴方向单位向量
    major_axis = eigenvectors[:, 0]
    minor_axis = eigenvectors[:, 1] if eigenvalues[1] > 1e-10 else eigenvectors[:, 0]

    # PCA 椭圆拟合：找到主轴上的方差
    # 将点投影到主轴和副轴
    projected_major = np.dot(pts - pts.mean(axis=0), major_axis)
    projected_minor = np.dot(pts - pts.mean(axis=0), minor_axis)

    # 标准差（半轴长度的估计）
    major_std = np.std(projected_major) * 3.29  # 3.29 ≈ 2*sqrt(2) for 99% coverage
    minor_std = np.std(projected_minor) * 3.29

    # PCA 椭圆长宽比（对旋转不敏感）
    pca_ratio = major_std / (minor_std + 1e-10) if minor_std > 1e-10 else 1.0

    # 5.  elongation: 细长比（使用 PCA 而非 bbox）
    elongation = pca_ratio  # 与 pca_ratio 相同，但保留名称以示语义

    return {
        'area': area,
        'perimeter': perimeter,
        'compactness': compactness,
        'elongation': elongation,
        'pca_ratio': pca_ratio,
    }


def _estimate_path_length(mask: np.ndarray) -> float:
    """用 mask 轮廓估计路径长度（归一化坐标）

    作为没有采样点时的回退方案。

    Args:
        mask: 二值 mask (H, W), 255=前景

    Returns:
        估计的路径长度（归一化坐标）
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.1

    # 计算总轮廓长度
    total_perimeter = sum(cv2.arcLength(cnt, True) for cnt in contours)

    # 归一化
    h, w = mask.shape
    diagonal = np.sqrt(h**2 + w**2)
    normalized_length = total_perimeter / diagonal

    # 轮廓长度作为路径长度的估计（不再缩放）
    return normalized_length


def _estimate_path_length_from_pts(pts: np.ndarray) -> float:
    """用采样点估计路径长度（归一化坐标）

    使用采样点的凸包周长作为路径长度的上界估计。

    Args:
        pts: 采样点 (N, 2)，归一化坐标 [0,1]

    Returns:
        估计的路径长度（归一化坐标）
    """
    if len(pts) < 3:
        # 点太少，直接用边界框对角线
        if len(pts) == 0:
            return 0.1
        pts_range = pts.max(axis=0) - pts.min(axis=0)
        return np.linalg.norm(pts_range)

    # 计算凸包周长
    hull = cv2.convexHull(pts.astype(np.float32))
    hull_pts = hull.squeeze()
    if len(hull_pts) < 3:
        pts_range = pts.max(axis=0) - pts.min(axis=0)
        return np.linalg.norm(pts_range)

    # 计算周长
    perimeter = 0.0
    for i in range(len(hull_pts)):
        p1 = hull_pts[i]
        p2 = hull_pts[(i + 1) % len(hull_pts)]
        perimeter += np.linalg.norm(p1 - p2)

    # 凸包周长作为路径长度的估计（不再缩放）
    return perimeter


def _compute_actual_path_length(path: np.ndarray) -> float:
    """计算轨迹的实际累计长度（归一化坐标）

    Args:
        path: 有序路径点 (N, 2)，归一化坐标 [0,1]

    Returns:
        累计路径长度
    """
    if len(path) < 2:
        return 0.0

    # 计算相邻点欧氏距离之和
    diffs = np.diff(path, axis=0)
    segment_lengths = np.linalg.norm(diffs, axis=1)
    return np.sum(segment_lengths)


def _resample_path(path: np.ndarray, num_points: int) -> np.ndarray:
    """沿轨迹均匀重采样到指定点数

    使用累计弧长作为参数化依据，对轨迹进行插值重采样。
    保持轨迹的几何形状和起点/终点不变。

    Args:
        path: 有序路径点 (N, 2)
        num_points: 目标点数

    Returns:
        重采样后的路径 (num_points, 2)
    """
    if len(path) < 2:
        return path
    if num_points <= 2:
        return path

    # 计算累计弧长
    diffs = np.diff(path, axis=0)
    segment_lengths = np.linalg.norm(diffs, axis=1)
    cumulative_length = np.concatenate([[0], np.cumsum(segment_lengths)])
    total_length = cumulative_length[-1]

    if total_length < 1e-10:
        # 路径太短，返回等距分布点
        return np.linspace(path[0], path[-1], num_points)

    # 归一化到 [0, 1]
    normalized_pos = cumulative_length / total_length

    # 目标位置（均匀分布）
    target_pos = np.linspace(0, 1, num_points)

    # 插值
    resampled = np.zeros((num_points, 2))
    for dim in range(2):
        resampled[:, dim] = np.interp(target_pos, normalized_pos, path[:, dim])

    return resampled


def compute_adaptive_sinkhorn_params(
    mask: np.ndarray,
    pts: np.ndarray = None,
    path_length: float = None,
    # 可配置参数
    time_gain: float = 0.8,
    dt_gain: float = 0.5,
    base_dt: float = 0.05,
    min_dt: float = 0.02,
    max_dt: float = 0.05,
    min_T: float = 0.5,
    max_T: float = 5.0,  # 增大上限
    min_tsteps: int = 80,
    v_ref: float = 0.5,  # 参考速度
) -> dict:
    """根据 mask 特性和采样点自适应计算 Sinkhorn Flow 参数

    参考 flow_update_v2.md 公式设计：
        T = dt × tsteps（总时域 = 步长 × 步数）

    **单位一致性要求**：
        - path_length 必须是归一化长度（[0,1] 范围）
        - v_ref 必须是归一化长度/时间
        - 返回的 T 是时间单位（与 v_ref 单位一致）

    自适应策略（两阶段）：
        阶段1：用采样点估计路径长度 L_estimate（归一化）
        阶段2：用实际轨迹长度 L_actual（归一化）重新计算 T

    参数说明：
        - T: 轨迹总时域，决定完成整段状态演化所分配的时间
        - dt: 动力学离散时间步长，决定数值积分精度
        - tsteps: 轨迹离散步数 = ceil(T / dt)

    Args:
        mask: 二值 mask (H, W), 255=前景
        pts: 采样点 (N, 2)，归一化坐标 [0,1]，用于估计路径长度
        path_length: 直接传入的路径长度（必须是归一化长度，优先使用）

    Returns:
        dict: 包含 'T', 'dt', 'tsteps', 'complexity' 的参数字典
    """
    # ========== 预处理和特征计算 ==========
    h, w = mask.shape
    image_area = h * w

    mask_clean = _preprocess_mask(mask)
    features = _compute_shape_features(mask_clean)

    # ========== 计算归一化复杂度 C ∈ [0, 1] ==========
    # 加权求和（权重可配置）
    w_area = 1.0
    w_shape = 1.0
    w_elong = 1.0

    # 1. 归一化面积因子 (0 ~ 1)
    normalized_area = features['area'] / image_area if image_area > 0 else 0
    area_contrib = np.clip(normalized_area * 10, 0, 1)

    # 2. 形状复杂度因子 (0 ~ 1)
    # compactness: 圆≈1 → 0, 细长≈0 → 1
    shape_contrib = np.clip(1.0 - features['compactness'], 0, 1)

    # 3. 细长因子 (0 ~ 1)
    # elongation: 1（圆）→ 0, 大值 → 1
    elongate_contrib = np.clip((features['elongation'] - 1) / 3, 0, 1)

    # 综合复杂度 C ∈ [0, 1]
    # 加权求和（不除以 total_weight，保持权重语义）
    # 当 w_area=w_shape=w_elong=1 时，等权平均是 (a+s+e)/3
    C = (w_area * area_contrib + w_shape * shape_contrib + w_elong * elongate_contrib) / 3.0
    C = float(np.clip(C, 0.0, 1.0))

    # ========== 估计路径长度 ==========
    # 优先使用 mask 轮廓估计（比凸包估计更准确）
    # 轮廓估计 0.48 vs 凸包估计 0.1
    if path_length is None:
        path_length = _estimate_path_length(mask_clean)
        # 如果有采样点，可以结合两者（例如取较大值）提供上界估计
        if pts is not None:
            hull_length = _estimate_path_length_from_pts(pts)
            # 取较大值，避免低估
            path_length = max(path_length, hull_length)

    # ========== 参数配置 ==========
    # v_ref 默认 0.5 表示每秒移动 0.5 个归一化单位（图像宽/高的 50%）

    # ========== 计算 T（总时域）==========
    # T_nominal = 路径长度 / 参考速度
    T_nominal = path_length / max(v_ref, 1e-8)

    # 复杂形状增加总时域
    T_target = T_nominal * (1.0 + time_gain * C)
    T_target = float(np.clip(T_target, min_T, max_T))

    # ========== 计算 dt（步长）==========
    # 复杂形状使用更小的步长
    dt_target = base_dt / (1.0 + dt_gain * C)
    dt_target = float(np.clip(dt_target, min_dt, max_dt))

    # ========== 计算 tsteps（步数）==========
    # tsteps = max(min_tsteps, ceil(T / dt)) — 确保足够多的离散步
    tsteps = max(min_tsteps, int(np.ceil(T_target / dt_target)))

    # ========== 重新计算 dt = T / tsteps ==========
    # 确保 T = dt × tsteps 严格成立
    dt = T_target / tsteps

    return {
        'T': T_target,
        'dt': dt,
        'tsteps': tsteps,
        'complexity': C,
        'path_length_estimate': path_length,
    }


def extract_path_flow(
    mask: np.ndarray,
    num_samples: int = 200,
    target_spacing: float = 0.01,  # 期望相邻输出点间距（归一化坐标）
    min_output_points: int = 20,    # 输出点数下限
    max_output_points: int = 500,   # 输出点数上限
    sinkhorn_dt: float = None,  # None 表示使用自适应
    sinkhorn_T: int = None,     # None 表示使用自适应
    debug_mode: bool = False,
    use_iterative_refinement: bool = True,  # 两阶段迭代优化
    # 自适应参数（传递给 compute_adaptive_sinkhorn_params）
    time_gain: float = 0.8,
    min_tsteps: int = 80,
    max_T: float = 5.0,
    base_dt: float = 0.07,  # 基础步长
    max_dt: float = 0.07,  # 最大步长
    v_ref: float = 0.5,
    # 收敛阈值
    length_diff_threshold: float = 0.25,  # L_actual / L_estimate 差异阈值，超过则迭代
    T_convergence_threshold: float = 0.12,  # |T₂ - T₁| / T₁ 收敛阈值，低于则停止
    max_iterations: int = 3,  # 最大迭代次数
) -> np.ndarray:
    """使用 Sinkhorn Flow 提取有序路径（用于轨迹生成）

    三参数职责明确分开：
        - num_samples: mask 目标分布采样点数
        - tsteps: Sinkhorn Flow 内部动力学离散步数
        - num_output_points: 最终输出轨迹点数（由 path_length / target_spacing 计算）

    两阶段迭代优化（带自适应收敛判断）：
        阶段1：用采样点估计路径长度 L_estimate
        阶段2：生成轨迹后用 L_actual 重新计算 T，再运行一次
        判断是否收敛，决定是否继续迭代

    Args:
        mask: 二值 mask (H, W), 255=前景
        num_samples: mask 目标分布采样点数
        target_spacing: 期望相邻输出点间距（归一化坐标），用于计算输出点数
        min_output_points: 输出点数下限
        max_output_points: 输出点数上限
        sinkhorn_dt: Sinkhorn 时间步 (None=自适应)
        sinkhorn_T: Sinkhorn 迭代次数 (None=自适应)
        debug_mode: 调试模式
        use_iterative_refinement: 是否使用两阶段迭代（默认开启）
        length_diff_threshold: L_actual / L_estimate 差异阈值，超过则迭代
        T_convergence_threshold: T 收敛阈值，低于则停止迭代
        max_iterations: 最大迭代次数

    Returns:
        有序路径点 (N, 2), xy 像素坐标
    """
    try:
        import jax.numpy as jnp
        from path_flow.sinkhornflow import sinkhorn
    except ImportError:
        print("[WARN] path_flow 未安装，回退到标准 Sinkhorn OT 方法")
        return extract_path(mask, method="sinkhorn", sinkhorn_T=sinkhorn_T, max_samples=num_samples)

    # 采样白色像素点
    ys, xs = np.where(mask == 255)
    if len(xs) == 0:
        if debug_mode:
            print("[DEBUG] Mask 中没有白色像素")
        return np.zeros((0, 2), dtype=float)

    h, w = mask.shape

    # 如果点数少于采样数，使用所有点
    if len(xs) <= num_samples:
        sampled_indices = np.arange(len(xs))
    else:
        # 随机采样
        sampled_indices = np.random.choice(len(xs), num_samples, replace=False)

    ys_sampled = ys[sampled_indices]
    xs_sampled = xs[sampled_indices]

    if debug_mode:
        print(f"[DEBUG] 采样 {len(xs_sampled)} 个点")

    # 归一化到 [0,1]
    pts = np.column_stack([
        xs_sampled / w,
        ys_sampled / h
    ]).astype(np.float32)

    if len(pts) == 0:
        return np.zeros((0, 2), dtype=float)

    # 设置 Sinkhorn 通用参数
    data = jnp.array(pts)
    start = data[0]  # 从第一个点开始

    n_state = 4  # [x, y, vx, vy]
    n_ctrl = 2   # [ax, ay]

    Q = jnp.diag(jnp.array([1.0, 1.0, 0.001, 0.001]))
    R = jnp.diag(jnp.array([0.01, 0.01]))
    z0 = jnp.array([start[0], start[1], 0.0, 0.0])

    # ========== 阶段1：自适应参数（初始估计）==========
    L_estimate = None
    T_prev = None
    iteration = 0

    if sinkhorn_T is None or sinkhorn_dt is None:
        # 用采样点估计路径长度
        L_estimate = _estimate_path_length_from_pts(pts)
        auto_params = compute_adaptive_sinkhorn_params(
            mask, pts=pts, path_length=L_estimate,
            time_gain=time_gain, min_tsteps=min_tsteps, max_T=max_T, base_dt=base_dt, max_dt=max_dt, v_ref=v_ref
        )
        if sinkhorn_T is None:
            sinkhorn_T = auto_params['tsteps']
        if sinkhorn_dt is None:
            sinkhorn_dt = auto_params['dt']
        T_prev = auto_params['T']
        if debug_mode:
            print(f"[DEBUG] 迭代{iteration}: L_estimate={L_estimate:.4f}, T={T_prev:.3f}, dt={auto_params['dt']:.4f}, tsteps={auto_params['tsteps']}")

    # ========== 迭代优化 ==========
    path_normalized = None
    final_tsteps = sinkhorn_T
    final_dt = sinkhorn_dt

    while True:
        if debug_mode:
            print(f"[DEBUG] 阶段{iteration+1}：运行 Sinkhorn Flow (T={final_tsteps}, dt={final_dt})")

        # 运行 Sinkhorn Flow
        x_traj_list = sinkhorn(
            final_dt,
            final_tsteps,
            start,
            data,
            n_state,
            n_ctrl,
            Q,
            R,
            z0,
            0.005,  # eps
            80      # num_iters
        )

        # 提取轨迹
        position_x = np.array(x_traj_list[-1, :, 0])
        position_y = np.array(x_traj_list[-1, :, 1])
        path_normalized = np.column_stack([position_x, position_y])

        iteration += 1

        # 检查是否需要继续迭代
        if not use_iterative_refinement:
            break

        if iteration >= max_iterations:
            if debug_mode:
                print(f"[DEBUG] 达到最大迭代次数 {max_iterations}，停止")
            break

        # 计算实际轨迹长度
        L_actual = _compute_actual_path_length(path_normalized)

        # 检查长度差异
        length_ratio = L_actual / max(L_estimate, 1e-6)
        length_diff = abs(1.0 - length_ratio)

        if debug_mode:
            print(f"[DEBUG] 迭代{iteration}: L_actual={L_actual:.4f}, L_estimate={L_estimate:.4f}, ratio={length_ratio:.2f}, diff={length_diff:.3f}")

        # 如果长度差异小于阈值，跳过第2次迭代
        if length_diff < length_diff_threshold:
            if debug_mode:
                print(f"[DEBUG] 长度差异 {length_diff:.3f} < {length_diff_threshold}，跳过第2次迭代")
            break

        # 用 L_actual 重新计算 T
        auto_params = compute_adaptive_sinkhorn_params(
            mask, pts=pts, path_length=L_actual,
            time_gain=time_gain, min_tsteps=min_tsteps, max_T=max_T, base_dt=base_dt, max_dt=max_dt, v_ref=v_ref
        )
        T_curr = auto_params['T']
        final_tsteps = auto_params['tsteps']
        final_dt = auto_params['dt']

        # 检查 T 收敛
        T_change = abs(T_curr - T_prev) / max(T_prev, 1e-6)

        if debug_mode:
            print(f"[DEBUG] T 收敛检查: T_prev={T_prev:.3f}, T_curr={T_curr:.3f}, change={T_change:.3f}")

        if T_change < T_convergence_threshold:
            if debug_mode:
                print(f"[DEBUG] T 收敛 {T_change:.3f} < {T_convergence_threshold}，停止迭代")
            break

        # 更新状态继续迭代
        T_prev = T_curr
        L_estimate = L_actual

    # 组合成路径 (N, 2) 像素坐标
    path_px = np.column_stack([
        path_normalized[:, 0] * w,
        path_normalized[:, 1] * h
    ])

    # 计算实际路径长度（归一化坐标）
    L_actual = _compute_actual_path_length(path_normalized)

    # 根据路径长度和目标点间距计算输出点数
    # num_output_points = ceil(L_actual / target_spacing) + 1
    num_target = max(min_output_points, min(max_output_points, int(np.ceil(L_actual / target_spacing)) + 1))

    # 如果计算出的目标点数与当前点数不同，进行重采样
    # 注意：tsteps 控制内部离散精度，num_target 控制最终轨迹点数
    if num_target != len(path_px) and len(path_px) >= 2:
        path_px = _resample_path(path_px, num_target)
        if debug_mode:
            print(f"[DEBUG] 重采样: {len(path_px)} 个点 (L_actual={L_actual:.4f}, spacing={target_spacing})")

    if debug_mode:
        print(f"[DEBUG] 最终轨迹: {iteration} 次迭代, {len(path_px)} 个点")

    return path_px
