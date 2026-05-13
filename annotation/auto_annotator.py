# src/arm_pole_repair/annotation/auto_annotator.py
"""
自动标注器。

基于首帧手动标注，通过 3D 投影自动传播 mask。

依赖:
    - pyakai.tf3d: 坐标变换
"""

import json
import csv
import numpy as np
import cv2
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass

from pyakai import tf3d


@dataclass
class CameraIntrinsics:
    """相机内参。"""
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


@dataclass
class FrameData:
    """单帧数据。"""
    frame_id: str
    color_path: Path
    depth_path: Path
    T_base2camera: np.ndarray  # 4x4 变换矩阵


@dataclass
class MaskAnnotation:
    """Mask 标注。"""
    frame_id: str
    polygon: np.ndarray  # Nx2 UV 坐标
    valid: bool
    reason: str = ""


class AutoAnnotator:
    """自动标注器。"""

    def __init__(
        self,
        dataset_path: str,
        min_mask_area: int = 100,
        boundary_margin: int = 5,
        depth_min_mm: float = 50,
        depth_max_mm: float = 10000,
    ):
        """初始化。

        Args:
            dataset_path: 数据集根目录（如 /media/xb/.../pole_calibration_20260402_133317）
            min_mask_area: mask 最小面积阈值（像素）
            boundary_margin: 边界余量（像素）
            depth_min_mm: 最小深度 (mm)
            depth_max_mm: 最大深度 (mm)
        """
        self.dataset_path = Path(dataset_path)
        self.frames_dir = self.dataset_path / "frames"
        self.meta_dir = self.dataset_path / "meta"

        # 标注参数
        self.min_mask_area = min_mask_area
        self.boundary_margin = boundary_margin
        self.depth_min_mm = depth_min_mm
        self.depth_max_mm = depth_max_mm

        self.intrinsics: Optional[CameraIntrinsics] = None
        self.frames: List[FrameData] = []
        self.mask_3d: Optional[np.ndarray] = None  # 3D mask 点（基坐标系）

        self._load_metadata()

    # =============================================================================
    # 初始化与数据加载
    # =============================================================================

    def _load_metadata(self):
        """加载内参和位姿数据。"""
        # 加载内参
        intr_path = self.meta_dir / "camera_intrinsics.json"
        with open(intr_path, 'r') as f:
            intr_json = json.load(f)

        self.intrinsics = CameraIntrinsics(
            fx=intr_json["fx"],
            fy=intr_json["fy"],
            cx=intr_json["cx"],
            cy=intr_json["cy"],
            width=intr_json["width"],
            height=intr_json["height"],
        )

        # 加载位姿
        poses_path = self.meta_dir / "robot_poses.csv"
        with open(poses_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                frame_id = row["frame_id"]
                # 解析 T_base2camera
                T_str = row["T_base2camera_mm_rowmajor16"].strip("[]")
                T_values = [float(x) for x in T_str.split(",")]
                T = np.array(T_values).reshape(4, 4)

                self.frames.append(FrameData(
                    frame_id=frame_id,
                    color_path=self.frames_dir / f"{frame_id}.color.jpg",
                    depth_path=self.frames_dir / f"{frame_id}.depth.npy",
                    T_base2camera=T,
                ))

        print(f"[INFO] 加载了 {len(self.frames)} 帧, 内参: {self.intrinsics.width}x{self.intrinsics.height}")

    def _parse_T(self, T_str: str) -> np.ndarray:
        """解析变换矩阵字符串。"""
        values = [float(x.strip()) for x in T_str.strip("[]").split(",")]
        return np.array(values).reshape(4, 4)

    # =============================================================================
    # 3D 投影核心
    # =============================================================================

    def uv_to_camera_frame(self, uv: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """将 UV 坐标转换为相机坐标系下的 3D 坐标。

        Args:
            uv: Nx2 UV 坐标数组
            depth: 深度图

        Returns:
            Nx3 相机坐标系下的 3D 坐标
        """
        uv = uv.astype(np.float64)
        # 向量化深度查询
        u_idx = np.clip(uv[:, 0].astype(int), 0, depth.shape[1] - 1)
        v_idx = np.clip(uv[:, 1].astype(int), 0, depth.shape[0] - 1)
        z = depth[v_idx, u_idx]
        x = (uv[:, 0] - self.intrinsics.cx) * z / self.intrinsics.fx
        y = (uv[:, 1] - self.intrinsics.cy) * z / self.intrinsics.fy
        return np.stack([x, y, z], axis=1)

    def camera_to_base(self, points_cam: np.ndarray, T_base2camera: np.ndarray) -> np.ndarray:
        """将点从相机坐标系转换到基坐标系。

        T_base2camera @ p_cam = p_base

        Args:
            points_cam: Nx3 相机坐标系下的点
            T_base2camera: 4x4 变换矩阵（相机在基坐标系下的变换）

        Returns:
            Nx3 基坐标系下的点
        """
        points_base = np.array([tf3d.VectorTransform(T_base2camera, pt) for pt in points_cam])
        return points_base

    def base_to_camera(self, points_base: np.ndarray, T_base2camera: np.ndarray) -> np.ndarray:
        """将点从基坐标系转换到相机坐标系。

        inv(T_base2camera) @ p_base = p_cam

        Args:
            points_base: Nx3 基坐标系下的点
            T_base2camera: 4x4 变换矩阵（相机在基坐标系下的变换）

        Returns:
            Nx3 相机坐标系下的点
        """
        T_camera2base = np.linalg.inv(T_base2camera)
        points_cam = np.array([tf3d.VectorTransform(T_camera2base, pt) for pt in points_base])
        return points_cam

    def project_to_uv(self, points_cam: np.ndarray) -> np.ndarray:
        """将相机坐标系下的 3D 点投影到 UV 坐标。

        Args:
            points_cam: Nx3 相机坐标系下的点

        Returns:
            Nx2 UV 坐标
        """
        z = points_cam[:, 2]
        u = self.intrinsics.fx * points_cam[:, 0] / z + self.intrinsics.cx
        v = self.intrinsics.fy * points_cam[:, 1] / z + self.intrinsics.cy
        return np.stack([u, v], axis=1)

    def is_point_valid(self, uv: np.ndarray, depth: np.ndarray) -> bool:
        """检查点是否有效（在图像边界内且深度有效）。

        Args:
            uv: 2D UV 坐标
            depth: 深度图

        Returns:
            是否有效
        """
        u, v = int(uv[0]), int(uv[1])
        if u < self.boundary_margin or u >= self.intrinsics.width - self.boundary_margin:
            return False
        if v < self.boundary_margin or v >= self.intrinsics.height - self.boundary_margin:
            return False
        d = depth[v, u]
        if d <= self.depth_min_mm or d > self.depth_max_mm:
            return False
        return True

    def validate_polygon(self, polygon: np.ndarray, depth: np.ndarray = None) -> Tuple[bool, str]:
        """验证多边形是否完整有效（仅检查多边形本身，不检查深度）。

        Args:
            polygon: Nx2 UV 坐标
            depth: 深度图（可选，此处不使用，仅为兼容）

        Returns:
            (是否有效, 原因)
        """
        if len(polygon) < 3:
            return False, "多边形顶点数少于3"

        # 检查多边形顶点的 UV 坐标是否在图像边界内
        h = self.intrinsics.height
        w = self.intrinsics.width
        margin = self.boundary_margin

        for i, uv in enumerate(polygon):
            u, v = uv[0], uv[1]
            # 允许顶点在边界内，不严格要求 margin（用户可能点击靠近边界）
            if u < 0 or u >= w or v < 0 or v >= h:
                return False, f"顶点 {i} 超出图像边界"
            # 靠近边界时给出警告
            if u < margin or u >= w - margin or v < margin or v >= h - margin:
                print(f"[WARN] 顶点 {i} 靠近边界 (u={u:.0f}, v={v:.0f})")

        # 检查多边形面积（过小说明无效）
        area = cv2.contourArea(polygon.astype(np.float32))
        if area < self.min_mask_area:
            return False, f"面积过小 ({area:.0f})"

        return True, "OK"

    # =============================================================================
    # 标注流程
    # =============================================================================

    def set_reference_mask(self, polygon: np.ndarray, frame_idx: int = 0) -> bool:
        """设置参考帧的 mask（首帧手动标注）。

        Args:
            polygon: Nx2 UV 坐标数组（首帧上的 mask 边界点）
            frame_idx: 参考帧索引（默认 0）

        Returns:
            是否成功
        """
        if frame_idx >= len(self.frames):
            print(f"[ERROR] 帧索引 {frame_idx} 超出范围")
            return False

        # 加载参考帧深度图
        depth = np.load(self.frames[frame_idx].depth_path)
        ref_T = self.frames[frame_idx].T_base2camera

        # 验证参考 mask
        valid, reason = self.validate_polygon(polygon, depth)
        if not valid:
            print(f"[ERROR] 参考 mask 无效: {reason}")
            return False

        # 计算 3D 坐标（相机坐标系 -> 基坐标系）
        points_cam = self.uv_to_camera_frame(polygon, depth)
        self.mask_3d = self.camera_to_base(points_cam, ref_T)

        print(f"[INFO] 参考 mask 设置成功: {len(polygon)} 个顶点")
        print(f"[INFO] 3D mask 中心: {self.mask_3d.mean(axis=0)}")
        return True

    def compute_mask_polygon(
        self,
        frame_idx: int,
        depth_error_threshold: float = 10.0,
        use_region_avg: bool = True,
    ) -> Tuple[Optional[np.ndarray], bool, str]:
        """计算指定帧的 mask 多边形。

        Args:
            frame_idx: 帧索引
            depth_error_threshold: 深度误差阈值 (mm)，超过则用该帧实际深度修正
            use_region_avg: 是否使用区域平均深度修正（推荐开启）

        Returns:
            (多边形 UV 坐标, 是否有效, 原因)
        """
        if self.mask_3d is None:
            return None, False, "未设置参考 mask"

        if frame_idx >= len(self.frames):
            return None, False, "帧索引超出范围"

        frame = self.frames[frame_idx]
        depth = np.load(frame.depth_path)

        # 将 3D mask 点转换到当前帧的相机坐标系
        points_cam = self.base_to_camera(self.mask_3d, frame.T_base2camera)

        # 检查所有点是否在相机前方
        if np.any(points_cam[:, 2] <= 0):
            return None, False, "有点在相机后方"

        # 投影到 2D UV
        polygon = self.project_to_uv(points_cam)

        # 用该帧自身深度修正投影位置
        polygon_refined, depth_offset, uv_offset = self._refine_with_depth(
            polygon, points_cam, depth, frame.T_base2camera,
            depth_error_threshold, use_region_avg
        )

        # 验证多边形
        valid, reason = self.validate_polygon(polygon_refined, depth)
        return polygon_refined, valid, reason

    def diagnose_offset(self, frame_idx: int) -> Dict[str, Any]:
        """诊断单帧的投影偏移量（用于调试）。

        Args:
            frame_idx: 帧索引

        Returns:
            诊断信息字典，包含：
            - projected_polygon: 初始投影的 polygon UV
            - refined_polygon: 修正后的 polygon UV
            - depth_offset_mm: 深度偏移量 (mm)
            - uv_offset_pixels: UV 像素偏移量
            - projected_depth_mean: 投影深度均值
            - actual_depth_mean: 实际深度均值
        """
        if self.mask_3d is None:
            return {}

        frame = self.frames[frame_idx]
        depth = np.load(frame.depth_path)

        # 初始投影
        points_cam = self.base_to_camera(self.mask_3d, frame.T_base2camera)
        polygon_initial = self.project_to_uv(points_cam)

        # 修正后的 polygon
        polygon_refined, depth_offset, uv_offset = self._refine_with_depth(
            polygon_initial, points_cam, depth, frame.T_base2camera,
            depth_error_threshold=10.0, use_region_avg=True
        )

        # 计算 mask 区域内实际深度
        mask_roi = np.zeros((self.intrinsics.height, self.intrinsics.width), dtype=np.uint8)
        pts = polygon_initial.astype(np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask_roi, [pts], color=255)
        mask_indices = np.where(mask_roi > 0)
        valid_depths = depth[mask_indices]
        valid_depths = valid_depths[(valid_depths > self.depth_min_mm) & (valid_depths < self.depth_max_mm)]

        return {
            "frame_id": frame.frame_id,
            "frame_idx": frame_idx,
            "camera_position": frame.T_base2camera[:3, 3].tolist(),
            "projected_depth_mean": float(np.mean(points_cam[:, 2])) if len(points_cam) > 0 else 0,
            "actual_depth_mean": float(np.mean(valid_depths)) if len(valid_depths) > 0 else 0,
            "depth_offset_mm": float(depth_offset),
            "uv_offset_pixels": float(uv_offset),
            "num_mask_points": int(len(mask_indices[0])) if len(mask_indices[0]) > 0 else 0,
        }

    def _refine_with_depth(
        self,
        polygon: np.ndarray,
        points_cam: np.ndarray,
        depth: np.ndarray,
        T_base2camera: np.ndarray,
        threshold: float = 10.0,
        use_region_avg: bool = True,
    ) -> Tuple[np.ndarray, float, float]:
        """用该帧自身深度修正投影位置。

        原理：
            1. 用首帧 mask 的 3D 位置和当前帧的 T 投影得到初始 UV
            2. 检查投影位置的当前帧实际深度与投影深度的差异
            3. 如果差异超过阈值，用当前帧实际深度重新计算 3D，再投影

        Args:
            polygon: 初始投影的多边形 UV (Nx2)
            points_cam: 对应的相机坐标系 3D 点 (Nx3)
            depth: 当前帧的深度图
            T_base2camera: 当前帧的 T 矩阵
            threshold: 深度误差阈值 (mm)
            use_region_avg: 是否使用区域平均深度修正（推荐开启，减少噪声影响）

        Returns:
            (修正后的多边形 UV (Nx2), 深度偏移量(mm), UV像素偏移量)
        """
        refined_polygon = polygon.copy()
        T_camera2base = np.linalg.inv(T_base2camera)
        depth_offset = 0.0
        uv_offset = 0.0

        if use_region_avg:
            # ========== 区域平均修正法（推荐） ==========
            # 计算 mask 区域内所有像素的平均深度误差
            mask_roi = np.zeros((self.intrinsics.height, self.intrinsics.width), dtype=np.uint8)
            pts = polygon.astype(np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(mask_roi, [pts], color=255)

            # 获取 mask 区域内的所有深度值
            mask_indices = np.where(mask_roi > 0)
            if len(mask_indices[0]) > 0:
                depths_in_mask = depth[mask_indices]
                valid_depths = depths_in_mask[(depths_in_mask > self.depth_min_mm) & (depths_in_mask < self.depth_max_mm)]

                if len(valid_depths) > 10:  # 有足够的有效深度点
                    # 计算整体偏移：实际深度平均值 - 投影深度均值
                    projected_depth_mean = np.mean(points_cam[:, 2])
                    actual_depth_mean = np.mean(valid_depths)
                    depth_offset = actual_depth_mean - projected_depth_mean

                    # 如果整体偏移超过阈值，应用修正
                    if abs(depth_offset) > threshold:
                        # 将所有 mask 点沿着深度方向偏移
                        points_cam_shifted = points_cam.copy()
                        points_cam_shifted[:, 2] += depth_offset

                        # 转换到基系，再转回相机系（保持形状）
                        points_base = self.camera_to_base(points_cam_shifted, T_base2camera)
                        points_cam_final = self.base_to_camera(points_base, T_base2camera)

                        # 计算 UV 偏移
                        old_polygon = self.project_to_uv(points_cam)
                        uv_offset = np.sqrt(np.mean(np.sum((old_polygon - refined_polygon)**2, axis=1)))

                        # 重新投影到 UV
                        refined_polygon = self.project_to_uv(points_cam_final)
                        return refined_polygon, depth_offset, uv_offset

        # ========== 逐点修正法（备选） ==========
        for i, (uv, pc) in enumerate(zip(polygon, points_cam)):
            u, v = int(uv[0]), int(uv[1])

            # 检查边界
            if u < 0 or u >= self.intrinsics.width or v < 0 or v >= self.intrinsics.height:
                continue

            # 获取该位置的当前帧实际深度
            d_actual = depth[v, u]
            if d_actual <= 0:
                continue

            # 计算深度误差
            depth_error = abs(d_actual - pc[2])

            if depth_error > threshold:
                # 用实际深度重新计算 3D 位置
                x_new = (u - self.intrinsics.cx) * d_actual / self.intrinsics.fx
                y_new = (v - self.intrinsics.cy) * d_actual / self.intrinsics.fy
                z_new = d_actual

                # 转换到基坐标系
                p_cam_new = np.array([x_new, y_new, z_new, 1])
                p_base_new = T_camera2base @ p_cam_new

                # 用修正后的基系位置重新投影到当前帧 UV
                p_cam_final = T_base2camera @ p_base_new
                if p_cam_final[2] > 0:
                    u_final = self.intrinsics.fx * p_cam_final[0] / p_cam_final[2] + self.intrinsics.cx
                    v_final = self.intrinsics.fy * p_cam_final[1] / p_cam_final[2] + self.intrinsics.cy
                    refined_polygon[i] = [u_final, v_final]

        return refined_polygon, depth_offset, uv_offset

    def process_all(
        self,
        output_dir: str,
        save_visualization: bool = True,
        voc_format: bool = False,
        depth_error_threshold: float = 10.0,
        use_region_avg: bool = True,
    ) -> List[MaskAnnotation]:
        """处理所有帧，生成自动标注。

        Args:
            output_dir: 输出目录
            save_visualization: 是否保存可视化结果
            voc_format: 是否使用 VOC 格式保存（images/masks/depth/visualizations）
            depth_error_threshold: 深度误差阈值 (mm)，超过则用该帧实际深度修正
            use_region_avg: 是否使用区域平均深度修正（推荐开启）

        Returns:
            标注结果列表
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # VOC 格式目录
        if voc_format:
            images_dir = output_path / "images"
            masks_dir = output_path / "masks"
            depth_dir = output_path / "depth"
            vis_dir = output_path / "visualizations"
            images_dir.mkdir(exist_ok=True)
            masks_dir.mkdir(exist_ok=True)
            depth_dir.mkdir(exist_ok=True)
            vis_dir.mkdir(exist_ok=True)
            print(f"[INFO] VOC 格式目录已创建")
        else:
            images_dir = masks_dir = depth_dir = vis_dir = None

        results: List[MaskAnnotation] = []
        valid_count = 0

        print(f"\n[INFO] 开始处理 {len(self.frames)} 帧...")
        print(f"[INFO] 输出目录: {output_path}")
        if voc_format:
            print(f"[INFO] VOC 格式: images/, masks/, depth/, visualizations/")

        for i, frame in enumerate(self.frames):
            polygon, valid, reason = self.compute_mask_polygon(
                i, depth_error_threshold, use_region_avg
            )

            ann = MaskAnnotation(
                frame_id=frame.frame_id,
                polygon=polygon if valid else np.array([]),
                valid=valid,
                reason=reason,
            )
            results.append(ann)

            if valid:
                valid_count += 1

                if voc_format:
                    # VOC 格式保存
                    self._save_voc(frame, polygon, images_dir, masks_dir, depth_dir, vis_dir)
                else:
                    # 保存 mask 到 JSON
                    mask_data = {
                        "frame_id": frame.frame_id,
                        "polygon": polygon.tolist(),
                        "T_base2camera": frame.T_base2camera.tolist(),
                    }
                    with open(output_path / f"{frame.frame_id}.mask.json", 'w') as f:
                        json.dump(mask_data, f, indent=2)

                    # 保存可视化
                    if save_visualization:
                        self._save_visualization(frame, polygon, output_path)
            else:
                print(f"  [{i+1}/{len(self.frames)}] {frame.frame_id}: SKIP - {reason}")

            if (i + 1) % 100 == 0:
                print(f"  进度: {i+1}/{len(self.frames)}, 有效: {valid_count}")

        print(f"\n[INFO] 处理完成: {valid_count}/{len(self.frames)} 帧有效")
        return results

    def _save_voc(
        self,
        frame: FrameData,
        polygon: np.ndarray,
        images_dir: Path,
        masks_dir: Path,
        depth_dir: Path,
        vis_dir: Path,
    ):
        """保存为 VOC 格式。

        Args:
            frame: 帧数据
            polygon: 多边形 UV
            images_dir: 图像目录
            masks_dir: mask 目录
            depth_dir: 深度图目录
            vis_dir: 可视化目录
        """
        import shutil

        frame_id = frame.frame_id

        # 1. 保存原图 (copy)
        if frame.color_path.exists():
            shutil.copy(frame.color_path, images_dir / f"{frame_id}.jpg")

        # 2. 保存 mask (二值图 PNG)
        mask = np.zeros((self.intrinsics.height, self.intrinsics.width), dtype=np.uint8)
        pts = polygon.astype(np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [pts], color=255)
        cv2.imwrite(str(masks_dir / f"{frame_id}.png"), mask)

        # 3. 保存深度图 (NPY)
        depth = np.load(frame.depth_path)
        np.save(depth_dir / f"{frame_id}.npy", depth)

        # 4. 保存可视化 (原图 + mask 叠加)
        color = cv2.imread(str(frame.color_path))
        if color is not None:
            alpha = 0.3
            color_bg = color.copy()
            color_bg[mask > 0] = [0, 255, 0]
            cv2.addWeighted(color, 1 - alpha, color_bg, alpha, 0, color)
            cv2.polylines(color, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
            cv2.imwrite(str(vis_dir / f"{frame_id}.jpg"), color)

    def _save_visualization(self, frame: FrameData, polygon: np.ndarray, output_path: Path):
        """保存 mask 可视化。"""
        color = cv2.imread(str(frame.color_path))
        if color is None:
            return

        # 绘制 mask（带透明度）
        pts = polygon.astype(np.int32).reshape((-1, 1, 2))
        mask = np.zeros(color.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [pts], color=255)
        # 透明度填充
        alpha = 0.3
        color_bg = color.copy()
        color_bg[mask > 0] = [0, 255, 0]
        cv2.addWeighted(color, 1 - alpha, color_bg, alpha, 0, color)
        cv2.polylines(color, [pts], isClosed=True, color=(0, 255, 0), thickness=2)

        # 保存
        vis_path = output_path / f"{frame.frame_id}.mask.vis.jpg"
        cv2.imwrite(str(vis_path), color)

    # =============================================================================
    # 交互式标注
    # =============================================================================

    def interactive_annotate_first_frame(self, window_name: str = "标注第一帧") -> Optional[np.ndarray]:
        """交互式标注第一帧。

        使用 matplotlib 交互式标注。

        Args:
            window_name: 窗口名称（matplotlib 不使用）

        Returns:
            Nx2 UV 坐标数组，或 None
        """
        if len(self.frames) == 0:
            print("[ERROR] 没有可用帧")
            return None

        frame = self.frames[0]
        color_img = cv2.imread(str(frame.color_path))
        if color_img is None:
            print(f"[ERROR] 无法读取图像: {frame.color_path}")
            return None

        print(f"\n[INFO] 交互式标注（matplotlib）")
        print("[INFO] 左键点击添加顶点")
        print("[INFO] 按 Enter 确认，或关闭窗口完成标注")

        # BGR -> RGB
        color_rgb = cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB)

        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon as MplPolygon
        from matplotlib.collections import PatchCollection

        fig, ax = plt.subplots(figsize=(16, 10))
        ax.imshow(color_rgb)
        ax.set_title(f"标注 Mask（图像尺寸: {color_rgb.shape[1]}x{color_rgb.shape[0]}）\n左键点击添加顶点", fontsize=12)
        ax.set_xlabel("完成后关闭窗口或按 Enter")
        plt.tight_layout()

        points: List[Tuple[float, float]] = []
        poly_patch = None

        def on_click(event):
            if event.inaxes != ax:
                return
            if event.button == 1:  # 左键
                points.append((event.xdata, event.ydata))
                update_plot()

        def update_plot():
            nonlocal poly_patch
            if poly_patch:
                poly_patch.remove()
            if len(points) >= 1:
                pts = np.array(points)
                ax.plot(pts[:, 0], pts[:, 1], 'go-', markersize=8, linewidth=2)
                if len(points) > 2:
                    poly_patch = MplPolygon(pts, closed=True, fill=True,
                                           facecolor='g', alpha=0.3, edgecolor='g', linewidth=2)
                    ax.add_patch(poly_patch)
                ax.set_title(f"已添加 {len(points)} 个顶点，关闭窗口完成标注", fontsize=12)
            fig.canvas.draw()

        def on_key(event):
            if event.key == 'enter':
                plt.close()

        fig.canvas.mpl_connect('button_press_event', on_click)
        fig.canvas.mpl_connect('key_press_event', on_key)

        plt.show()

        if len(points) < 3:
            print("[ERROR] 顶点数量不足（需要至少3个）")
            return None

        polygon = np.array(points, dtype=np.float64)
        print(f"[INFO] 共标注 {len(points)} 个顶点")
        return polygon

    # =============================================================================
    # 工具方法
    # =============================================================================

    def get_frame_info(self, frame_idx: int) -> Dict[str, Any]:
        """获取帧信息。"""
        if frame_idx >= len(self.frames):
            return {}
        frame = self.frames[frame_idx]
        return {
            "frame_id": frame.frame_id,
            "T_base2camera": frame.T_base2camera.tolist(),
            "camera_pos": frame.T_base2camera[:3, 3].tolist(),
        }

    def filter_valid_frames(self, annotations: List[MaskAnnotation]) -> List[MaskAnnotation]:
        """过滤出有效的标注。"""
        return [ann for ann in annotations if ann.valid]

    # =============================================================================
    # 多视角融合（Multi-View Fusion）
    # =============================================================================

    def compute_mask_polygon_multiview(
        self,
        frame_idx: int,
        depth_error_threshold: float = 10.0,
        use_region_avg: bool = True,
        fusion_enabled: bool = True,
    ) -> Tuple[Optional[np.ndarray], bool, str]:
        """计算指定帧的 mask 多边形（多视角融合版本）。

        与 compute_mask_polygon 的区别：
        - 不只用参考帧的种子点，而是收集所有帧投影后的 3D 点
        - 每个 3D 点在当前帧上检查可见性（深度一致性）
        - 只保留在当前帧可见的点，生成更完整的 mask

        Args:
            frame_idx: 帧索引
            depth_error_threshold: 深度误差阈值 (mm)
            use_region_avg: 是否使用区域平均深度修正
            fusion_enabled: 是否启用多视角融合（False 时退化为普通方法）

        Returns:
            (多边形 UV 坐标, 是否有效, 原因)
        """
        if self.mask_3d is None:
            return None, False, "未设置参考 mask"

        if frame_idx >= len(self.frames):
            return None, False, "帧索引超出范围"

        frame = self.frames[frame_idx]
        depth = np.load(frame.depth_path)

        if not fusion_enabled:
            # 退化为普通方法
            return self.compute_mask_polygon(
                frame_idx, depth_error_threshold, use_region_avg
            )

        # ================================================================
        # 多视角融合算法
        # ========================================

        # Step 1: 收集所有帧的 3D 点（从各自的 polygon 投影获取）
        all_points_base = []  # 所有 3D 点（在 base 坐标系）

        for i, f in enumerate(self.frames):
            # 获取该帧的 polygon（先用普通方法）
            polygon_i, valid_i, _ = self.compute_mask_polygon(
                i, depth_error_threshold, use_region_avg
            )
            if not valid_i or polygon_i is None or len(polygon_i) < 3:
                continue

            # 将 polygon 边界点转换为 3D（在各自的相机坐标系）
            depth_i = np.load(f.depth_path)
            points_cam_i = self.uv_to_camera_frame(polygon_i, depth_i)
            points_base_i = self.camera_to_base(points_cam_i, f.T_base2camera)
            all_points_base.append(points_base_i)

            # Step 1b: 对该帧 polygon 内部进行采样，获取更多 3D 点
            # 创建 mask 并采样内部点
            mask_i = np.zeros((self.intrinsics.height, self.intrinsics.width), dtype=np.uint8)
            pts = polygon_i.astype(np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(mask_i, [pts], 255)

            # 找到 mask 内部的像素坐标
            mask_indices = np.where(mask_i > 0)
            if len(mask_indices[0]) > 0:
                # 采样内部点（避免过多点）
                num_samples = min(500, len(mask_indices[0]))
                if num_samples < len(mask_indices[0]):
                    sample_indices = np.random.choice(
                        len(mask_indices[0]), num_samples, replace=False
                    )
                    sampled_u = mask_indices[1][sample_indices]
                    sampled_v = mask_indices[0][sample_indices]
                else:
                    sampled_u = mask_indices[1]
                    sampled_v = mask_indices[0]

                # 将采样的 UV 转换为 3D
                sampled_uv = np.stack([sampled_u, sampled_v], axis=1).astype(np.float64)
                sampled_points_cam = self.uv_to_camera_frame(sampled_uv, depth_i)
                sampled_points_base = self.camera_to_base(sampled_points_cam, f.T_base2camera)
                all_points_base.append(sampled_points_base)

        if not all_points_base:
            return None, False, "没有可用的 3D 点"

        # 合并所有 3D 点
        all_points_base = np.vstack(all_points_base)
        # 去重（基于距离）
        all_points_base = self._deduplicate_points(all_points_base, tolerance=5.0)

        # Step 2: 将所有 3D 点转换到当前帧的相机坐标系
        points_cam = self.base_to_camera(all_points_base, frame.T_base2camera)

        # Step 3: 检查哪些点在当前帧可见
        # 可见条件：在图像边界内 AND 深度与投影一致
        h, w = depth.shape[:2]
        valid_mask = np.zeros(len(points_cam), dtype=bool)

        for idx, (pc, pb) in enumerate(zip(points_cam, all_points_base)):
            # 检查深度是否有效（避免除以零或负数）
            if pc[2] <= 0:
                continue

            u = int(self.intrinsics.fx * pc[0] / pc[2] + self.intrinsics.cx)
            v = int(self.intrinsics.fy * pc[1] / pc[2] + self.intrinsics.cy)

            # 检查图像边界
            if u < self.boundary_margin or u >= w - self.boundary_margin:
                continue
            if v < self.boundary_margin or v >= h - self.boundary_margin:
                continue

            # 检查深度一致性
            d_projected = pc[2]
            d_actual = depth[v, u]

            if d_actual <= 0:
                continue

            depth_error = abs(d_actual - d_projected)
            if depth_error < depth_error_threshold:
                valid_mask[idx] = True

        # Step 4: 用可见点生成 mask
        valid_points_cam = points_cam[valid_mask]
        if len(valid_points_cam) < 3:
            # 如果没有点可见，尝试用普通方法
            return self.compute_mask_polygon(
                frame_idx, depth_error_threshold, use_region_avg
            )

        # 投影可见点到 UV
        uv_visible = self.project_to_uv(valid_points_cam)

        # Step 5: 用凸包生成 polygon
        hull = cv2.convexHull(uv_visible.astype(np.float32))
        polygon = hull.reshape(-1, 2).astype(np.float64)

        # 验证多边形
        valid, reason = self.validate_polygon(polygon, depth)
        return polygon, valid, reason

    def _deduplicate_points(self, points: np.ndarray, tolerance: float = 5.0) -> np.ndarray:
        """基于距离去重点云。

        Args:
            points: Nx3 点云
            tolerance: 距离阈值 (mm)

        Returns:
            去重后的点云
        """
        if len(points) <= 1:
            return points

        # 使用 voxel grid 方式去重
        quantized = np.round(points / tolerance).astype(int)
        _, unique_indices = np.unique(quantized, axis=0, return_index=True)
        return points[unique_indices]

    # =============================================================================
    # 图像块匹配（Patch Match）- 基于深度图
    # =============================================================================

    def set_reference_patch(self, polygon: np.ndarray, frame_idx: int = 0) -> bool:
        """设置参考帧的 patch（首帧手动标注）。

        存储首帧标注区域的深度块和对应的统计特征，用于后续帧的匹配。

        Args:
            polygon: Nx2 UV 坐标数组（首帧上的 mask 边界点）
            frame_idx: 参考帧索引（默认 0）

        Returns:
            是否成功
        """
        if frame_idx >= len(self.frames):
            print(f"[ERROR] 帧索引 {frame_idx} 超出范围")
            return False

        # 加载参考帧深度图
        frame = self.frames[frame_idx]
        depth = np.load(frame.depth_path)

        if depth is None:
            print(f"[ERROR] 无法读取深度图: {frame.depth_path}")
            return False

        # 创建 mask
        h, w = depth.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        pts = polygon.astype(np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [pts], 255)

        # 提取边界框
        x_min, y_min = polygon.min(axis=0).astype(int)
        x_max, y_max = polygon.max(axis=0).astype(int)

        # 扩大边界框（留一些 margin）
        margin = 20
        x_min = max(0, x_min - margin)
        y_min = max(0, y_min - margin)
        x_max = min(w, x_max + margin)
        y_max = min(h, y_max + margin)

        # 裁剪深度块
        self.ref_patch_depth = depth[y_min:y_max, x_min:x_max].astype(np.float32)
        self.ref_patch_mask = mask[y_min:y_max, x_min:x_max]
        self.ref_patch_offset = (x_min, y_min)
        self.ref_polygon = polygon.copy()
        self.ref_frame_idx = frame_idx

        # 计算参考 patch 的深度统计特征
        valid_depth = self.ref_patch_depth[self.ref_patch_mask > 0]
        valid_depth = valid_depth[valid_depth > self.depth_min_mm]

        self.ref_depth_stats = {
            'mean': np.mean(valid_depth) if len(valid_depth) > 0 else 0,
            'std': np.std(valid_depth) if len(valid_depth) > 0 else 0,
            'min': np.min(valid_depth) if len(valid_depth) > 0 else 0,
            'max': np.max(valid_depth) if len(valid_depth) > 0 else 0,
        }

        # 计算深度梯度特征（裂缝的梯度应该比较大）
        depth_smooth = cv2.GaussianBlur(self.ref_patch_depth, (5, 5), 0)
        grad_x = cv2.Sobel(depth_smooth, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(depth_smooth, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(grad_x**2 + grad_y**2)
        self.ref_grad_stats = {
            'mean': np.mean(grad_mag),
            'std': np.std(grad_mag),
        }

        print(f"[INFO] 参考 patch 已设置: 大小={self.ref_patch_depth.shape[:2]}")
        print(f"[INFO] 深度统计: mean={self.ref_depth_stats['mean']:.1f}, std={self.ref_depth_stats['std']:.1f}")
        print(f"[INFO] 梯度统计: mean={self.ref_grad_stats['mean']:.2f}")
        return True

    def compute_mask_polygon_depth_match(
        self,
        frame_idx: int,
        match_threshold: float = 0.5,
        search_window: int = 150,
    ) -> Tuple[Optional[np.ndarray], bool, str]:
        """使用深度图匹配计算指定帧的 mask。

        原理：
            1. 在当前帧的深度图中滑动参考 patch
            2. 使用深度分布相似度（结合均值、标准差、梯度）计算匹配分数
            3. 找到最佳匹配位置
            4. 将匹配位置的 mask 作为当前帧的预测

        Args:
            frame_idx: 帧索引
            match_threshold: 匹配阈值（0-1），低于此值认为匹配失败
            search_window: 搜索窗口大小（像素），从中心扩展搜索

        Returns:
            (多边形 UV 坐标, 是否有效, 原因)
        """
        if not hasattr(self, 'ref_patch_depth') or self.ref_patch_depth is None:
            return None, False, "未设置参考 patch"

        if frame_idx >= len(self.frames):
            return None, False, "帧索引超出范围"

        frame = self.frames[frame_idx]
        depth = np.load(frame.depth_path)

        if depth is None:
            return None, False, "深度图读取失败"

        # 在当前帧中搜索参考 patch
        match_result = self._match_depth_distribution(
            depth, self.ref_patch_depth, search_window
        )

        if match_result is None:
            return None, False, "匹配失败"

        best_u, best_v, score = match_result

        if score < match_threshold:
            return None, False, f"匹配分数 {score:.3f} < {match_threshold}"

        # 计算当前帧中 mask 的位置
        offset_u, offset_v = self.ref_patch_offset
        mask_u = best_u - offset_u
        mask_v = best_v - offset_v

        # 平移 polygon
        if self.ref_polygon is None:
            return None, False, "参考 polygon 不存在"

        delta_u = mask_u
        delta_v = mask_v
        polygon = self.ref_polygon.copy()
        polygon[:, 0] += delta_u
        polygon[:, 1] += delta_v

        # 验证 polygon
        valid, reason = self.validate_polygon(polygon, depth)
        return polygon, valid, reason

    def _match_depth_distribution(
        self,
        depth_image: np.ndarray,
        ref_patch: np.ndarray,
        search_window: int = 150,
    ) -> Optional[Tuple[int, int, float]]:
        """使用深度分布匹配在图像中匹配 patch。

        Args:
            depth_image: 当前帧深度图 (H, W)
            ref_patch: 参考深度 patch (h, w)
            search_window: 搜索窗口大小

        Returns:
            (最佳匹配位置的 UV, 匹配分数) 或 None
        """
        h, w = depth_image.shape[:2]
        ph, pw = ref_patch.shape[:2]

        if ph > h or pw > w:
            return None

        # 计算参考 patch 的掩码区域（避免背景干扰）
        ref_mask = (ref_patch > self.depth_min_mm).astype(np.float32)
        if ref_mask.sum() < 10:
            return None

        # 在中心区域搜索
        center_u = w // 2
        center_v = h // 2

        x_start = max(0, center_u - search_window)
        y_start = max(0, center_v - search_window)
        x_end = min(w - pw, center_u + search_window)
        y_end = min(h - ph, center_v + search_window)

        if x_end <= x_start or y_end <= y_start:
            x_start, y_start = 0, 0
            x_end, y_end = w - pw, h - ph

        best_score = -1
        best_u, best_v = center_u, center_v

        # 预计算参考深度统计
        ref_mean = np.mean(ref_patch[ref_patch > self.depth_min_mm])
        ref_std = np.std(ref_patch[ref_patch > self.depth_min_mm])

        # 滑动窗口搜索（大步长）
        step = 10
        for y in range(y_start, y_end + 1, step):
            for x in range(x_start, x_end + 1, step):
                roi = depth_image[y:y + ph, x:x + pw]

                # 计算 ROI 的深度统计
                roi_valid = roi[roi > self.depth_min_mm]
                if len(roi_valid) < 10:
                    continue

                roi_mean = np.mean(roi_valid)
                roi_std = np.std(roi_valid)

                # 计算相似度（使用归一化距离）
                mean_diff = abs(ref_mean - roi_mean) / (ref_mean + 1e-6)
                std_diff = abs(ref_std - roi_std) / (ref_std + 1e-6)
                score = 1.0 - min(1.0, (mean_diff + std_diff) / 2)

                if score > best_score:
                    best_score = score
                    best_u, best_v = x, y

        # 精细搜索
        for y in range(max(y_start, best_v - 20), min(y_end + 1, best_v + 20), 5):
            for x in range(max(x_start, best_u - 20), min(x_end + 1, best_u + 20), 5):
                roi = depth_image[y:y + ph, x:x + pw]
                roi_valid = roi[roi > self.depth_min_mm]
                if len(roi_valid) < 10:
                    continue

                roi_mean = np.mean(roi_valid)
                roi_std = np.std(roi_valid)

                mean_diff = abs(ref_mean - roi_mean) / (ref_mean + 1e-6)
                std_diff = abs(ref_std - roi_std) / (ref_std + 1e-6)
                score = 1.0 - min(1.0, (mean_diff + std_diff) / 2)

                if score > best_score:
                    best_score = score
                    best_u, best_v = x, y

        return best_u, best_v, best_score
