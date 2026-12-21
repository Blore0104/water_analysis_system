"""
Predictor (GeoTiledPredictor)

负责：
1. 读取配置并管理 YOLO 检测器
2. 小图直接推理；大尺寸 GeoTIFF 自动采用 rasterio.windows 分块滑窗切片推理（Geo-SAHI 思路），
   避免整图缩放到 imgsz=960 导致小目标漏检，同时避免整图读入引发内存 OOM
3. 跨切片同类 NMS + IoS 嵌套框抑制，输出原图像素坐标系的 DetectionResult 列表
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

from src.utils.config import Config
from src.detection.detector import Detector
from src.detection.result import DetectionResult

logger = logging.getLogger("WaterAnalysis")


def _compute_global_stretch(src, bands: Tuple[int, int, int], max_sample: int = 1024):
    """对非 uint8 多光谱影像在缩略图上计算全局 2%~98% 分位拉伸参数，保证所有切片亮度一致"""
    scale = min(1.0, max_sample / max(src.width, src.height))
    out_h = max(1, int(src.height * scale))
    out_w = max(1, int(src.width * scale))
    lo_vals, hi_vals = [], []
    for b in bands:
        arr = src.read(b, out_shape=(out_h, out_w)).astype(np.float32)
        valid = arr[arr > 0]
        if valid.size < 16:
            valid = arr.ravel()
        lo, hi = np.percentile(valid, [2, 98])
        if hi <= lo:
            lo, hi = float(arr.min()), float(arr.max())
        if hi <= lo:
            hi = lo + 1.0
        lo_vals.append(float(lo))
        hi_vals.append(float(hi))
    return lo_vals, hi_vals


def _to_uint8_rgb(rgb: np.ndarray, stretch_params=None) -> np.ndarray:
    """将 (H, W, 3) 影像数组转为 uint8"""
    if rgb.dtype == np.uint8:
        return rgb
    out = np.empty(rgb.shape, dtype=np.uint8)
    for c in range(3):
        ch = rgb[:, :, c].astype(np.float32)
        if stretch_params is not None:
            lo, hi = stretch_params[0][c], stretch_params[1][c]
        else:
            valid = ch[ch > 0]
            if valid.size >= 16:
                lo, hi = np.percentile(valid, [2, 98])
            else:
                lo, hi = float(ch.min()), float(ch.max())
            if hi <= lo:
                hi = lo + 1.0
        scaled = np.clip((ch - lo) / (hi - lo), 0.0, 1.0) * 255.0
        out[:, :, c] = scaled.astype(np.uint8)
    return out


def _detect_rgb_and_alpha_bands(src) -> Tuple[Tuple[int, int, int], Optional[int]]:
    """识别影像 RGB 三个波段索引 (1-based) 与可选 Alpha 波段"""
    from rasterio.enums import ColorInterp

    r_idx = g_idx = b_idx = alpha_idx = None
    for idx, ci in enumerate(src.colorinterp, start=1):
        if ci == ColorInterp.red:
            r_idx = idx
        elif ci == ColorInterp.green:
            g_idx = idx
        elif ci == ColorInterp.blue:
            b_idx = idx
        elif ci == ColorInterp.alpha:
            alpha_idx = idx

    if r_idx and g_idx and b_idx:
        rgb_bands = (r_idx, g_idx, b_idx)
    elif src.count >= 3:
        # Sentinel-2 6波段通常为 B02(蓝), B03(绿), B04(红) 或常规 R, G, B；默认取 (1,2,3)
        rgb_bands = (1, 2, 3)
    else:
        rgb_bands = (1, 1, 1)

    return rgb_bands, alpha_idx


def _merge_tiled_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_thresh: float = 0.45,
    ios_thresh: float = 0.65,
) -> List[int]:
    """
    跨切片同类检测框融合与去重：
    结合标准 IoU NMS 与 IoS (交集 / 较小框面积) 抑制被切片边界切断的碎片框。
    """
    if len(boxes) == 0:
        return []

    keep_indices: List[int] = []
    unique_classes = np.unique(class_ids)

    for cls_id in unique_classes:
        cls_mask = np.where(class_ids == cls_id)[0]
        cls_boxes = boxes[cls_mask]
        cls_scores = scores[cls_mask]

        order = np.argsort(-cls_scores)
        areas = np.maximum(0.0, cls_boxes[:, 2] - cls_boxes[:, 0]) * np.maximum(
            0.0, cls_boxes[:, 3] - cls_boxes[:, 1]
        )

        suppressed = np.zeros(len(order), dtype=bool)
        for i in range(len(order)):
            if suppressed[i]:
                continue
            idx_i = order[i]
            keep_indices.append(int(cls_mask[idx_i]))

            if i == len(order) - 1:
                break

            rest = order[i + 1 :]
            active_mask = ~suppressed[i + 1 :]
            if not np.any(active_mask):
                break
            cand = rest[active_mask]

            xx1 = np.maximum(cls_boxes[idx_i, 0], cls_boxes[cand, 0])
            yy1 = np.maximum(cls_boxes[idx_i, 1], cls_boxes[cand, 1])
            xx2 = np.minimum(cls_boxes[idx_i, 2], cls_boxes[cand, 2])
            yy2 = np.minimum(cls_boxes[idx_i, 3], cls_boxes[cand, 3])

            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            union = areas[idx_i] + areas[cand] - inter + 1e-6
            min_area = np.minimum(areas[idx_i], areas[cand]) + 1e-6

            iou = inter / union
            ios = inter / min_area

            to_suppress = (iou >= iou_thresh) | (ios >= ios_thresh)
            rest_positions = np.where(active_mask)[0] + (i + 1)
            suppressed[rest_positions[to_suppress]] = True

    return keep_indices


class Predictor:
    """支持 GeoTIFF 分块滑窗切片推理（Geo-SAHI）与整图推理的 YOLO 预测器"""

    def __init__(self, model_path: Optional[str] = None):
        self.cfg = Config()
        model = model_path if model_path else self.cfg.get("model", "path", default="models/best.pt")
        self.model_path = str(model)
        self.detector = Detector(self.model_path)
        self.names = self.detector.model.names

    def predict(
        self,
        image_path: str,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        use_slicing: Optional[bool] = None,
        slice_size: Optional[int] = None,
        overlap_ratio: Optional[float] = None,
    ) -> List[DetectionResult]:
        """
        对影像执行 YOLO 检测：
        - 影像尺寸大于 slice_trigger_size 且启用切片时，自动走分块滑窗推理（零缩放损失 + 低内存）
        - 否则直接整图推理
        """
        import rasterio

        image_name = Path(image_path).name
        imgsz = int(self.cfg.get("detect", "imgsz", default=960))
        conf_val = float(conf if conf is not None else self.cfg.get("detect", "conf", default=0.35))
        iou_val = float(iou if iou is not None else self.cfg.get("detect", "iou", default=0.45))
        device = self.cfg.get("detect", "device", default=0)
        if isinstance(device, int) and not torch.cuda.is_available():
            device = "cpu"

        slicing_enabled = (
            bool(use_slicing)
            if use_slicing is not None
            else bool(self.cfg.get("detect", "use_slicing", default=True))
        )
        trigger_size = int(self.cfg.get("detect", "slice_trigger_size", default=1280))
        tile_size = int(slice_size or self.cfg.get("detect", "slice_size", default=imgsz))
        overlap = float(
            overlap_ratio if overlap_ratio is not None else self.cfg.get("detect", "overlap_ratio", default=0.20)
        )
        batch_size = int(self.cfg.get("detect", "batch_size", default=4))
        merge_iou = float(self.cfg.get("detect", "merge_iou", default=0.45))
        merge_ios = float(self.cfg.get("detect", "merge_ios", default=0.65))

        with rasterio.open(image_path) as src:
            w, h = src.width, src.height
            use_tiled = slicing_enabled and max(w, h) > trigger_size

            if not use_tiled:
                logger.info(f"YOLO 整图推理: {image_name} ({w}x{h}, conf={conf_val})")
                rgb = self._read_full_rgb(src)
                results = self.detector.predict(
                    rgb, imgsz=imgsz, conf=conf_val, iou=iou_val, device=device
                )
                return self._parse_single_result(results[0], image_name)

            logger.info(
                f"YOLO 分块滑窗推理(Geo-SAHI): {image_name} ({w}x{h}, "
                f"tile={tile_size}, overlap={overlap:.0%}, batch={batch_size}, conf={conf_val})"
            )
            return self._predict_tiled(
                src=src,
                image_name=image_name,
                tile_size=tile_size,
                overlap=overlap,
                batch_size=batch_size,
                imgsz=imgsz,
                conf=conf_val,
                iou=iou_val,
                device=device,
                merge_iou=merge_iou,
                merge_ios=merge_ios,
            )

    def _read_full_rgb(self, src) -> np.ndarray:
        rgb_bands, _ = _detect_rgb_and_alpha_bands(src)
        rgb = np.stack([src.read(b) for b in rgb_bands], axis=-1)
        return _to_uint8_rgb(rgb)

    def _parse_single_result(self, result, image_name: str) -> List[DetectionResult]:
        detections: List[DetectionResult] = []
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return detections
        for b in boxes:
            class_id = int(b.cls)
            confidence = float(b.conf)
            bbox = b.xyxy.cpu().numpy()[0].tolist()
            class_name = str(self.names.get(class_id, class_id))
            detections.append(
                DetectionResult(
                    image_name=image_name,
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    pixel_bbox=bbox,
                )
            )
        return detections

    def _predict_tiled(
        self,
        src,
        image_name: str,
        tile_size: int,
        overlap: float,
        batch_size: int,
        imgsz: int,
        conf: float,
        iou: float,
        device,
        merge_iou: float,
        merge_ios: float,
    ) -> List[DetectionResult]:
        from rasterio.windows import Window

        w, h = src.width, src.height
        rgb_bands, alpha_idx = _detect_rgb_and_alpha_bands(src)
        stretch_params = None
        if src.dtypes[rgb_bands[0] - 1] != "uint8":
            stretch_params = _compute_global_stretch(src, rgb_bands)

        step = max(1, int(tile_size * (1.0 - overlap)))
        xs = list(range(0, max(1, w - tile_size + 1), step))
        if not xs or xs[-1] + tile_size < w:
            xs.append(max(0, w - tile_size))
        ys = list(range(0, max(1, h - tile_size + 1), step))
        if not ys or ys[-1] + tile_size < h:
            ys.append(max(0, h - tile_size))

        all_boxes = []
        all_scores = []
        all_cls = []

        batch_imgs: List[np.ndarray] = []
        batch_offsets: List[Tuple[int, int]] = []
        total_tiles = len(xs) * len(ys)
        processed_tiles = 0
        skipped_tiles = 0

        def _flush_batch():
            if not batch_imgs:
                return
            results = self.detector.predict(
                batch_imgs, imgsz=imgsz, conf=conf, iou=iou, device=device
            )
            for res, (x_off, y_off) in zip(results, batch_offsets):
                if res.boxes is None or len(res.boxes) == 0:
                    continue
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                xyxy[:, [0, 2]] += x_off
                xyxy[:, [1, 3]] += y_off
                # 裁剪到影像有效范围
                xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0, w)
                xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0, h)
                all_boxes.append(xyxy)
                all_scores.append(confs)
                all_cls.append(clss)
            batch_imgs.clear()
            batch_offsets.clear()

        for y0 in ys:
            win_h = min(tile_size, h - y0)
            for x0 in xs:
                win_w = min(tile_size, w - x0)
                win = Window(x0, y0, win_w, win_h)

                # 先检查 Alpha / 有效区域，空白切片直接跳过
                if alpha_idx is not None:
                    alpha_patch = src.read(alpha_idx, window=win)
                    if np.mean(alpha_patch > 0) < 0.02:
                        skipped_tiles += 1
                        continue

                rgb_patch = np.stack([src.read(b, window=win) for b in rgb_bands], axis=-1)
                if alpha_idx is None and np.mean(rgb_patch > 0) < 0.02:
                    skipped_tiles += 1
                    continue

                rgb_u8 = _to_uint8_rgb(rgb_patch, stretch_params=stretch_params)
                batch_imgs.append(rgb_u8)
                batch_offsets.append((x0, y0))
                processed_tiles += 1

                if len(batch_imgs) >= batch_size:
                    _flush_batch()

        _flush_batch()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if not all_boxes:
            logger.info(f"切片推理完成: 有效切片 {processed_tiles}/{total_tiles} (跳过空白 {skipped_tiles}), 检出 0 个目标")
            return []

        boxes_cat = np.concatenate(all_boxes, axis=0)
        scores_cat = np.concatenate(all_scores, axis=0)
        cls_cat = np.concatenate(all_cls, axis=0)

        keep = _merge_tiled_boxes(
            boxes_cat, scores_cat, cls_cat, iou_thresh=merge_iou, ios_thresh=merge_ios
        )
        logger.info(
            f"切片推理完成: 有效切片 {processed_tiles}/{total_tiles} (跳过空白 {skipped_tiles}), "
            f"原始框 {len(boxes_cat)} → 融合后 {len(keep)} 个目标"
        )

        detections: List[DetectionResult] = []
        for idx in keep:
            class_id = int(cls_cat[idx])
            detections.append(
                DetectionResult(
                    image_name=image_name,
                    class_id=class_id,
                    class_name=str(self.names.get(class_id, class_id)),
                    confidence=float(scores_cat[idx]),
                    pixel_bbox=boxes_cat[idx].tolist(),
                )
            )
        return detections
