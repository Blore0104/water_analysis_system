"""物理反射率定标与 Sentinel-2 SCL / Landsat QA_PIXEL / 启发式云掩膜。"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.ndimage import binary_dilation

# Sentinel-2 L2A SCL 需剔除类别：0 无数据, 1 饱和/缺陷, 3 云影, 8 中概率云, 9 高概率云, 10 薄卷云, 11 雪冰
S2_SCL_EXCLUDE_DEFAULT = (0, 1, 3, 8, 9, 10, 11)
# Landsat Collection 2 QA_PIXEL 需剔除位：0 fill, 1 dilated cloud, 2 cirrus, 3 cloud, 4 cloud shadow, 5 snow
_QA_EXCLUDE_BITS = 0b111111


def calibrate_raw_array(
    raw: np.ndarray,
    calib_mode: str,
    dtype_str: Optional[str] = None,
    boa_offset: float = 0.0,
    nodata: Optional[float] = None,
) -> np.ndarray:
    """
    将 DN 转为 float32 反射率 [0, 1]；NoData 位置填 np.nan。
    raw 形状任意 (H,W) 或 (C,H,W)。
    """
    raw_arr = np.asarray(raw, dtype=np.float32)
    arr = raw_arr.copy()
    # NoData 必须在定标/分位数/最大值归一化之前置为 NaN，避免 -9999/黑边污染统计
    if nodata is not None:
        arr[np.isclose(raw_arr, float(nodata), equal_nan=False)] = np.nan
    mode = str(calib_mode or "uncalibrated")
    with np.errstate(invalid="ignore", divide="ignore"):
        if mode == "landsat_c2_sr":
            rho = arr * 2.75e-5 - 0.2
        elif mode == "s2_boa_10000":
            rho = (arr + float(boa_offset)) / 10000.0
        elif mode == "uint8_norm":
            rho = arr / 255.0
        elif mode == "float01":
            rho = arr
        elif mode == "empirical_quantile":
            rho = arr.copy()
            sample = rho[np.isfinite(rho)]
            if sample.size > 16:
                lo, hi = np.percentile(sample, [2, 98])
                if hi > lo:
                    rho = (rho - lo) / (hi - lo)
        else:
            # 未定标：仅按 dtype 上限缩放用于特征计算，明确标记 calib_mode=uncalibrated
            if dtype_str and dtype_str.startswith("uint"):
                maxv = float(np.iinfo(np.dtype(dtype_str)).max)
                rho = arr / max(maxv, 1.0)
            else:
                finite = np.isfinite(arr)
                maxv = float(np.nanmax(np.abs(arr[finite]))) if finite.any() else 1.0
                rho = arr / maxv if maxv > 0 else arr
    rho = np.where(np.isfinite(rho), np.clip(rho, 0.0, 1.0), np.nan).astype(np.float32)
    return rho


def dilute_cloud_mask(mask: np.ndarray, buffer_pixels: int = 2) -> np.ndarray:
    if mask is None or mask.size == 0:
        return np.zeros((0, 0), dtype=bool)
    m = mask.astype(bool)
    if buffer_pixels and buffer_pixels > 0:
        m = binary_dilation(m, iterations=int(buffer_pixels))
    return m


def cloud_mask_from_scl(
    scl: np.ndarray,
    exclude_classes: Sequence[int] = S2_SCL_EXCLUDE_DEFAULT,
    buffer_pixels: int = 2,
) -> np.ndarray:
    excl = np.isin(np.asarray(scl), np.asarray(list(exclude_classes), dtype=np.asarray(scl).dtype))
    return dilute_cloud_mask(excl, buffer_pixels)


def cloud_mask_from_qa_pixel(qa: np.ndarray, buffer_pixels: int = 2) -> np.ndarray:
    q = np.asarray(qa).astype(np.uint16, copy=False)
    bad = (q & np.uint16(_QA_EXCLUDE_BITS)) != 0
    return dilute_cloud_mask(bad, buffer_pixels)


def cloud_mask_heuristic(
    reflectance: np.ndarray,
    profile,
    buffer_pixels: int = 2,
) -> np.ndarray:
    """
    无 SCL/QA 时，用亮度 + 蓝波段高亮白斑检测云/雪估计掩膜。
    reflectance 形状 (C,H,W)。
    """
    arr = np.asarray(reflectance, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    C = arr.shape[0]
    if C == 0:
        return np.zeros(arr.shape[-2:], dtype=bool)
    # 尝试按 BandProfile 取可见光通道（read_reflectance 的波段顺序由调用方决定）
    idx = [i for i in range(C)]
    rgb = arr[: min(3, C)]
    brightness = np.nanmean(rgb, axis=0)
    blue = arr[0]
    if C >= 3:
        blue = arr[2] if arr.shape[0] >= 3 else arr[0]
    if C >= 3:
        # 调用方传入顺序约定为 [R, G, B, ...] 时 blue=arr[2]
        blue = arr[2]
        green = arr[1]
        red = arr[0]
        # 高亮且偏白/偏蓝的像元视为云雪
        cloud = (brightness > 0.72) & (blue > 0.65) & (red > 0.55) & (np.abs(blue - green) < 0.25)
    elif C == 2:
        cloud = (brightness > 0.72) & (blue > 0.65)
    else:
        cloud = brightness > 0.80
    cloud = np.nan_to_num(cloud, nan=False).astype(bool)
    return dilute_cloud_mask(cloud, buffer_pixels)


class RadiometricPreprocessor:
    """物理反射率定标 + 云/云影/有效像元掩膜。"""

    def __init__(
        self,
        calib_mode: str = "auto",
        enable_cloud_mask: bool = True,
        s2_scl_exclude_classes: Sequence[int] = S2_SCL_EXCLUDE_DEFAULT,
        cloud_buffer_pixels: int = 2,
        boa_offset: float = 0.0,
    ):
        self.calib_mode = calib_mode
        self.enable_cloud_mask = bool(enable_cloud_mask)
        self.s2_scl_exclude_classes = tuple(s2_scl_exclude_classes)
        self.cloud_buffer_pixels = int(cloud_buffer_pixels)
        self.boa_offset = float(boa_offset)

    def calibrate(self, raw: np.ndarray, calib_mode: Optional[str] = None,
                  dtype_str: Optional[str] = None, nodata: Optional[float] = None) -> np.ndarray:
        mode = calib_mode or self.calib_mode
        if mode == "auto":
            mode = "uncalibrated"
        return calibrate_raw_array(raw, mode, dtype_str=dtype_str, boa_offset=self.boa_offset, nodata=nodata)

    def scl_mask(self, scl: np.ndarray) -> np.ndarray:
        return cloud_mask_from_scl(scl, self.s2_scl_exclude_classes, self.cloud_buffer_pixels)

    def qa_pixel_mask(self, qa: np.ndarray) -> np.ndarray:
        return cloud_mask_from_qa_pixel(qa, self.cloud_buffer_pixels)

    def heuristic_mask(self, reflectance: np.ndarray, profile) -> np.ndarray:
        return cloud_mask_heuristic(reflectance, profile, self.cloud_buffer_pixels)
