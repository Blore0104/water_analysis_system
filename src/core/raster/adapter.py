"""栅格数据适配器与波段能力契约（Commit 2 定稿版）。

统一封装多源影像的波段探测、物理反射率定标、云/云影有效掩膜、
真彩色显示与窗口读取；旧算法模块保持原样不删改。
"""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterator, List, Optional, Sequence, Tuple

from src.core.geo.env import configure_proj_data

configure_proj_data()

import numpy as np
import rasterio
from rasterio import features
from rasterio.enums import ColorInterp, Resampling
from rasterio.warp import transform_geom
from rasterio.windows import Window
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union

S2_SCL_EXCLUDE_DEFAULT = (0, 1, 3, 8, 9, 10, 11)


class MissingCRSError(ValueError):
    """影像缺少 CRS：注册阶段直接拒绝，禁止把像素当米。"""


@dataclass(frozen=True)
class BandProfile:
    """影像波段能力描述（波段索引为 1-based，None 表示不存在）。"""

    red: Optional[int] = None
    green: Optional[int] = None
    blue: Optional[int] = None
    nir: Optional[int] = None
    swir1: Optional[int] = None
    swir2: Optional[int] = None
    scl: Optional[int] = None          # Sentinel-2 L2A 场景分类云掩膜波段（最邻近）
    qa_pixel: Optional[int] = None     # Landsat Collection 2 QA_PIXEL 波段
    alpha: Optional[int] = None
    sensor: str = "unknown"            # sentinel2_l2a / landsat_c2l2 / gf_ms / rgb_ortho / unknown
    band_source: str = "description"   # description / colorinterp / default_order
    calib_mode: str = "auto"           # s2_boa_10000 / landsat_c2_sr / empirical_quantile / uint8_norm / float01 / uncalibrated
    gsd_m: Optional[float] = None
    crs_wkt: Optional[str] = None
    acquired_at: Optional[str] = None

    @property
    def sensor_hint(self) -> str:
        """兼容 Commit 1 的旧字段别名。"""
        legacy = {"sentinel2_l2a": "sentinel2", "landsat_c2l2": "landsat", "gf_ms": "gf"}
        return legacy.get(self.sensor, self.sensor)

    @property
    def is_multispectral(self) -> bool:
        return self.green is not None and (self.nir is not None or self.swir1 is not None)

    @property
    def supports_ndwi(self) -> bool:
        return self.green is not None and self.nir is not None

    @property
    def supports_mndwi(self) -> bool:
        return self.green is not None and self.swir1 is not None

    @property
    def supports_awei_nsh(self) -> bool:
        return all(b is not None for b in (self.green, self.nir, self.swir1, self.swir2))

    @property
    def supports_awei_sh(self) -> bool:
        return all(b is not None for b in (self.blue, self.green, self.nir, self.swir1, self.swir2))

    @property
    def supports_awei(self) -> bool:
        return self.supports_awei_sh


@dataclass
class ImageRecord:
    """影像数据管理记录契约（持久化至本地 image_catalog.sqlite）。"""

    image_id: str
    path: str
    sha256: str
    format: str
    crs: str
    gsd_m: float
    width: int
    height: int
    band_count: int
    band_profile: BandProfile
    valid_footprint_wkt: str
    valid_pixel_ratio: float
    cloud_ratio: Optional[float]
    cloud_source: str
    nodata: Optional[float]
    image_time: str
    image_time_source: str
    sensor: str = "unknown"
    warnings: List[str] = field(default_factory=list)


def _detect_from_descriptions(descs: Sequence[str]) -> dict:
    bands = {
        "red": None,
        "green": None,
        "blue": None,
        "nir": None,
        "swir1": None,
        "swir2": None,
        "scl": None,
        "qa_pixel": None,
        "alpha": None,
    }
    if not any(descs):
        return bands

    has_s2_b8 = any(re.search(r"(^|[^a-z0-9])b0?8a?($|[^a-z0-9])|nir08", d) for d in descs)
    has_l8_sr = (
        any(re.search(r"sr_b[2-7]|(^|[^a-z0-9])b0?5($|[^a-z0-9])", d) for d in descs)
        and not has_s2_b8
    )
    nir_b8a = None
    for i, d in enumerate(descs, start=1):
        if not d:
            continue
        if re.search(r"qa_pixel|pixel_qa|qa_pix", d):
            bands["qa_pixel"] = bands["qa_pixel"] or i
        elif re.search(r"(^|[^a-z0-9])scl($|[^a-z0-9])|scene.?classification", d):
            bands["scl"] = bands["scl"] or i
        elif re.search(r"alpha|mask|qa_pixel", d):
            bands["alpha"] = bands["alpha"] or i
        elif re.search(r"swir2|swir_2|swir22|(^|[^a-z0-9])b12($|[^a-z0-9])", d) or (
            has_l8_sr and re.search(r"(^|[^a-z0-9])(sr_)?b0?7($|[^a-z0-9])", d)
        ):
            bands["swir2"] = bands["swir2"] or i
        elif re.search(r"swir1|swir_1|swir16|(^|[^a-z0-9])b11($|[^a-z0-9])", d) or (
            has_l8_sr and re.search(r"(^|[^a-z0-9])(sr_)?b0?6($|[^a-z0-9])", d)
        ):
            bands["swir1"] = bands["swir1"] or i
        elif re.search(r"nir|(^|[^a-z0-9])b0?8($|[^a-z0-9])|nir08", d) or (
            has_l8_sr and re.search(r"(^|[^a-z0-9])(sr_)?b0?5($|[^a-z0-9])", d)
        ):
            bands["nir"] = bands["nir"] or i
        elif re.search(r"(^|[^a-z0-9])b0?8a($|[^a-z0-9])", d):
            # B8A（红边窄 NIR）仅作为 B8 缺失时的回退，避免抢占真正的 B8
            nir_b8a = nir_b8a or i
        elif re.search(r"red|(^|[^a-z0-9])(sr_)?b0?4($|[^a-z0-9])", d) and (
            "edge" not in d and "infra" not in d
        ):
            bands["red"] = bands["red"] or i
        elif re.search(r"green|grn|(^|[^a-z0-9])(sr_)?b0?3($|[^a-z0-9])", d):
            bands["green"] = bands["green"] or i
        elif re.search(r"blue|blu|(^|[^a-z0-9])(sr_)?b0?2($|[^a-z0-9])", d):
            bands["blue"] = bands["blue"] or i
    if bands["nir"] is None and nir_b8a is not None:
        bands["nir"] = nir_b8a
    return bands


def _detect_sensor(
    descs: Sequence[str],
    bands: dict,
    band_count: int = 0,
    is_sat_dtype: bool = False,
) -> str:
    joined = " ".join(descs)
    if "landsat" in joined or re.search(r"sr_b\d", joined) or bands.get("qa_pixel") is not None:
        return "landsat_c2l2"
    # 兼容带/不带前导零的 Sentinel-2 波段名（B2/B02、B8/B08/B8A）
    has_s2_tokens = (
        bool(re.search(r"(^|[^a-z0-9])b0?2($|[^a-z0-9])", joined))
        and bool(re.search(r"(^|[^a-z0-9])b0?8a?($|[^a-z0-9])", joined))
    )
    if "sentinel" in joined or has_s2_tokens or bands.get("scl") is not None:
        return "sentinel2_l2a"
    # 无波段描述的标准 12/13 波段 Sentinel-2 切片（如 Sen1Floods11 13 波段）
    if (
        is_sat_dtype
        and band_count in (12, 13)
        and bands.get("blue") == 2
        and bands.get("green") == 3
        and bands.get("red") == 4
        and bands.get("nir") == 8
        and bands.get("swir1") in (11, 12)
    ):
        return "sentinel2_l2a"
    if "gaofen" in joined or re.search(r"\bgf[-_]?\d", joined):
        return "gf_ms"
    has_rgb = all(bands.get(k) is not None for k in ("red", "green", "blue"))
    if has_rgb and bands.get("nir") is None and bands.get("swir1") is None:
        return "rgb_ortho"
    return "unknown"


def _detect_calib_mode(src, sensor: str) -> str:
    dtype = str(src.dtypes[0]) if src.dtypes else ""
    if dtype == "uint8":
        return "uint8_norm"
    if sensor == "sentinel2_l2a" and dtype in ("int16", "uint16"):
        return "s2_boa_10000"
    if sensor == "landsat_c2l2" and dtype in ("int16", "uint16"):
        return "landsat_c2_sr"
    if dtype in ("float32", "float64"):
        try:
            sample = src.read(1, window=((0, min(256, src.height)), (0, min(256, src.width))))
            if sample.size and float(np.nanmax(sample)) <= 1.5 and float(np.nanmin(sample)) >= -0.01:
                return "float01"
        except Exception:
            pass
        return "uncalibrated"
    return "uncalibrated"


def _compute_gsd_m(src) -> Optional[float]:
    if src.crs is None:
        return None
    try:
        xres = abs(float(src.transform.a))
        yres = abs(float(src.transform.e))
    except Exception:
        return None
    if xres <= 0 or yres <= 0:
        return None
    if src.crs.is_geographic:
        lat_c = 0.5 * (src.bounds.bottom + src.bounds.top)
        lon_m = xres * 111320.0 * max(math.cos(math.radians(lat_c)), 1e-6)
        lat_m = yres * 110574.0
        return round(math.sqrt(lon_m * lat_m), 4)
    try:
        from pyproj import CRS

        factor = abs(CRS.from_user_input(src.crs).axis_info[0].unit_conversion_factor) or 1.0
    except Exception:
        factor = 1.0
    return round(math.sqrt(xres * yres) * factor, 4)


def detect_band_profile(src) -> BandProfile:
    """从已打开的 rasterio 数据集探测 BandProfile（描述 → ColorInterp → 采样判别）。"""
    descriptions = [str(d or "").strip().lower() for d in (src.descriptions or ())]
    bands = _detect_from_descriptions(descriptions)
    assigned = {v for v in bands.values() if v is not None}

    # Tier 2: ColorInterp 补全标准 RGB / Alpha
    interp_to_key = {
        ColorInterp.red: "red",
        ColorInterp.green: "green",
        ColorInterp.blue: "blue",
        ColorInterp.alpha: "alpha",
    }
    tier2_used = False
    undefined = []
    for idx, ci in enumerate(src.colorinterp, start=1):
        if idx in assigned:
            continue
        key = interp_to_key.get(ci)
        if key is not None and bands[key] is None:
            bands[key] = idx
            assigned.add(idx)
            tier2_used = True
        elif ci in (ColorInterp.undefined, ColorInterp.gray):
            # 单波段 gray 在无描述多波段卫星切片中常作为 B1（如 Sen1Floods11 13 波段）
            undefined.append(idx)

    # Tier 3: 未标记波段，采样区分二值 Alpha 与连续多光谱
    tier3_used = False
    sample_h = min(1024, src.height)
    sample_w = min(1024, src.width)
    non_alpha = []
    for idx in undefined:
        arr = src.read(idx, window=((0, sample_h), (0, sample_w)))
        uniq = np.unique(arr)
        is_alpha_like = (
            src.dtypes[idx - 1] == "uint8"
            and len(uniq) <= 2
            and all(int(v) in (0, 1, 254, 255) for v in uniq)
        )
        if is_alpha_like and bands["alpha"] is None:
            bands["alpha"] = idx
            tier3_used = True
        else:
            non_alpha.append(idx)

    has_rgb = all(bands[k] is not None for k in ("red", "green", "blue"))
    is_sat_dtype = any(dt != "uint8" for dt in src.dtypes)
    if has_rgb:
        for k in ("nir", "swir1", "swir2"):
            if bands[k] is None and non_alpha:
                bands[k] = non_alpha.pop(0)
                tier3_used = True
    elif len(non_alpha) == 13 and is_sat_dtype:
        # Sentinel-2 L1C 13 波段标准顺序 (B1,B2,B3,B4,B5,B6,B7,B8,B8A,B9,B10,B11,B12)，
        # 常见于无波段描述的 Sen1Floods11 切片；按 1-based 波段号映射：2/3/4/8/12/13
        s2_map = {"blue": 1, "green": 2, "red": 3, "nir": 7, "swir1": 11, "swir2": 12}
        for k, pos in s2_map.items():
            if bands[k] is None and pos < len(non_alpha):
                bands[k] = non_alpha[pos]
                tier3_used = True
    elif len(non_alpha) == 12 and is_sat_dtype:
        # Sentinel-2 L2A 12 波段标准顺序 (B1..B8,B8A,B9,B11,B12，无 B10)
        # 1-based 波段号：2/3/4/8/11/12
        s2_map = {"blue": 1, "green": 2, "red": 3, "nir": 7, "swir1": 10, "swir2": 11}
        for k, pos in s2_map.items():
            if bands[k] is None and pos < len(non_alpha):
                bands[k] = non_alpha[pos]
                tier3_used = True
    elif len(non_alpha) >= 4:
        order = (
            ["blue", "green", "red", "nir", "swir1", "swir2"]
            if is_sat_dtype
            else ["red", "green", "blue", "nir", "swir1", "swir2"]
        )
        for k in order:
            if bands[k] is None and non_alpha:
                bands[k] = non_alpha.pop(0)
                tier3_used = True
    elif len(non_alpha) == 3:
        for k in ("red", "green", "blue"):
            if bands[k] is None and non_alpha:
                bands[k] = non_alpha.pop(0)
                tier3_used = True

    desc_used = bool(any(descriptions)) and (bool(assigned) or any(descriptions))
    if desc_used:
        band_source = "description"
    elif tier2_used:
        band_source = "colorinterp"
    else:
        band_source = "default_order"

    sensor = _detect_sensor(
        descriptions, bands, band_count=int(src.count), is_sat_dtype=is_sat_dtype
    )
    calib_mode = _detect_calib_mode(src, sensor)

    return BandProfile(
        red=bands["red"],
        green=bands["green"],
        blue=bands["blue"],
        nir=bands["nir"],
        swir1=bands["swir1"],
        swir2=bands["swir2"],
        scl=bands["scl"],
        qa_pixel=bands["qa_pixel"],
        alpha=bands["alpha"],
        sensor=sensor,
        band_source=band_source,
        calib_mode=calib_mode,
        gsd_m=_compute_gsd_m(src),
        crs_wkt=src.crs.to_wkt() if src.crs is not None else None,
        acquired_at=None,
    )


def compute_tile_windows(
    width: int, height: int, tile_size: int = 1024, overlap: int = 128
) -> list:
    """覆盖整幅影像的切片窗口列表，元素 (x0, y0, x1, y1) 像素坐标（右下不含）。"""
    width, height = int(width), int(height)
    tile_size, overlap = int(tile_size), int(overlap)
    if width <= 0 or height <= 0:
        return []
    if tile_size <= 0:
        raise ValueError("tile_size must be > 0")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError("overlap must satisfy 0 <= overlap < tile_size")
    step = tile_size - overlap

    def _starts(length: int) -> list:
        if length <= tile_size:
            return [0]
        vals = list(range(0, length - tile_size + 1, step))
        if vals[-1] + tile_size < length:
            vals.append(length - tile_size)
        return vals

    return [
        (x, y, min(x + tile_size, width), min(y + tile_size, height))
        for y in _starts(height)
        for x in _starts(width)
    ]


class RasterDatasetAdapter(ABC):
    """屏蔽多源影像波段顺序、数据类型拉伸与分块窗口读取差异。"""

    @abstractmethod
    def get_record(self) -> ImageRecord: ...

    @abstractmethod
    def get_band_profile(self) -> BandProfile: ...

    @abstractmethod
    def read_reflectance(
        self,
        bands: Tuple[int, ...],
        window: Any = None,
        out_shape: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray: ...

    @abstractmethod
    def read_display_rgb(
        self,
        window: Any = None,
        out_shape: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray: ...

    @abstractmethod
    def get_cloud_and_valid_mask(
        self,
        window: Any = None,
        out_shape: Optional[Tuple[int, int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]: ...

    @abstractmethod
    def read_window(
        self,
        bands: Sequence[int],
        window: Optional[object] = None,
        out_shape: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray: ...

    @abstractmethod
    def iter_tiles(self, tile_size: int = 1024, overlap: int = 128) -> Iterator[Tuple[int, int, int, int]]: ...


class RasterioDatasetAdapter(RasterDatasetAdapter):
    """基于 rasterio 的本地 GeoTIFF 适配器实现。"""

    def __init__(self, path: str, boa_offset: float = 0.0, cloud_buffer_pixels: int = 2):
        self.path = str(path)
        self._src = rasterio.open(self.path)
        self._profile: Optional[BandProfile] = None
        self._sha256: Optional[str] = None
        self.boa_offset = float(boa_offset)
        self.cloud_buffer_pixels = int(cloud_buffer_pixels)
        self.width = self._src.width
        self.height = self._src.height
        self.count = self._src.count
        self.transform = self._src.transform
        self.bounds = self._src.bounds
        self.crs = self._src.crs
        self.nodata = self._src.nodata
        self.driver = str(self._src.driver)

    def _ensure_profile(self) -> BandProfile:
        if self._profile is None:
            self._profile = detect_band_profile(self._src)
        return self._profile

    def get_band_profile(self) -> BandProfile:
        return self._ensure_profile()

    def _as_window(self, window):
        if window is None:
            return None
        if isinstance(window, Window):
            return window
        x0, y0, x1, y1 = (int(v) for v in window)
        return Window(x0, y0, max(0, x1 - x0), max(0, y1 - y0))

    def _mask_shape(self, win, out_shape) -> Tuple[int, int]:
        if out_shape is not None:
            return int(out_shape[0]), int(out_shape[1])
        if win is None:
            return self.height, self.width
        return max(1, int(math.ceil(win.height))), max(1, int(math.ceil(win.width)))

    def read_window(self, bands, window=None, out_shape=None) -> np.ndarray:
        if isinstance(bands, int):
            bands = (bands,)
        bands = tuple(int(b) for b in bands)
        if not bands:
            raise ValueError("bands must not be empty")
        win = self._as_window(window)
        return self._src.read(list(bands), window=win, out_shape=out_shape)

    def iter_tiles(self, tile_size: int = 1024, overlap: int = 128):
        yield from compute_tile_windows(self.width, self.height, tile_size, overlap)

    def read_reflectance(self, bands, window=None, out_shape=None) -> np.ndarray:
        from src.core.preprocess.radiometric import calibrate_raw_array

        if isinstance(bands, int):
            bands = (bands,)
        bands = tuple(int(b) for b in bands)
        if not bands:
            raise ValueError("bands must not be empty")
        profile = self._ensure_profile()
        special = {profile.scl, profile.qa_pixel, profile.alpha} - {None}
        raw = self.read_window(bands, window=window, out_shape=out_shape)
        if any(b in special for b in bands):
            out = np.empty(raw.shape, dtype=np.float32)
            for i, b in enumerate(bands):
                if b in special:
                    out[i] = raw[i].astype(np.float32)
                else:
                    out[i] = calibrate_raw_array(
                        raw[i],
                        profile.calib_mode,
                        dtype_str=self._src.dtypes[b - 1],
                        boa_offset=self.boa_offset,
                        nodata=self.nodata,
                    )
            return out
        dtype_str = self._src.dtypes[bands[0] - 1] if self._src.dtypes else None
        return calibrate_raw_array(
            raw,
            profile.calib_mode,
            dtype_str=dtype_str,
            boa_offset=self.boa_offset,
            nodata=self.nodata,
        )

    def read_display_rgb(self, window=None, out_shape=None) -> np.ndarray:
        profile = self._ensure_profile()
        win = self._as_window(window)
        if out_shape is None and win is not None:
            out_shape = self._mask_shape(win, None)
        rgb_idx = [profile.red, profile.green, profile.blue]
        if all(i is not None for i in rgb_idx):
            bands = tuple(rgb_idx)
        else:
            avail = [b for b in rgb_idx if b is not None]
            if not avail:
                avail = [1] if self.count == 1 else [1, 2, 3][: min(3, self.count)]
            bands = tuple(avail)
        raw = self.read_window(bands, window=win, out_shape=out_shape)
        raw = raw.astype(np.float32)
        if raw.shape[0] == 1:
            raw = np.repeat(raw, 3, axis=0)
        elif raw.shape[0] == 2:
            raw = np.concatenate([raw, raw[:1]], axis=0)
        out = np.zeros((raw.shape[1], raw.shape[2], 3), dtype=np.uint8)
        for c in range(3):
            ch = raw[c]
            finite = ch[np.isfinite(ch)]
            valid = finite[finite > 0]
            sample = valid if valid.size > 16 else finite
            if sample.size > 16:
                lo, hi = np.percentile(sample, [2, 98])
            elif sample.size > 0:
                lo, hi = float(np.min(sample)), float(np.max(sample))
            else:
                lo, hi = 0.0, 1.0
            if hi <= lo:
                hi = lo + 1.0
            out[:, :, c] = (np.clip((ch - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)
        return out

    def get_cloud_and_valid_mask(self, window=None, out_shape=None) -> Tuple[np.ndarray, np.ndarray]:
        profile = self._ensure_profile()
        win = self._as_window(window)
        oh, ow = self._mask_shape(win, out_shape)
        valid = np.ones((oh, ow), dtype=bool)
        cloud = np.zeros((oh, ow), dtype=bool)
        cloud_source = "none"

        # NoData / Alpha 无效区
        if self.nodata is not None:
            b1 = self._src.read(
                1, window=win, out_shape=(oh, ow), resampling=Resampling.nearest
            )
            valid &= ~np.isclose(b1.astype(np.float32), float(self.nodata))
        if profile.alpha is not None:
            a = self._src.read(
                profile.alpha, window=win, out_shape=(oh, ow), resampling=Resampling.nearest
            )
            valid &= a > 0

        from src.core.preprocess.radiometric import (
            cloud_mask_from_qa_pixel,
            cloud_mask_from_scl,
            cloud_mask_heuristic,
        )

        if profile.scl is not None:
            scl = self._src.read(
                profile.scl, window=win, out_shape=(oh, ow), resampling=Resampling.nearest
            )
            cloud = cloud_mask_from_scl(scl, S2_SCL_EXCLUDE_DEFAULT, self.cloud_buffer_pixels)
            cloud_source = "scl"
        elif profile.qa_pixel is not None:
            qa = self._src.read(
                profile.qa_pixel, window=win, out_shape=(oh, ow), resampling=Resampling.nearest
            )
            cloud = cloud_mask_from_qa_pixel(qa, self.cloud_buffer_pixels)
            cloud_source = "qa_pixel"
        else:
            rgb_idx = [profile.red, profile.green, profile.blue]
            if all(i is not None for i in rgb_idx):
                refl = self.read_reflectance(tuple(rgb_idx), window=win, out_shape=(oh, ow))
                cloud = cloud_mask_heuristic(refl, profile, self.cloud_buffer_pixels)
                cloud_source = "heuristic_est"
            elif profile.is_multispectral:
                bands = [b for b in (profile.green, profile.nir, profile.red) if b is not None][:3]
                if bands:
                    refl = self.read_reflectance(tuple(bands), window=win, out_shape=(oh, ow))
                    cloud = cloud_mask_heuristic(refl, profile, self.cloud_buffer_pixels)
                    cloud_source = "heuristic_est"
            else:
                cloud_source = "none"

        valid &= ~cloud
        # 将来源暂存到实例，供 get_record 读取（按最近一次调用的窗口）
        self._last_cloud_source = cloud_source
        return valid.astype(bool), cloud.astype(bool)

    def _compute_sha256(self) -> str:
        if self._sha256 is None:
            h = hashlib.sha256()
            with open(self.path, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            self._sha256 = h.hexdigest()
        return self._sha256

    def _valid_footprint_wkt(self, valid: np.ndarray, use_transform) -> str:
        geoms = []
        v8 = valid.astype(np.uint8)
        if v8.any():
            try:
                for s, v in features.shapes(v8, mask=v8, transform=use_transform):
                    if v == 1:
                        g = shape(s)
                        if not g.is_empty:
                            geoms.append(g)
            except Exception:
                geoms = []
        if geoms:
            geom = unary_union(geoms)
        else:
            geom = box(*self.bounds)
        if self.crs is not None and str(self.crs).upper() not in ("EPSG:4326", "OGC:CRS84"):
            try:
                geom = shape(transform_geom(self.crs, "EPSG:4326", mapping(geom), precision=6))
            except Exception:
                pass
        return geom.wkt

    def get_record(self) -> ImageRecord:
        if self.crs is None:
            raise MissingCRSError(
                f"影像缺少 CRS（{self.path}）：禁止将像素当米，注册已拒绝；请先提供地理参考"
            )
        profile = self._ensure_profile()
        sha = self._compute_sha256()
        max_sample = 1024
        scale = min(1.0, max_sample / max(self.width, self.height))
        if scale < 1.0:
            oh = max(1, int(round(self.height * scale)))
            ow = max(1, int(round(self.width * scale)))
        else:
            oh, ow = self.height, self.width
        valid, cloud = self.get_cloud_and_valid_mask(window=None, out_shape=(oh, ow))
        cloud_source = getattr(self, "_last_cloud_source", "none")
        valid_ratio = float(np.mean(valid)) if valid.size else 0.0
        cloud_ratio = float(np.mean(cloud)) if (valid.size and cloud_source != "none") else None
        sx = self.width / float(ow)
        sy = self.height / float(oh)
        use_transform = rasterio.Affine(
            self.transform.a * sx, self.transform.b, self.transform.c,
            self.transform.d, self.transform.e * sy, self.transform.f,
        )
        footprint_wkt = self._valid_footprint_wkt(valid, use_transform)
        tags = {}
        try:
            tags.update(self._src.tags() or {})
            for b in range(1, min(self.count, 3) + 1):
                tags.update(self._src.tags(b) or {})
        except Exception:
            pass
        from src.core.catalog.time_parser import parse_image_time

        image_time, time_source = parse_image_time(self.path, tags=tags)
        gsd_m = profile.gsd_m
        if gsd_m is None:
            gsd_m = _compute_gsd_m(self._src) or 0.0
        warnings: List[str] = []
        if not image_time:
            warnings.append("影像时间未解析（image_time 为空），请补填采集时间")
        if gsd_m and gsd_m > 100.0:
            warnings.append(f"分辨率较粗（{gsd_m:.1f} m）")
        if valid_ratio < 0.1:
            warnings.append(f"有效像元占比过低（{valid_ratio:.1%}）")
        if cloud_ratio is not None and cloud_ratio > 0.5:
            warnings.append(f"云/无效掩膜占比过高（{cloud_ratio:.1%}）")
        return ImageRecord(
            image_id=f"IMG-{sha[:12]}",
            path=self.path,
            sha256=sha,
            format=self.driver,
            crs=self.crs.to_string(),
            gsd_m=float(gsd_m),
            width=self.width,
            height=self.height,
            band_count=self.count,
            band_profile=profile,
            valid_footprint_wkt=footprint_wkt,
            valid_pixel_ratio=round(valid_ratio, 6),
            cloud_ratio=round(cloud_ratio, 6) if cloud_ratio is not None else None,
            cloud_source=cloud_source,
            nodata=float(self.nodata) if self.nodata is not None else None,
            image_time=image_time,
            image_time_source=time_source,
            sensor=profile.sensor,
            warnings=warnings,
        )

    def close(self) -> None:
        if self._src is not None:
            self._src.close()
            self._src = None

    def __enter__(self) -> "RasterioDatasetAdapter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
