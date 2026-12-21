"""栅格数据适配器与波段能力契约。

新底座独立于旧 ``src.detection.geo_transform``（不修改/不覆盖原算法），
统一封装多源影像的波段探测、显示/计算拉伸与窗口读取差异。
"""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator, Optional, Sequence, Tuple

from src.core.geo.env import configure_proj_data

configure_proj_data()

import numpy as np
import rasterio
from rasterio.enums import ColorInterp
from rasterio.windows import Window


@dataclass(frozen=True)
class BandProfile:
    """影像波段能力描述（波段索引为 1-based，None 表示不存在）。"""

    red: Optional[int] = None
    green: Optional[int] = None
    blue: Optional[int] = None
    nir: Optional[int] = None
    swir1: Optional[int] = None
    swir2: Optional[int] = None
    alpha: Optional[int] = None
    sensor_hint: str = "unknown"
    gsd_m: Optional[float] = None
    crs_wkt: Optional[str] = None
    acquired_at: Optional[str] = None

    @property
    def supports_ndwi(self) -> bool:
        return self.green is not None and self.nir is not None

    @property
    def supports_mndwi(self) -> bool:
        return self.green is not None and self.swir1 is not None

    @property
    def supports_awei(self) -> bool:
        return all(
            x is not None for x in (self.blue, self.green, self.nir, self.swir1, self.swir2)
        )


def _detect_from_descriptions(descs: Sequence[str]) -> dict:
    """从波段描述（Sentinel-2 / Landsat / GF / GEE 等命名）解析波段索引。"""
    bands = {
        "red": None,
        "green": None,
        "blue": None,
        "nir": None,
        "swir1": None,
        "swir2": None,
        "alpha": None,
    }
    if not any(descs):
        return bands

    has_s2_b8 = any(re.search(r"(^|[^a-z0-9])b0?8a?($|[^a-z0-9])|nir08", d) for d in descs)
    has_l8_sr = (
        any(
            re.search(r"sr_b[2-7]|(^|[^a-z0-9])b0?5($|[^a-z0-9])", d)
            for d in descs
        )
        and not has_s2_b8
    )
    for i, d in enumerate(descs, start=1):
        if not d:
            continue
        if re.search(r"alpha|mask|qa_pixel", d):
            bands["alpha"] = bands["alpha"] or i
        elif re.search(r"swir2|swir_2|swir22|(^|[^a-z0-9])b12($|[^a-z0-9])", d) or (
            has_l8_sr
            and re.search(r"(^|[^a-z0-9])(sr_)?b0?7($|[^a-z0-9])", d)
        ):
            bands["swir2"] = bands["swir2"] or i
        elif re.search(r"swir1|swir_1|swir16|(^|[^a-z0-9])b11($|[^a-z0-9])", d) or (
            has_l8_sr
            and re.search(r"(^|[^a-z0-9])(sr_)?b0?6($|[^a-z0-9])", d)
        ):
            bands["swir1"] = bands["swir1"] or i
        elif re.search(r"nir|(^|[^a-z0-9])b0?8a?($|[^a-z0-9])", d) or (
            has_l8_sr
            and re.search(r"(^|[^a-z0-9])(sr_)?b0?5($|[^a-z0-9])", d)
        ):
            bands["nir"] = bands["nir"] or i
        elif re.search(r"red|(^|[^a-z0-9])(sr_)?b0?4($|[^a-z0-9])", d) and (
            "edge" not in d and "infra" not in d
        ):
            bands["red"] = bands["red"] or i
        elif re.search(r"green|grn|(^|[^a-z0-9])(sr_)?b0?3($|[^a-z0-9])", d):
            bands["green"] = bands["green"] or i
        elif re.search(r"blue|blu|(^|[^a-z0-9])(sr_)?b0?2($|[^a-z0-9])", d):
            bands["blue"] = bands["blue"] or i
    return bands


def _sensor_hint(descs: Sequence[str], bands: dict) -> str:
    joined = " ".join(descs)
    if "landsat" in joined or re.search(r"sr_b\d", joined):
        return "landsat"
    if "sentinel" in joined or ("b02" in joined and "b08" in joined):
        return "sentinel2"
    if "gaofen" in joined or re.search(r"\bgf[-_]?\d", joined):
        return "gf"
    has_rgb = all(bands.get(k) is not None for k in ("red", "green", "blue"))
    if has_rgb and bands.get("nir") is None:
        return "rgb_ortho"
    return "unknown"


def _compute_gsd_m(src) -> Optional[float]:
    """估计真实地面分辨率（米）；无 CRS 返回 None。"""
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
    undefined = []
    for idx, ci in enumerate(src.colorinterp, start=1):
        if idx in assigned:
            continue
        key = interp_to_key.get(ci)
        if key is not None and bands[key] is None:
            bands[key] = idx
            assigned.add(idx)
        elif ci == ColorInterp.undefined:
            undefined.append(idx)

    # Tier 3: 未标记波段，采样区分二值 Alpha 与连续多光谱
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
        else:
            non_alpha.append(idx)

    has_rgb = all(bands[k] is not None for k in ("red", "green", "blue"))
    if has_rgb:
        for k in ("nir", "swir1", "swir2"):
            if bands[k] is None and non_alpha:
                bands[k] = non_alpha.pop(0)
    elif len(non_alpha) >= 4:
        is_sat_dtype = any(dt != "uint8" for dt in src.dtypes)
        order = (
            ["blue", "green", "red", "nir", "swir1", "swir2"]
            if is_sat_dtype
            else ["red", "green", "blue", "nir", "swir1", "swir2"]
        )
        for k in order:
            if bands[k] is None and non_alpha:
                bands[k] = non_alpha.pop(0)
    elif len(non_alpha) == 3:
        for k in ("red", "green", "blue"):
            if bands[k] is None and non_alpha:
                bands[k] = non_alpha.pop(0)

    return BandProfile(
        red=bands["red"],
        green=bands["green"],
        blue=bands["blue"],
        nir=bands["nir"],
        swir1=bands["swir1"],
        swir2=bands["swir2"],
        alpha=bands["alpha"],
        sensor_hint=_sensor_hint(descriptions, bands),
        gsd_m=_compute_gsd_m(src),
        crs_wkt=src.crs.to_wkt() if src.crs is not None else None,
        acquired_at=None,
    )


def compute_tile_windows(
    width: int, height: int, tile_size: int = 1024, overlap: int = 128
) -> list:
    """生成覆盖整幅影像的切片窗口列表，元素为 (x0, y0, x1, y1) 像素坐标（右下不含）。"""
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
    def get_band_profile(self) -> BandProfile: ...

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

    def __init__(self, path: str):
        self.path = str(path)
        self._src = rasterio.open(self.path)
        self._profile: Optional[BandProfile] = None
        self.width = self._src.width
        self.height = self._src.height
        self.count = self._src.count
        self.transform = self._src.transform
        self.bounds = self._src.bounds
        self.crs = self._src.crs

    def get_band_profile(self) -> BandProfile:
        if self._profile is None:
            self._profile = detect_band_profile(self._src)
        return self._profile

    def read_window(self, bands, window=None, out_shape=None) -> np.ndarray:
        if isinstance(bands, int):
            bands = (bands,)
        bands = tuple(int(b) for b in bands)
        if not bands:
            raise ValueError("bands must not be empty")
        win = None
        if window is not None:
            if isinstance(window, Window):
                win = window
            else:
                x0, y0, x1, y1 = (int(v) for v in window)
                win = Window(x0, y0, max(0, x1 - x0), max(0, y1 - y0))
        return self._src.read(list(bands), window=win, out_shape=out_shape)

    def iter_tiles(self, tile_size: int = 1024, overlap: int = 128):
        yield from compute_tile_windows(self.width, self.height, tile_size, overlap)

    def close(self) -> None:
        if self._src is not None:
            self._src.close()
            self._src = None

    def __enter__(self) -> "RasterioDatasetAdapter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
