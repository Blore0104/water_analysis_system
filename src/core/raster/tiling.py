"""分块滑窗推理引擎（流式窗口读取 + 有效掩膜感知 + 内部重叠带羽化拼接）。"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np


def _ramp(n: int) -> np.ndarray:
    if n <= 0:
        return np.ones((0,), dtype=np.float32)
    return ((np.arange(n, dtype=np.float32) + 1.0) / (n + 1.0)).astype(np.float32)


class TiledInferenceEngine:
    """统一分块推理：tile 读取、nodata/NaN 清洗、空白跳过、批处理、内部重叠羽化。

    - ``infer_batch`` 接收 tile 列表，每个 tile 形状 ``(C, H, W)``；
      返回与输入等长的结果列表，每项为 ``(H, W)`` / ``(C_out, H, W)`` 数组，
      或 ``(array, valid_mask)`` 二元组（valid_mask 像元级 bool，权重置 0）。
    - 整景外边界与切片核心区权重保持 1.0，仅相邻切片重叠带采用渐变羽化。
    """

    def __init__(
        self,
        tile_size: int = 512,
        overlap: int = 128,
        batch_size: int = 4,
        blank_threshold: float = 0.02,
        nodata: Optional[float] = None,
    ):
        if tile_size <= 0:
            raise ValueError("tile_size must be > 0")
        if overlap < 0 or overlap >= tile_size:
            raise ValueError("overlap must satisfy 0 <= overlap < tile_size")
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        self.tile_size = int(tile_size)
        self.overlap = int(overlap)
        self.batch_size = int(batch_size)
        self.blank_threshold = float(blank_threshold)
        self.nodata = nodata

    def _invalid_pixels(self, tile: np.ndarray) -> np.ndarray:
        arr = np.asarray(tile)
        bad = ~np.isfinite(arr)
        if self.nodata is not None:
            bad = bad | np.isclose(arr, float(self.nodata), equal_nan=False)
        else:
            bad = bad | (arr == -9999) | (arr == -32768)
        return bad

    def _sanitize(self, tile: np.ndarray) -> np.ndarray:
        arr = np.asarray(tile, dtype=np.float32)
        bad = self._invalid_pixels(arr)
        return np.where(bad, 0.0, arr).astype(np.float32)

    def _is_blank(self, tile: np.ndarray) -> bool:
        clean = self._sanitize(tile)
        if clean.size == 0:
            return True
        valid = np.any(clean != 0, axis=0) if clean.ndim == 3 else (clean != 0)
        return float(np.mean(valid)) < self.blank_threshold

    @staticmethod
    def _tile_weight(
        h: int, w: int,
        ox0: int, oy0: int, ox1: int, oy1: int,
        out_h: int, out_w: int,
        overlap: int,
    ) -> np.ndarray:
        wy = np.ones(h, dtype=np.float32)
        wx = np.ones(w, dtype=np.float32)
        if overlap > 0:
            ny = min(overlap, h)
            nx = min(overlap, w)
            if oy0 > 0 and ny > 0:
                wy[:ny] *= _ramp(ny)
            if oy1 < out_h and ny > 0:
                wy[-ny:] *= _ramp(ny)[::-1]
            if ox0 > 0 and nx > 0:
                wx[:nx] *= _ramp(nx)
            if ox1 < out_w and nx > 0:
                wx[-nx:] *= _ramp(nx)[::-1]
        return np.outer(wy, wx).astype(np.float32)

    @staticmethod
    def _resize_mask(mask: np.ndarray, h: int, w: int) -> np.ndarray:
        m = np.asarray(mask, dtype=bool)
        if m.shape == (h, w):
            return m
        if m.ndim != 2 or m.size == 0:
            return np.ones((h, w), dtype=bool)
        yi = np.minimum((np.arange(h) * m.shape[0] // max(h, 1)), m.shape[0] - 1)
        xi = np.minimum((np.arange(w) * m.shape[1] // max(w, 1)), m.shape[1] - 1)
        return m[np.ix_(yi, xi)]

    def _resolve_bands(self, adapter, bands: Optional[Sequence[int]]) -> Tuple[int, ...]:
        if bands is not None:
            return tuple(int(b) for b in bands)
        profile = None
        if hasattr(adapter, "get_band_profile"):
            try:
                profile = adapter.get_band_profile()
            except Exception:
                profile = None
        if profile is not None:
            cand = [b for b in (profile.red, profile.green, profile.blue) if b is not None]
            if not cand:
                cand = [b for b in (profile.green, profile.nir, profile.swir1, profile.swir2,
                                    profile.blue, profile.red) if b is not None]
            if cand:
                return tuple(int(b) for b in cand)
        cnt = int(getattr(adapter, "count", 1))
        return (1, 2, 3) if cnt >= 3 else (1,)

    def run(
        self,
        adapter,
        infer_batch: Callable[[List[np.ndarray]], List[np.ndarray]],
        bands: Optional[Sequence[int]] = None,
        output_scale: float = 1.0,
        skip_blank: bool = True,
        valid_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if output_scale <= 0:
            raise ValueError("output_scale must be > 0")
        bands = self._resolve_bands(adapter, bands)

        out_h = int(round(adapter.height * output_scale))
        out_w = int(round(adapter.width * output_scale))
        overlap_out = int(round(self.overlap * output_scale))

        acc: Optional[np.ndarray] = None
        wsum: Optional[np.ndarray] = None
        out_2d = True

        def _accumulate(outputs, boxes) -> None:
            nonlocal acc, wsum, out_2d
            if outputs is None or len(outputs) != len(boxes):
                raise ValueError("infer_batch must return one array per input tile")
            for item, box in zip(outputs, boxes):
                tile_valid = None
                if isinstance(item, tuple) and len(item) == 2:
                    arr, tile_valid = item
                else:
                    arr = item
                arr = np.asarray(arr, dtype=np.float32)
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                if arr.ndim == 3:
                    spatial = arr.shape[-2:]
                elif arr.ndim == 2:
                    spatial = arr.shape
                else:
                    raise ValueError("inference output must be 2D or 3D")
                x0, y0, x1, y1 = box
                ox0 = int(round(x0 * output_scale))
                oy0 = int(round(y0 * output_scale))
                h, w = spatial
                ox1, oy1 = min(out_w, ox0 + w), min(out_h, oy0 + h)
                if ox1 <= ox0 or oy1 <= oy0:
                    continue
                h, w = oy1 - oy0, ox1 - ox0
                weight = self._tile_weight(h, w, ox0, oy0, ox1, oy1, out_h, out_w, overlap_out)
                if tile_valid is not None:
                    vm = self._resize_mask(np.asarray(tile_valid), arr.shape[-2], arr.shape[-1])
                    vm = vm[:h, :w]
                    weight = weight * vm.astype(np.float32)
                if valid_mask is not None:
                    full_vm = np.asarray(valid_mask, dtype=bool)
                    crop = full_vm[y0:y1, x0:x1]
                    vm = self._resize_mask(crop, h, w)
                    weight = weight * vm.astype(np.float32)

                if acc is None:
                    if arr.ndim == 2:
                        out_2d = True
                        acc = np.zeros((out_h, out_w), dtype=np.float32)
                    else:
                        out_2d = False
                        acc = np.zeros((arr.shape[0], out_h, out_w), dtype=np.float32)
                    wsum = np.zeros((out_h, out_w), dtype=np.float32)
                if arr.ndim == 2:
                    if not out_2d:
                        raise ValueError("mixed 2D/3D inference outputs are not supported")
                    acc[oy0:oy1, ox0:ox1] += arr[:h, :w] * weight
                else:
                    if out_2d:
                        raise ValueError("mixed 2D/3D inference outputs are not supported")
                    acc[:, oy0:oy1, ox0:ox1] += arr[:, :h, :w] * weight
                wsum[oy0:oy1, ox0:ox1] += weight

        pending_tiles: List[np.ndarray] = []
        pending_boxes: List[tuple] = []

        def _flush() -> None:
            if not pending_tiles:
                return
            outputs = infer_batch(list(pending_tiles))
            _accumulate(outputs, list(pending_boxes))
            pending_tiles.clear()
            pending_boxes.clear()

        for box in adapter.iter_tiles(self.tile_size, self.overlap):
            x0, y0, x1, y1 = box
            tile = adapter.read_window(bands, window=box)
            tile = self._sanitize(tile)
            if skip_blank and self._is_blank(tile):
                continue
            pending_tiles.append(tile)
            pending_boxes.append(box)
            if len(pending_tiles) >= self.batch_size:
                _flush()
        _flush()

        if acc is None:
            return np.zeros((out_h, out_w), dtype=np.float32)
        if float(np.max(wsum)) <= 0:
            return acc
        if out_2d:
            return np.divide(acc, np.maximum(wsum, 1e-6), out=np.zeros_like(acc), where=wsum > 0)
        return np.divide(
            acc, np.maximum(wsum, 1e-6)[None, :, :], out=np.zeros_like(acc), where=wsum[None, :, :] > 0
        )
