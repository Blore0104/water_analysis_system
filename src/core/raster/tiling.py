"""分块滑窗推理引擎（基于 RasterDatasetAdapter 的流式窗口读取 + 汉宁窗羽化拼接）。"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence

import numpy as np


def _hann_weight(h: int, w: int) -> np.ndarray:
    """二维汉宁羽化权重；过小切片退化为全 1，避免 1/2 像素时权重全为 0。"""
    if h > 1 and w > 1:
        weight = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
        return np.maximum(weight, 1e-3)
    return np.ones((h, w), dtype=np.float32)


class TiledInferenceEngine:
    """统一分块推理：tile 读取、空白切片跳过、批处理、重叠区羽化拼接。

    ``infer_batch`` 接收一个 tile 列表，每个 tile 形状为 ``(C, H, W)``；
    返回与输入等长的结果列表，每个结果为 ``(H, W)`` 或 ``(C_out, H, W)`` 的 float 数组。
    输出尺寸通过 ``output_scale`` 控制（默认 1.0，即与输入影像逐像素对齐）。
    """

    def __init__(
        self,
        tile_size: int = 512,
        overlap: int = 128,
        batch_size: int = 4,
        blank_threshold: float = 0.02,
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

    def _is_blank(self, tile: np.ndarray) -> bool:
        if tile.size == 0:
            return True
        valid = np.any(tile != 0, axis=0) if tile.ndim == 3 else (tile != 0)
        return float(np.mean(valid)) < self.blank_threshold

    def run(
        self,
        adapter,
        infer_batch: Callable[[List[np.ndarray]], List[np.ndarray]],
        bands: Optional[Sequence[int]] = None,
        output_scale: float = 1.0,
        skip_blank: bool = True,
    ) -> np.ndarray:
        """在 adapter 上执行分块推理并返回拼接后的整幅结果数组。"""
        if output_scale <= 0:
            raise ValueError("output_scale must be > 0")
        if bands is None:
            bands = (1, 2, 3) if getattr(adapter, "count", 1) >= 3 else (1,)
        bands = tuple(int(b) for b in bands)

        out_h = int(round(adapter.height * output_scale))
        out_w = int(round(adapter.width * output_scale))

        acc: Optional[np.ndarray] = None
        wsum: Optional[np.ndarray] = None
        out_2d = True

        def _accumulate(outputs: List[np.ndarray], boxes: List[tuple]) -> None:
            nonlocal acc, wsum, out_2d
            if outputs is None or len(outputs) != len(boxes):
                raise ValueError("infer_batch must return one array per input tile")
            for arr, box in zip(outputs, boxes):
                arr = np.asarray(arr, dtype=np.float32)
                if arr.ndim == 3:
                    spatial = arr.shape[-2:]
                elif arr.ndim == 2:
                    spatial = arr.shape
                else:
                    raise ValueError("inference output must be 2D or 3D")
                x0, y0, _, _ = box
                ox0 = int(round(x0 * output_scale))
                oy0 = int(round(y0 * output_scale))
                h, w = spatial
                ox1, oy1 = min(out_w, ox0 + w), min(out_h, oy0 + h)
                if ox1 <= ox0 or oy1 <= oy0:
                    continue
                h, w = oy1 - oy0, ox1 - ox0
                weight = _hann_weight(h, w)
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
            if skip_blank and self._is_blank(tile):
                continue
            pending_tiles.append(tile)
            pending_boxes.append(box)
            if len(pending_tiles) >= self.batch_size:
                _flush()
        _flush()

        ref_shape = (out_h, out_w) if out_2d else None
        if acc is None:
            return np.zeros(ref_shape or (out_h, out_w), dtype=np.float32)
        if float(np.max(wsum)) <= 0:
            return acc
        if out_2d:
            return np.divide(acc, np.maximum(wsum, 1e-6), out=np.zeros_like(acc), where=wsum > 0)
        return np.divide(
            acc, np.maximum(wsum, 1e-6)[None, :, :], out=np.zeros_like(acc), where=wsum[None, :, :] > 0
        )
