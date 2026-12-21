import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from src.core.raster.adapter import (
    BandProfile,
    RasterioDatasetAdapter,
    compute_tile_windows,
)
from src.core.raster.tiling import TiledInferenceEngine


def _write_tif(path, data, transform, crs=None, descriptions=None):
    count, height, width = data.shape
    profile = dict(
        driver="GTiff",
        height=height,
        width=width,
        count=count,
        dtype=str(data.dtype),
        transform=transform,
    )
    if crs is not None:
        profile["crs"] = crs
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
        if descriptions:
            dst.descriptions = tuple(descriptions)
    return path


def test_band_profile_rgb_geographic(tmp_path):
    transform = from_origin(105.0, 30.01, 0.0001, 0.0001)
    data = np.stack(
        [
            np.full((40, 50), 10, dtype=np.uint8),
            np.full((40, 50), 20, dtype=np.uint8),
            np.full((40, 50), 30, dtype=np.uint8),
        ]
    )
    path = _write_tif(tmp_path / "rgb_4326.tif", data, transform, crs="EPSG:4326")

    with RasterioDatasetAdapter(path) as adapter:
        profile = adapter.get_band_profile()
        assert isinstance(profile, BandProfile)
        assert (profile.red, profile.green, profile.blue) == (1, 2, 3)
        assert profile.nir is None and profile.swir1 is None and profile.swir2 is None
        assert not profile.supports_ndwi and not profile.supports_mndwi and not profile.supports_awei
        assert profile.crs_wkt is not None and "4326" in profile.crs_wkt
        assert profile.gsd_m is not None and 5.0 < profile.gsd_m < 20.0
        assert profile.sensor_hint == "rgb_ortho"

        win = adapter.read_window((1, 2, 3), window=(5, 6, 15, 16))
        assert win.shape == (3, 10, 10)
        assert np.all(win[0] == 10) and np.all(win[1] == 20) and np.all(win[2] == 30)

        tiles = list(adapter.iter_tiles(tile_size=20, overlap=4))
        assert tiles[0] == (0, 0, 20, 20)
        assert max(x1 for _, _, x1, _ in tiles) == 50
        assert max(y1 for _, _, _, y1 in tiles) == 40


def test_band_profile_multispectral_utm(tmp_path):
    transform = from_origin(500000.0, 3200000.0, 10.0, 10.0)
    data = np.stack([np.full((32, 48), b, dtype=np.int16) for b in range(1, 7)])
    descs = ("B02 Blue", "B03 Green", "B04 Red", "B08 NIR", "B11 SWIR1", "B12 SWIR2")
    path = _write_tif(
        tmp_path / "ms_32648.tif", data, transform, crs="EPSG:32648", descriptions=descs
    )

    with RasterioDatasetAdapter(path) as adapter:
        profile = adapter.get_band_profile()
        assert (
            profile.blue,
            profile.green,
            profile.red,
            profile.nir,
            profile.swir1,
            profile.swir2,
        ) == (1, 2, 3, 4, 5, 6)
        assert profile.supports_ndwi and profile.supports_mndwi and profile.supports_awei
        assert profile.sensor_hint == "sentinel2"
        assert profile.gsd_m == pytest.approx(10.0, abs=1e-6)
        assert profile.crs_wkt is not None and "32648" in profile.crs_wkt

        band4 = adapter.read_window((4,), window=(4, 6, 14, 16))
        assert band4.shape == (1, 10, 10)
        assert np.all(band4 == 4)


def test_band_profile_no_crs(tmp_path):
    transform = from_origin(0, 50, 1, -1)
    data = np.full((1, 50, 60), 7, dtype=np.uint8)
    path = _write_tif(tmp_path / "nocrs.tif", data, transform)

    with RasterioDatasetAdapter(path) as adapter:
        profile = adapter.get_band_profile()
        assert profile.crs_wkt is None
        assert profile.gsd_m is None
        assert profile.red is None and profile.supports_ndwi is False
        arr = adapter.read_window((1,), window=(3, 4, 13, 9))
        assert arr.shape == (1, 5, 10) and np.all(arr == 7)


def test_compute_tile_windows_and_validation():
    windows = compute_tile_windows(300, 200, tile_size=128, overlap=32)
    assert windows[0] == (0, 0, 128, 128)
    assert max(x1 for _, _, x1, _ in windows) == 300
    assert max(y1 for _, _, _, y1 in windows) == 200
    # every pixel covered at least once
    cover = np.zeros((200, 300), dtype=np.int32)
    for x0, y0, x1, y1 in windows:
        cover[y0:y1, x0:x1] += 1
    assert cover.min() >= 1

    assert compute_tile_windows(10, 10, tile_size=64, overlap=0) == [(0, 0, 10, 10)]
    assert compute_tile_windows(0, 10) == []
    with pytest.raises(ValueError):
        compute_tile_windows(10, 10, tile_size=0)
    with pytest.raises(ValueError):
        compute_tile_windows(10, 10, tile_size=16, overlap=16)


def test_tiled_inference_engine_2d_feathered_stitch(tmp_path):
    h, w = 300, 400
    base = (np.arange(h * w, dtype=np.float32).reshape(h, w) % 251).astype(np.float32)
    data = base[None, :, :]
    path = _write_tif(tmp_path / "grad.tif", data, from_origin(0, h, 1, 1))

    with RasterioDatasetAdapter(path) as adapter:
        engine = TiledInferenceEngine(tile_size=128, overlap=32, batch_size=2)
        out = engine.run(adapter, lambda tiles: [t[0] * 2.0 for t in tiles], bands=(1,))
        assert out.shape == (h, w)
        assert np.allclose(out, base * 2.0, atol=1e-3)


def test_tiled_inference_engine_multiband_to_2d(tmp_path):
    h, w = 96, 120
    data = np.stack(
        [
            np.full((h, w), 10, dtype=np.float32),
            np.full((h, w), 20, dtype=np.float32),
            np.full((h, w), 30, dtype=np.float32),
        ]
    )
    path = _write_tif(tmp_path / "multi.tif", data, from_origin(0, h, 1, 1))

    with RasterioDatasetAdapter(path) as adapter:
        engine = TiledInferenceEngine(tile_size=64, overlap=16, batch_size=3)
        out = engine.run(adapter, lambda tiles: [t.mean(axis=0) for t in tiles], bands=(1, 2, 3))
        assert out.shape == (h, w)
        assert np.allclose(out, 20.0, atol=1e-3)


def test_tiled_inference_engine_skips_blank_tiles(tmp_path):
    h, w = 200, 240
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[80:110, 90:120] = 1
    path = _write_tif(tmp_path / "sparse.tif", mask[None, :, :], from_origin(0, h, 1, 1))

    seen = {"tiles": 0}

    def infer(tiles):
        seen["tiles"] += len(tiles)
        return [(t[0] > 0).astype(np.float32) for t in tiles]

    with RasterioDatasetAdapter(path) as adapter:
        engine = TiledInferenceEngine(tile_size=64, overlap=16, batch_size=4, blank_threshold=0.02)
        out = engine.run(adapter, infer, bands=(1,))
        total = len(compute_tile_windows(w, h, 64, 16))
        assert seen["tiles"] < total
        assert out.shape == (h, w)
        assert np.allclose(out, mask.astype(np.float32), atol=1e-3)
        assert int(round(out.sum())) == int(mask.sum())


def test_tiled_inference_engine_output_scale(tmp_path):
    h, w = 200, 240
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[40:160, 60:200] = 1
    path = _write_tif(tmp_path / "scale.tif", mask[None, :, :], from_origin(0, h, 1, 1))

    with RasterioDatasetAdapter(path) as adapter:
        engine = TiledInferenceEngine(tile_size=64, overlap=16, batch_size=4)
        out = engine.run(
            adapter,
            lambda tiles: [(t[:, ::2, ::2] > 0).astype(np.float32) for t in tiles],
            bands=(1,),
            output_scale=0.5,
        )
        expected = mask[::2, ::2].astype(np.float32)
        assert out.shape == (1, h // 2, w // 2)
        assert np.allclose(out[0], expected, atol=1e-3)


def test_band_profile_separates_scl_qa_pixel_and_alpha(tmp_path):
    h = w = 12
    base = np.full((h, w), 100, dtype=np.uint8)
    p1 = _write_tif(
        tmp_path / "qa.tif",
        np.stack([base, base, base, base, base]),
        from_origin(0, h, 1, 1),
        descriptions=("Red", "Green", "Blue", "QA_PIXEL", "Alpha"),
    )
    with RasterioDatasetAdapter(p1) as a:
        prof = a.get_band_profile()
        assert prof.red == 1 and prof.green == 2 and prof.blue == 3
        assert prof.qa_pixel == 4
        assert prof.alpha == 5
        assert prof.scl is None

    p2 = _write_tif(
        tmp_path / "scl.tif",
        np.stack([base, base, base, np.full((h, w), 4, dtype=np.uint8)]),
        from_origin(0, h, 1, 1),
        descriptions=("Red", "Green", "Blue", "SCL"),
    )
    with RasterioDatasetAdapter(p2) as a:
        prof = a.get_band_profile()
        assert prof.scl == 4 and prof.qa_pixel is None
        assert prof.sensor == "sentinel2_l2a"


def test_tiling_nodata_nan_and_valid_mask_and_feather_weights(tmp_path):
    eng = TiledInferenceEngine(tile_size=64, overlap=16)
    assert eng._is_blank(np.full((1, 16, 16), -9999.0))
    assert eng._is_blank(np.full((1, 16, 16), np.nan))
    assert not eng._is_blank(np.ones((1, 16, 16), dtype=np.float32))

    # 外边界与核心区权重 1.0，仅内部重叠带衰减
    w = TiledInferenceEngine._tile_weight(64, 64, 0, 0, 64, 64, 200, 200, 16)
    assert float(w[0, 0]) == pytest.approx(1.0)
    assert float(w[10, 10]) == pytest.approx(1.0)
    assert float(w[0, -1]) < 1.0 and float(w[-1, 0]) < 1.0 and float(w[-1, -1]) < 1.0
    w2 = TiledInferenceEngine._tile_weight(64, 64, 64, 64, 128, 128, 200, 200, 16)
    assert float(w2[0, 0]) < 1.0 and float(w2[-1, -1]) < 1.0
    assert float(w2[32, 32]) == pytest.approx(1.0)
    w3 = TiledInferenceEngine._tile_weight(64, 64, 136, 136, 200, 200, 200, 200, 16)
    assert float(w3[-1, -1]) == pytest.approx(1.0) and float(w3[0, 0]) < 1.0

    # nodata(-9999) 与 NaN 不污染累加器
    data = np.ones((1, 128, 128), dtype=np.float32)
    data[0, 30:60, 30:60] = -9999.0
    data[0, 70:90, 70:90] = np.nan
    p = _write_tif(tmp_path / "nodata.tif", data, from_origin(0, 128, 1, 1))
    with RasterioDatasetAdapter(p) as adapter:
        out = eng.run(adapter, lambda tiles: [t[0] for t in tiles], bands=(1,), skip_blank=False)
    assert np.all(np.isfinite(out))
    assert float(out.max()) < 2.0 and float(out.min()) >= 0.0
    assert float(np.abs(out[30:60, 30:60]).max()) == 0.0
    assert float(np.abs(out[70:90, 70:90]).max()) == 0.0
    assert float(out[5, 5]) == pytest.approx(1.0)

    # 像元级 valid_mask 权重置 0，无效/云区不渗漏
    img = np.ones((1, 100, 100), dtype=np.float32)
    img[0, :, :30] = 0.0
    p2 = _write_tif(tmp_path / "valid.tif", img, from_origin(0, 100, 1, 1))
    with RasterioDatasetAdapter(p2) as adapter:
        out2 = TiledInferenceEngine(tile_size=64, overlap=16).run(
            adapter,
            lambda tiles: [(np.ones((t.shape[1], t.shape[2]), dtype=np.float32), t[0] > 0.5) for t in tiles],
            bands=(1,),
            skip_blank=False,
        )
    assert np.allclose(out2[:, :30], 0.0)
    assert np.allclose(out2[:, 40:], 1.0, atol=1e-4)


def test_tiling_bands_none_uses_band_profile_not_hardcoded(tmp_path):
    h = w = 32
    data = np.stack([
        np.full((h, w), 10, dtype=np.uint8),
        np.full((h, w), 20, dtype=np.uint8),
        np.full((h, w), 30, dtype=np.uint8),
        np.full((h, w), 40, dtype=np.uint8),
    ])
    p = _write_tif(
        tmp_path / "order4.tif", data, from_origin(0, h, 1, 1),
        descriptions=("B08 NIR", "B04 Red", "B03 Green", "B02 Blue"),
    )
    seen = []
    with RasterioDatasetAdapter(p) as adapter:
        prof = adapter.get_band_profile()
        assert (prof.red, prof.green, prof.blue, prof.nir) == (2, 3, 4, 1)
        eng = TiledInferenceEngine(tile_size=32, overlap=0)
        out = eng.run(
            adapter,
            lambda tiles: [seen.append(t[:, 0, 0].copy()) or t[0] for t in tiles],
            bands=None,
            skip_blank=False,
        )
    assert out.shape == (h, w)
    assert seen and np.allclose(seen[0], [20.0, 30.0, 40.0])
    assert float(out[0, 0]) == pytest.approx(20.0)
