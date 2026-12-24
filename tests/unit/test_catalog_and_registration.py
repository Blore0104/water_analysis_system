import math
import os

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter, map_coordinates

from src.core.catalog.image_catalog import (
    CatalogImportError,
    ImageCatalog,
    MissingCRSError,
    MissingTimeError,
)
from src.core.catalog.time_parser import parse_image_time
from src.core.preprocess.radiometric import (
    RadiometricPreprocessor,
    calibrate_raw_array,
)
from src.core.preprocess.registration import (
    FeatureRegistrator,
    GridAlignRegistrator,
    RegistrationConfig,
)
from src.core.raster.adapter import RasterioDatasetAdapter


def _write_tif(path, data, transform, crs=None, descriptions=None, tags=None):
    count, h, w = data.shape
    profile = dict(
        driver="GTiff", height=h, width=w, count=count, dtype=str(data.dtype), transform=transform
    )
    if crs is not None:
        profile["crs"] = crs
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
        if descriptions:
            dst.descriptions = tuple(descriptions)
        if tags:
            dst.update_tags(**tags)
    return str(path)


S2_DESCS = ("B04 Red", "B03 Green", "B02 Blue", "B08 NIR", "B11 SWIR1", "B12 SWIR2", "SCL")


def _make_s2_7band(h=120, w=140, transform=None, crs="EPSG:32648"):
    """合成 Sentinel-2 风格 7 波段 int16（反射率×10000 + SCL）。"""
    refl = np.zeros((7, h, w), dtype=np.float32)
    # land vegetation: R/G/B low, NIR/SWIR1/SWIR2 higher
    refl[0] = 0.05
    refl[1] = 0.07
    refl[2] = 0.03
    refl[3] = 0.35
    refl[4] = 0.18
    refl[5] = 0.12
    # water: green > nir/swir
    refl[1, 60:90, 10:140] = 0.20
    refl[0, 60:90, 10:140] = 0.04
    refl[2, 60:90, 10:140] = 0.06
    refl[3, 60:90, 10:140] = 0.02
    refl[4, 60:90, 10:140] = 0.01
    refl[5, 60:90, 10:140] = 0.01
    dn = np.rint(refl * 10000.0).astype(np.int16)
    scl = np.full((h, w), 4, dtype=np.int16)  # vegetation valid
    scl[10:25, 55:80] = 9  # high probability cloud
    dn[6] = scl
    return dn


def test_parse_image_time_sources(tmp_path):
    t, s = parse_image_time("S2_20240521T030549_T48RXT.tif")
    assert t == "2024-05-21T03:05:49Z" and s == "filename"

    t, s = parse_image_time("LC08_L1TP_20240521_20240605_02_T1.tif")
    assert t == "2024-05-21" and s == "filename"

    t, s = parse_image_time("no_date_here.tif", tags={"TIFFTAG_DATETIME": "2024:05:21 10:30:00"})
    assert t == "2024-05-21T10:30:00Z" and s == "tifftag"

    t, s = parse_image_time("no_date_here.tif", tags={"ACQUISITION_DATE": "2024-07-01"})
    assert t == "2024-07-01" and s == "metadata"

    t, s = parse_image_time("no_date_here.tif", user_time="2023-02-03")
    assert t == "2023-02-03" and s == "user_input"

    t, s = parse_image_time("no_date_here.tif")
    assert t == "" and s == "unknown"


def test_catalog_register_persist_and_three_crs(tmp_path):
    db = tmp_path / "image_catalog.sqlite"
    # 4326 RGB with filename date
    path_4326 = _write_tif(
        tmp_path / "rgb_20240521.tif",
        np.stack([np.full((40, 50), 60, dtype=np.uint8),
                  np.full((40, 50), 120, dtype=np.uint8),
                  np.full((40, 50), 180, dtype=np.uint8)]),
        from_origin(105.0, 30.01, 0.0001, 0.0001),
        crs="EPSG:4326",
    )
    # 32648 S2-like 7 band with TIFF tag time
    dn = _make_s2_7band(80, 90)
    path_utm = _write_tif(
        tmp_path / "sentinel_scene.tif",
        dn,
        from_origin(500000.0, 3200000.0, 10.0, 10.0),
        crs="EPSG:32648",
        descriptions=S2_DESCS,
        tags={"TIFFTAG_DATETIME": "2024:06:15 08:00:00"},
    )
    # no CRS -> reject
    path_nocrs = _write_tif(
        tmp_path / "nocrs.tif",
        np.full((1, 20, 20), 10, dtype=np.uint8),
        from_origin(0, 20, 1, 1),
    )
    # corrupt file
    path_bad = tmp_path / "broken.tif"
    path_bad.write_bytes(b"not a geotiff")

    with ImageCatalog(str(db)) as cat:
        rec1 = cat.register(path_4326)
        assert rec1.crs.upper().endswith("4326")
        assert rec1.gsd_m > 0
        assert rec1.band_profile.red == 1 and rec1.band_profile.green == 2 and rec1.band_profile.blue == 3
        assert rec1.band_profile.sensor == "rgb_ortho"
        assert rec1.image_time == "2024-05-21" and rec1.image_time_source == "filename"
        assert len(rec1.sha256) == 64
        assert rec1.valid_pixel_ratio > 0.5
        assert rec1.valid_footprint_wkt.startswith("POLYGON")

        rec2 = cat.register(path_utm)
        assert rec2.crs == "EPSG:32648"
        assert rec2.band_profile.sensor == "sentinel2_l2a"
        assert rec2.band_profile.calib_mode == "s2_boa_10000"
        assert rec2.band_profile.scl == 7
        assert rec2.band_profile.supports_mndwi and rec2.band_profile.supports_awei_sh
        assert rec2.cloud_source == "scl"
        assert rec2.cloud_ratio is not None and rec2.cloud_ratio > 0.0
        assert rec2.image_time == "2024-06-15T08:00:00Z"
        assert rec2.image_time_source in ("tifftag", "metadata")
        assert rec2.warnings == [] or all(isinstance(x, str) for x in rec2.warnings)

        rec_user = cat.register(path_4326, user_time="2023-01-02", image_id="CUSTOM-1")
        assert rec_user.image_id == "CUSTOM-1"
        # 文件名已带日期，优先于 user_time
        assert rec_user.image_time == "2024-05-21" and rec_user.image_time_source == "filename"

        with pytest.raises(MissingCRSError):
            cat.register(path_nocrs)
        with pytest.raises(CatalogImportError):
            cat.register(str(path_bad))

    # 重新打开 SQLite 可读
    with ImageCatalog(str(db)) as cat2:
        got = cat2.get(rec2.image_id)
        assert got is not None
        assert got.sha256 == rec2.sha256
        assert got.band_profile.scl == 7
        assert got.image_time == rec2.image_time
        assert len(cat2.list_images()) == 3


def test_catalog_series_sort_and_gates(tmp_path):
    transforms = [
        ("img_20240701.tif", from_origin(500000.0, 3200000.0, 10.0, 10.0)),
        ("img_20240101.tif", from_origin(500000.0, 3200000.0, 10.0, 10.0)),
        ("img_20240501.tif", from_origin(500000.0, 3200000.0, 30.0, 30.0)),  # 分辨率不同
    ]
    with ImageCatalog(":memory:") as cat:
        records = []
        for name, tr in transforms:
            data = np.full((3, 20, 20), 100, dtype=np.uint8)
            p = _write_tif(tmp_path / name, data, tr, crs="EPSG:32648")
            records.append(cat.register(p))

        series = cat.build_series([records[0], records[1], records[2]], series_id="S1")
        times = [m.image_time for m in series.members]
        assert times == ["2024-01-01", "2024-05-01", "2024-07-01"]
        assert any("分辨率差异" in w for w in series.warnings)

        # 缺时间阻断
        p_notime = _write_tif(
            tmp_path / "nodate.tif",
            np.full((1, 20, 20), 100, dtype=np.uint8),
            from_origin(0, 20, 1, 1),
            crs="EPSG:32648",
        )
        rec_notime = cat.register(str(p_notime))
        assert rec_notime.image_time == "" and rec_notime.image_time_source == "unknown"
        assert any("影像时间未解析" in w for w in rec_notime.warnings)
        with pytest.raises(MissingTimeError):
            cat.build_series([records[0], rec_notime])


def test_radiometric_calibration_and_cloud_masks(tmp_path):
    # Landsat C2 L2 SR: DN*2.75e-5 - 0.2
    assert calibrate_raw_array(np.array([10000]), "landsat_c2_sr")[0] == pytest.approx(0.075, abs=1e-4)
    # Sentinel-2 BOA: (DN+offset)/10000
    assert calibrate_raw_array(np.array([5000]), "s2_boa_10000")[0] == pytest.approx(0.5, abs=1e-5)
    assert calibrate_raw_array(np.array([5000]), "s2_boa_10000", boa_offset=-1000)[0] == pytest.approx(0.4, abs=1e-5)
    assert calibrate_raw_array(np.array([255]), "uint8_norm")[0] == pytest.approx(1.0)
    arr = calibrate_raw_array(np.array([0, 100]), "s2_boa_10000", nodata=0)
    assert np.isnan(arr[0]) and arr[1] == pytest.approx(0.01)

    # SCL cloud mask: 7 band S2 synthetic
    dn = _make_s2_7band(80, 90)
    p = _write_tif(
        tmp_path / "scl_scene.tif",
        dn,
        from_origin(500000.0, 3200000.0, 10.0, 10.0),
        crs="EPSG:32648",
        descriptions=S2_DESCS,
    )
    with RasterioDatasetAdapter(p) as adapter:
        prof = adapter.get_band_profile()
        assert prof.calib_mode == "s2_boa_10000"
        refl = adapter.read_reflectance((prof.green, prof.nir))
        assert refl.dtype == np.float32 and refl.shape == (2, 80, 90)
        assert refl[0, 0, 0] == pytest.approx(0.07, abs=1e-4)
        valid, cloud = adapter.get_cloud_and_valid_mask()
        assert valid.shape == (80, 90) and valid.dtype == bool
        assert cloud[15, 65]  # SCL=9 云区
        assert not valid[15, 65]
        # 2 像元膨胀缓冲（云块下边界 row 25 -> 缓冲至 row 26 附近）
        assert cloud[26, 65]
        assert not cloud[35, 65]
        assert valid[70, 50]  # 水体区有效
        rgb = adapter.read_display_rgb()
        assert rgb.shape == (80, 90, 3) and rgb.dtype == np.uint8

    # heuristic cloud mask on RGB uint8: bright white block -> heuristic_est
    rgb_data = np.zeros((3, 60, 60), dtype=np.uint8)
    rgb_data[0] = 40; rgb_data[1] = 120; rgb_data[2] = 50  # green land
    rgb_data[:, 10:20, 10:20] = 250  # white cloud
    rgb_data[:, 35:45, 35:45] = np.array([20, 80, 200], dtype=np.uint8)[:, None, None]  # water-ish
    p_rgb = _write_tif(
        tmp_path / "rgb_cloud.tif",
        rgb_data,
        from_origin(105.0, 30.0, 0.0001, 0.0001),
        crs="EPSG:4326",
    )
    with RasterioDatasetAdapter(p_rgb) as adapter:
        valid, cloud = adapter.get_cloud_and_valid_mask()
        assert cloud[15, 15]
        assert not cloud[40, 40]
        assert not valid[15, 15]
        rec = adapter.get_record()
        assert rec.cloud_source == "heuristic_est"
        assert rec.cloud_ratio is not None and rec.cloud_ratio > 0.0


def _make_texture_base(h=256, w=256, seed=7):
    rng = np.random.default_rng(seed)
    field = gaussian_filter(rng.normal(size=(h, w)), sigma=2.5)
    field = (field - field.min()) / (field.max() - field.min() + 1e-9)
    # 叠加高对比几何纹理，确保 AKAZE 有稳定特征点
    yy, xx = np.mgrid[0:h, 0:w]
    blocks = ((yy // 32) % 2) * ((xx // 32) % 2)
    tex = 0.15 + 0.25 * field + 0.25 * blocks
    return tex.astype(np.float32)


def _make_textured_pair(tmp_path, shift_px=5, ref_gsd=5.0, tgt_gsd=10.0, h=256, w=256):
    base = _make_texture_base(h, w)
    # ref: 6-band S2-like int16 reflectance*10000
    ref = np.zeros((6, h, w), dtype=np.float32)
    ref[0] = 0.10 + 0.15 * base
    ref[1] = 0.12 + 0.15 * base
    ref[2] = 0.08 + 0.12 * base
    ref[3] = 0.15 + 0.45 * base
    ref[4] = 0.38 + 0.20 * base
    ref[5] = 0.30 + 0.15 * base
    # 加入稳定水体块（应被配准特征屏蔽）
    ref[0, 80:120, 80:120] = 0.05
    ref[1, 80:120, 80:120] = 0.18
    ref[2, 80:120, 80:120] = 0.06
    ref[3, 80:120, 80:120] = 0.02
    ref[4, 80:120, 80:120] = 0.01
    ref[5, 80:120, 80:120] = 0.01
    ref_dn = np.rint(ref * 10000.0).astype(np.int16)

    th, tw = int(h * ref_gsd / tgt_gsd), int(w * ref_gsd / tgt_gsd)
    rr = (np.arange(th) + 0.5) * (tgt_gsd / ref_gsd) - 0.5
    cc = (np.arange(tw) + 0.5) * (tgt_gsd / ref_gsd) - 0.5 - shift_px
    R, C = np.meshgrid(rr, cc, indexing="ij")
    tgt = np.zeros((6, th, tw), dtype=np.int16)
    for b in range(6):
        sampled = map_coordinates(ref_dn[b].astype(np.float32), [R, C], order=1, mode="nearest")
        tgt[b] = np.rint(sampled).astype(np.int16)

    ref_path = _write_tif(
        tmp_path / "ref_5m.tif",
        ref_dn,
        from_origin(500000.0, 3200000.0, ref_gsd, ref_gsd),
        crs="EPSG:32648",
        descriptions=S2_DESCS[:6],
    )
    tgt_path = _write_tif(
        tmp_path / "target_10m.tif",
        tgt,
        from_origin(500000.0, 3200000.0, tgt_gsd, tgt_gsd),
        crs="EPSG:32648",
        descriptions=S2_DESCS[:6],
    )
    return ref_path, tgt_path


def test_feature_registration_5px_shift_rmse_under_1px(tmp_path):
    ref_path, tgt_path = _make_textured_pair(tmp_path, shift_px=5, ref_gsd=5.0, tgt_gsd=10.0)
    out = str(tmp_path / "aligned.tif")
    with RasterioDatasetAdapter(ref_path) as ref, RasterioDatasetAdapter(tgt_path) as tgt:
        result = FeatureRegistrator().align(
            ref, tgt, out, RegistrationConfig(plugin_name="feature_akaze", min_inliers=30)
        )
        assert result.reg_status == "aligned_subpixel", result.warnings
        assert result.reg_method in ("feature_akaze", "feature_orb", "feature_sift")
        assert result.reg_rmse_px is not None and result.reg_rmse_px < 1.0
        assert result.inlier_count >= 30
        assert result.inlier_ratio >= 0.25
        assert result.confidence_penalty == 0.0
        # 已知 +5 ref px 右移 -> 待配准相对基准偏移约 -5*5m = -25m
        assert abs(result.reg_shift_x_m - (-25.0)) < 8.0
        assert abs(result.reg_shift_y_m) < 8.0
        assert result.common_aoi_wkt
        assert os.path.exists(result.aligned_target_path)
        assert os.path.exists(result.aligned_valid_mask_path)

        with rasterio.open(out) as al:
            assert (al.height, al.width) == (ref.height, ref.width)
            assert al.crs.to_string() == "EPSG:32648"
            assert al.transform.almost_equals(ref.transform)


def test_registration_fallback_grid_only_on_textureless(tmp_path):
    # 纯水面/无纹理影像（各波段常量）
    def textureless(scale, h=64, w=64, size=None):
        refl = np.zeros((6, h, w), dtype=np.float32)
        refl[0] = 0.04; refl[1] = 0.15; refl[2] = 0.06
        refl[3] = 0.02; refl[4] = 0.01; refl[5] = 0.01
        return np.rint(refl * 10000.0).astype(np.int16)

    ref_path = _write_tif(
        tmp_path / "flat_ref.tif",
        textureless(5.0, 80, 80),
        from_origin(500000.0, 3200000.0, 5.0, 5.0),
        crs="EPSG:32648",
        descriptions=S2_DESCS[:6],
    )
    tgt_path = _write_tif(
        tmp_path / "flat_tgt.tif",
        textureless(10.0, 40, 40),
        from_origin(500000.0, 3200000.0, 10.0, 10.0),
        crs="EPSG:32648",
        descriptions=S2_DESCS[:6],
    )
    out = str(tmp_path / "flat_aligned.tif")
    with RasterioDatasetAdapter(ref_path) as ref, RasterioDatasetAdapter(tgt_path) as tgt:
        result = FeatureRegistrator().align(ref, tgt, out, RegistrationConfig(plugin_name="feature_akaze"))
        assert result.reg_status == "failed_fallback"
        assert result.reg_method == "grid_only"
        assert result.confidence_penalty == pytest.approx(0.35)
        assert result.warnings and any("回退" in w or "不足" in w or "失败" in w for w in result.warnings)
        assert os.path.exists(out)

        out2 = str(tmp_path / "grid_aligned.tif")
        g = GridAlignRegistrator().align(ref, tgt, out2, RegistrationConfig(plugin_name="grid_only"))
        assert g.reg_status == "grid_only"
        assert g.reg_method == "grid_only"
        assert g.confidence_penalty == 0.0
        with rasterio.open(out2) as al:
            assert (al.height, al.width) == (ref.height, ref.width)
            assert al.transform.almost_equals(ref.transform)
        with rasterio.open(g.aligned_valid_mask_path) as vm:
            assert (vm.height, vm.width) == (ref.height, ref.width)
            assert set(np.unique(vm.read(1)).tolist()) <= {0, 1}


def test_batch_discover_images_and_process_directory_patterns_recursive(tmp_path, monkeypatch):
    from pathlib import Path as _Path
    from src.detection.batch import BatchProcessor, discover_images

    root = tmp_path / "imgs"
    sub = root / "sub"
    sub.mkdir(parents=True)
    for p in (root / "a.tif", root / "b.TIF", sub / "c.tif", root / "d.jp2", sub / "e.jp2"):
        p.write_bytes(b"x")

    found = discover_images(str(root), patterns=["*.tif"], recursive=False)
    names = sorted(p.name for p in found)
    assert "a.tif" in names and "b.TIF" in names or "b.tif" in names
    assert "c.tif" not in names
    found_rec = discover_images(str(root), patterns=["*.tif"], recursive=True)
    assert {p.name for p in found_rec} >= {"a.tif", "b.TIF", "c.tif"} or {p.name for p in found_rec} >= {"a.tif", "b.tif", "c.tif"}
    found_jp2 = discover_images(str(root), patterns=["*.jp2"], recursive=False)
    assert {p.name for p in found_jp2} == {"d.jp2"}

    # process_directory 真正使用 patterns/recursive（monkeypatch 掉重型分析器）
    calls = []

    class DummyAnalyzer:
        def __init__(self, **kwargs):
            pass

        def analyze_single_image(self, path, **kwargs):
            calls.append(_Path(path).name)
            return {
                "输入影像": path, "状态": "成功",
                "水域分析": {"总水域数量": 0, "总水域面积_亩": 0.0},
                "四乱检测": {"总检测数": 0, "涉水数量": 0},
            }

    monkeypatch.setattr("src.detection.batch.WaterAnalyzer", DummyAnalyzer)
    bp = BatchProcessor(output_dir=str(tmp_path / "batch_out"))
    bp.process_directory(str(root), patterns=["*.jp2"], recursive=False)
    assert calls == ["d.jp2"]
    calls.clear()
    bp.process_directory(str(root), patterns=["*.tif"], recursive=True)
    assert set(calls) == {"a.tif", "b.TIF", "c.tif"} or set(calls) == {"a.tif", "b.tif", "c.tif"}


def test_closure_registration_ransac_scale_and_center_shift_gate(monkeypatch):
    from types import SimpleNamespace
    from src.core.preprocess import registration as regmod
    from src.core.preprocess.registration import FeatureRegistrator, RegistrationConfig

    ref_w, ref_h = 2000, 1000
    sx, sy = 2.0, 2.0
    work_w, work_h = int(ref_w / sx), int(ref_h / sy)
    cw_x, cw_y = ref_w / (2.0 * sx), ref_h / (2.0 * sy)  # 工作尺度图像中心
    theta = math.radians(1.0)  # 合法微旋转（<2°）
    # 绕图像中心旋转 1°：原点平移较大（≈17.8 全分辨率像素→177m>50m），但中心位移≈0
    M_work = np.array([
        [math.cos(theta), -math.sin(theta), cw_x - math.cos(theta) * cw_x + math.sin(theta) * cw_y],
        [math.sin(theta), math.cos(theta), cw_y - math.sin(theta) * cw_x - math.cos(theta) * cw_y],
    ], dtype=np.float64)
    pts_t = np.array([[cw_x + 100 * math.cos(i), cw_y + 80 * math.sin(i)] for i in range(40)], dtype=np.float32)
    pts_t[:, 0] = np.clip(pts_t[:, 0], 1, work_w - 2)
    pts_t[:, 1] = np.clip(pts_t[:, 1], 1, work_h - 2)
    hom = np.column_stack([pts_t, np.ones(len(pts_t))])
    pts_r = (hom @ M_work.T).astype(np.float32)

    calls = {"n": 0}
    class FakeDet:
        def detectAndCompute(self, gray, mask):
            calls["n"] += 1
            pts = pts_r if calls["n"] == 1 else pts_t  # 先 ref 后 target
            kps = [SimpleNamespace(pt=(float(x), float(y))) for x, y in pts]
            return kps, np.ones((len(pts), 2), dtype=np.float32)
    class FakeMatch:
        def __init__(self, i, dist):
            self.queryIdx = i; self.trainIdx = i; self.distance = dist
    class FakeMatcher:
        def __init__(self, norm):
            pass
        def knnMatch(self, desc_t, desc_r, k=2):
            return [[FakeMatch(i, 0.1), FakeMatch(i, 0.9)] for i in range(len(desc_t))]
    captured = {}
    def fake_estimate(src, dst, method=None, ransacReprojThreshold=None):
        captured["thresh"] = ransacReprojThreshold
        return M_work.copy(), np.ones((len(src), 1), dtype=np.uint8)
    monkeypatch.setattr(regmod.cv2, "AKAZE_create", lambda *a, **k: FakeDet(), raising=False)
    monkeypatch.setattr(regmod.cv2, "BFMatcher", FakeMatcher)
    monkeypatch.setattr(regmod.cv2, "estimateAffinePartial2D", fake_estimate)

    gray = np.zeros((work_h, work_w), dtype=np.uint8)
    mask = np.full((work_h, work_w), 255, dtype=np.uint8)
    cfg = RegistrationConfig(plugin_name="feature_akaze", ransac_reproj_px=2.0, max_shift_m=50.0)
    res = FeatureRegistrator()._detect_and_estimate(
        "feature_akaze", gray, mask, gray, mask, cfg, sx, sy, 10.0, ref_w, ref_h
    )
    assert res is not None
    # RANSAC 阈值按降采样比缩小：2.0 / max(sx,sy)=1.0
    assert captured["thresh"] == pytest.approx(1.0, abs=1e-6)
    # 中心位移门禁：合法微旋转在中心的位移≈0，不再因原点杠杆偏移误触 max_shift_m
    assert res["pass_gates"] is True, res["gate_reasons"]
    assert abs(res["shift_x_m"]) < 5.0 and abs(res["shift_y_m"]) < 5.0
