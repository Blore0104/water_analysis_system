"""
从 AWS Sentinel-2 L2A 下载含 NIR 波段的多光谱影像并合成 GeoTIFF

功能：根据 Sentinel-2 瓦片号(如 48RXT) + 目标区域，用 GDAL /vsicurl/ 远程读取
B02(蓝)/B03(绿)/B04(红)/B08(近红外) 四个波段，裁剪到目标区域，
合成为 4 波段 GeoTIFF（波段顺序 R,G,B,NIR），供水域分析系统检测。

依赖: rasterio(含 GDAL /vsicurl), numpy, pyproj

用法:
    # 指定瓦片号 + 中心经纬度 + 区域大小
    python download_sentinel2.py --tile 48RXT --lon 106.4891 --lat 29.669 --size 10 --out data/nir_test/

    # 只列出瓦片的可用日期
    python download_sentinel2.py --tile 48RXT --list-dates

如何找瓦片号：
    - 经纬度 → UTM zone + latitude band: 如重庆 106.5E,29.7N → zone 48, band R
    - 访问 https://sentinel-s2-l2a.s3.amazonaws.com/?list-type=2&prefix=tiles/48/R/&delimiter=/
      列出 48R 下的 square(如 VT, XT)，再下载 tileInfo.json 看几何范围确认
    - 或用在线工具: https://eatlas.org.au/sentinel-2-tiling 等
"""
import os
import sys
import argparse
import urllib.request
import re
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.enums import ColorInterp, Resampling
from rasterio.windows import Window
from pyproj import Transformer

os.environ['GDAL_HTTP_MAX_RETRY'] = '5'
os.environ['CPL_VSIL_CURL_ALLOWED_EXTENSIONS'] = '.jp2,.tif,.xml'

S2 = 'https://sentinel-s2-l2a.s3.amazonaws.com'
# 波段: 系统期望 R,G,B,NIR 顺序
BAND_FILES = {'red': 'B04.jp2', 'green': 'B03.jp2', 'blue': 'B02.jp2', 'nir': 'B08.jp2'}


def s3_list(prefix, delimiter='/'):
    """列出 S3 目录(返回子前缀列表)"""
    url = f'{S2}/?list-type=2&prefix={prefix}&delimiter={delimiter}&max-keys=200'
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    data = urllib.request.urlopen(req, timeout=60).read().decode('utf-8')
    return sorted(re.findall(rf'<Prefix>{re.escape(prefix)}([^<]+)</Prefix>', data))


def list_dates(tile):
    """列出瓦片的可用日期 (返回日期路径列表)"""
    zone, band, sq = tile[0:2], tile[2], tile[3:5]
    prefix = f'tiles/{zone}/{band}/{sq}/'
    years = s3_list(prefix)
    if not years:
        return []
    y = years[-1]
    months = s3_list(f'{prefix}{y}')
    if not months:
        return []
    m = months[-1]
    days = s3_list(f'{prefix}{y}{m}')
    if not days:
        return []
    d = days[-1]
    seqs = s3_list(f'{prefix}{y}{m}{d}')
    if not seqs:
        seqs = ['0/']
    date_seq = f'{y}{m}{d}{seqs[0]}'
    # 日期显示: 2026/9/7/0/ → 2026-09-07
    clean = f'{y}{m}{d}'.strip('/').replace('/', '-')
    return [(clean, f'{prefix}{date_seq}')]


def download(tile, date_seq, lon, lat, size_km, out_path):
    """下载并裁剪合成 4 波段 GeoTIFF"""
    zone_num = int(tile[0:2])
    t = Transformer.from_crs('EPSG:4326', f'EPSG:326{zone_num}', always_xy=True)
    e_c, n_c = t.transform(lon, lat)
    half = size_km * 500  # 米
    e_min, e_max = e_c - half, e_c + half
    n_min, n_max = n_c - half, n_c + half

    ref = f'/vsicurl/{S2}/{date_seq}R10m/B04.jp2'
    with rasterio.open(ref) as src:
        crs = src.crs
        cs = int((e_min - src.bounds.left) / src.res[0])
        ce = int((e_max - src.bounds.left) / src.res[0])
        rs = int((src.bounds.top - n_max) / src.res[1])
        re_ = int((src.bounds.top - n_min) / src.res[1])
        cs = max(0, cs); rs = max(0, rs)
        ce = min(src.width, ce); re_ = min(src.height, re_)
        win = Window(cs, rs, ce - cs, re_ - rs)
        out_transform = from_origin(e_min, n_max, src.res[0], src.res[1])
        print(f'窗口: {win.width}x{win.height} 像素', flush=True)

    data = {}
    for name, f in BAND_FILES.items():
        with rasterio.open(f'/vsicurl/{S2}/{date_seq}R10m/{f}') as src:
            data[name] = src.read(1, window=win)
        print(f'  读取 {name}({f}): {data[name].shape}', flush=True)

    # 下载 SWIR 波段(B11/B12, 20m分辨率), 重采样到10m
    # 先计算 20m 影像中的对应窗口
    with rasterio.open(f'/vsicurl/{S2}/{date_seq}R20m/B11.jp2') as src20:
        cs20 = max(0, int((e_min - src20.bounds.left) / src20.res[0]))
        ce20 = min(src20.width, int((e_max - src20.bounds.left) / src20.res[0]))
        rs20 = max(0, int((src20.bounds.top - n_max) / src20.res[1]))
        re20 = min(src20.height, int((src20.bounds.top - n_min) / src20.res[1]))
        win20 = Window(cs20, rs20, max(1, ce20 - cs20), max(1, re20 - rs20))
    from PIL import Image
    h10, w10 = data['red'].shape
    for name, f in [('swir1', 'B11.jp2'), ('swir2', 'B12.jp2')]:
        with rasterio.open(f'/vsicurl/{S2}/{date_seq}R20m/{f}') as src20:
            arr20 = src20.read(1, window=win20)
        arr10 = np.array(Image.fromarray(arr20.astype(np.float32)).resize(
            (w10, h10), Image.BILINEAR)).astype(np.int16)
        data[name] = arr10
        print(f'  读取 {name}({f}, 20m→10m): {arr10.shape}', flush=True)

    # SCL 场景分类云掩膜(20m, 最近邻重采样到10m, 作为第7波段)
    with rasterio.open(f'/vsicurl/{S2}/{date_seq}R20m/SCL.jp2') as src20:
        scl10 = src20.read(
            1, window=win20, out_shape=(h10, w10), resampling=Resampling.nearest
        ).astype(np.int16)
    data['scl'] = scl10
    print(f'  读取 scl(SCL.jp2, 20m→10m nearest): {scl10.shape}', flush=True)

    stack = np.stack([data['red'], data['green'], data['blue'], data['nir'],
                      data['swir1'], data['swir2'], data['scl']]).astype(np.int16)
    h, w = stack.shape[1], stack.shape[2]
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    profile = dict(driver='GTiff', height=h, width=w, count=7, dtype='int16',
                   crs=crs, transform=out_transform, compress='lzw')
    with rasterio.open(out_path, 'w', **profile) as dst:
        dst.write(stack)
        dst.descriptions = ('Red', 'Green', 'Blue', 'NIR', 'SWIR1', 'SWIR2', 'SCL')
        dst.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue,
                           ColorInterp.undefined, ColorInterp.undefined,
                           ColorInterp.undefined, ColorInterp.undefined)
        dst.scales = (0.0001,) * 6 + (1.0,)
    print(f'已保存: {out_path} ({w}x{h}x7, int16 反射率×10000 + SCL)', flush=True)
    return out_path


def main():
    ap = argparse.ArgumentParser(description='下载 Sentinel-2 含NIR多光谱影像')
    ap.add_argument('--tile', type=str, required=True, help='瓦片号, 如 48RXT')
    ap.add_argument('--lon', type=float, help='中心经度')
    ap.add_argument('--lat', type=float, help='中心纬度')
    ap.add_argument('--size', type=float, default=10, help='区域边长(km), 默认10')
    ap.add_argument('--out', type=str, default='data/nir_test/', help='输出目录')
    ap.add_argument('--list-dates', action='store_true', help='只列出可用日期')
    args = ap.parse_args()

    dates = list_dates(args.tile)
    if not dates:
        print(f'瓦片 {args.tile} 无可用数据'); sys.exit(1)
    print(f'瓦片 {args.tile} 最新日期: {dates[-1][0]}')

    if args.list_dates:
        for name, _ in dates:
            print(f'  {name}')
        sys.exit(0)

    if args.lon is None or args.lat is None:
        print('需要 --lon 和 --lat'); sys.exit(1)

    out = os.path.join(args.out, f's2_{args.tile}_{dates[-1][0]}_rgbnir.tif')
    download(args.tile, dates[-1][1], args.lon, args.lat, args.size, out)
    print(f'\n完成! 输出: {out}')


if __name__ == '__main__':
    main()
