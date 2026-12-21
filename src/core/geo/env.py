"""统一的环境初始化：PROJ 数据路径与 BLAS 线程数。

部分 Windows 机器设置了指向旧版 PostGIS 的 PROJ_LIB/PROJ_DATA，会导致 rasterio/pyproj
报 ``DATABASE.LAYOUT.VERSION.MINOR`` 不兼容。这里统一指向 rasterio 自带的 proj_data。
"""

from __future__ import annotations

import os


def configure_proj_data() -> str | None:
    """将 PROJ_LIB/PROJ_DATA 指向 rasterio 随包 proj_data（若存在）。"""
    try:
        import rasterio

        proj_data = os.path.join(os.path.dirname(rasterio.__file__), "proj_data")
        if os.path.isdir(proj_data):
            os.environ["PROJ_LIB"] = proj_data
            os.environ["PROJ_DATA"] = proj_data
            return proj_data
    except Exception:
        pass
    return None


def configure_blas_threads() -> None:
    """限制 BLAS 线程数，防止大图运算 OOM（与 run.py 保持一致）。"""
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(key, "1")


configure_proj_data()
configure_blas_threads()
