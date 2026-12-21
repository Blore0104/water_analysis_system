"""模块四：水域属性 SQLite / GeoPackage 持久化仓储。"""

from __future__ import annotations

import json
import math
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import geopandas as gpd
import pandas as pd

from src.domain.water_metrics.schema import STANDARD_FIELDS


def _py(v):
    if v is None:
        return None
    if isinstance(v, (bool,)):
        return int(v)
    if hasattr(v, "item"):
        try:
            v = v.item()
        except Exception:
            pass
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


class WaterRepository:
    """水域属性 SQLite 台账（仅应用自建库；可累计多期 image_id）。"""

    def __init__(self, db_path: str = "data/output/water_properties.sqlite"):
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cols = []
        for f in STANDARD_FIELDS:
            if f in ("admin_cross", "natural_fluctuation"):
                cols.append(f"{f} INTEGER")
            elif f in ("image_time", "image_time_source", "image_id", "change_status",
                       "prev_image_time", "name", "name_source", "water_type", "water_type_cn",
                       "type_source", "admin_province", "admin_city", "admin_county",
                       "admin_name_full", "admin_source", "confidence_level", "confidence_basis"):
                cols.append(f"{f} TEXT")
            else:
                cols.append(f"{f} REAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS water_bodies ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            + ", ".join(cols)
            + ", geometry_wkt TEXT, source_crs TEXT, created_at TEXT)"
        )
        self._conn.commit()

    def insert_gdf(self, gdf: gpd.GeoDataFrame, image_id: Optional[str] = None,
                   replace_image: bool = True) -> int:
        if gdf is None or len(gdf) == 0:
            return 0
        if replace_image and image_id:
            self._conn.execute("DELETE FROM water_bodies WHERE image_id = ?", (str(image_id),))
        elif replace_image and "image_id" in gdf.columns and len(gdf) > 0:
            first_id = gdf["image_id"].iloc[0]
            if first_id:
                self._conn.execute("DELETE FROM water_bodies WHERE image_id = ?", (str(first_id),))
        insert_cols = ["geometry_wkt", "source_crs", "created_at"] + list(STANDARD_FIELDS)
        placeholders = ", ".join(["?"] * len(insert_cols))
        now = datetime.now().isoformat(timespec="seconds")
        source_crs = str(gdf.crs) if gdf.crs is not None else ""
        rows = []
        for _, r in gdf.iterrows():
            geom = r.get("geometry")
            vals = [
                geom.wkt if geom is not None and not geom.is_empty else "",
                source_crs,
                now,
            ]
            for f in STANDARD_FIELDS:
                vals.append(_py(r.get(f)))
            rows.append(vals)
        self._conn.executemany(
            f"INSERT INTO water_bodies ({', '.join(insert_cols)}) VALUES ({placeholders})",
            rows,
        )
        self._conn.commit()
        return len(rows)

    def query(
        self,
        image_id: Optional[str] = None,
        water_type: Optional[str] = None,
        admin_source: Optional[str] = None,
        image_time: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if image_id:
            clauses.append("image_id = ?")
            params.append(image_id)
        if water_type:
            clauses.append("water_type = ?")
            params.append(water_type)
        if admin_source:
            clauses.append("admin_source = ?")
            params.append(admin_source)
        if image_time:
            clauses.append("image_time = ?")
            params.append(image_time)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        cur = self._conn.execute(f"SELECT * FROM water_bodies{where} ORDER BY image_time, id", params)
        return [dict(r) for r in cur.fetchall()]

    def count(self) -> int:
        cur = self._conn.execute("SELECT COUNT(*) AS n FROM water_bodies")
        return int(cur.fetchone()["n"])

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "WaterRepository":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def save_water_gpkg(
    gdf: gpd.GeoDataFrame,
    gpkg_path: str,
    layer: str = "water_bodies",
    extra_layers: Optional[Dict[str, Optional[gpd.GeoDataFrame]]] = None,
) -> str:
    """写出 GeoPackage（默认 EPSG:4326；空表也写出合法图层）。"""
    Path(gpkg_path).parent.mkdir(parents=True, exist_ok=True)
    if os.path.exists(gpkg_path):
        os.remove(gpkg_path)
    out = gdf.copy() if gdf is not None else gpd.GeoDataFrame(columns=["geometry"], crs="EPSG:4326")
    if out.crs is None:
        out = out.set_crs("EPSG:4326")
    out.to_file(gpkg_path, layer=layer, driver="GPKG")
    for name, layer_gdf in (extra_layers or {}).items():
        if layer_gdf is None or len(layer_gdf) == 0:
            continue
        lg = layer_gdf.copy()
        if lg.crs is None:
            lg = lg.set_crs("EPSG:4326")
        lg.to_file(gpkg_path, layer=name, driver="GPKG")
    return str(gpkg_path)
