"""模块一：遥感影像数据管理（ImageCatalog）。

SQLite 元数据持久化、采集时间解析、导入质检门禁与多期序列分组。
仅写入应用自建 SQLite 库，不连接任何外部/生产数据库。
"""

from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union

from src.core.catalog.time_parser import parse_image_time
from src.core.raster.adapter import (
    BandProfile,
    ImageRecord,
    MissingCRSError,
    RasterioDatasetAdapter,
)


class MissingTimeError(ValueError):
    """多期分组时存在未解析采集时间的影像（须用户补填后才能排序）。"""


class CatalogImportError(ValueError):
    """栅格损坏或无法读取。"""


@dataclass
class ImageSeries:
    series_id: str
    members: List[ImageRecord] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


class ImageCatalog:
    """影像元数据注册表（SQLite）。"""

    _COLUMNS = [
        "image_id", "path", "sha256", "format", "crs", "gsd_m", "width", "height",
        "band_count", "band_profile_json", "valid_footprint_wkt", "valid_pixel_ratio",
        "cloud_ratio", "cloud_source", "nodata", "image_time", "image_time_source",
        "sensor", "warnings_json",
    ]

    def __init__(self, db_path: str = "data/output/image_catalog.sqlite"):
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        defs = []
        for c in self._COLUMNS:
            if c == "image_id":
                continue
            if c in ("path", "sha256", "format", "crs", "band_profile_json",
                     "valid_footprint_wkt", "cloud_source", "image_time",
                     "image_time_source", "sensor", "warnings_json"):
                defs.append(f"{c} TEXT")
            elif c in ("gsd_m", "valid_pixel_ratio", "cloud_ratio", "nodata"):
                defs.append(f"{c} REAL")
            else:
                defs.append(f"{c} INTEGER")
        self._conn.execute(
            f"CREATE TABLE IF NOT EXISTS images (image_id TEXT PRIMARY KEY, {', '.join(defs)})"
        )
        self._conn.commit()

    @staticmethod
    def _to_row(record: ImageRecord) -> dict:
        profile_dict = asdict(record.band_profile)
        return {
            "image_id": record.image_id,
            "path": record.path,
            "sha256": record.sha256,
            "format": record.format,
            "crs": record.crs,
            "gsd_m": record.gsd_m,
            "width": record.width,
            "height": record.height,
            "band_count": record.band_count,
            "band_profile_json": json.dumps(profile_dict, ensure_ascii=False),
            "valid_footprint_wkt": record.valid_footprint_wkt,
            "valid_pixel_ratio": record.valid_pixel_ratio,
            "cloud_ratio": record.cloud_ratio,
            "cloud_source": record.cloud_source,
            "nodata": record.nodata,
            "image_time": record.image_time,
            "image_time_source": record.image_time_source,
            "sensor": record.sensor,
            "warnings_json": json.dumps(record.warnings or [], ensure_ascii=False),
        }

    @staticmethod
    def _from_row(row: sqlite3.Row) -> ImageRecord:
        profile_data = json.loads(row["band_profile_json"] or "{}")
        profile = BandProfile(**{k: v for k, v in profile_data.items() if k in BandProfile.__dataclass_fields__})
        return ImageRecord(
            image_id=row["image_id"],
            path=row["path"],
            sha256=row["sha256"],
            format=row["format"],
            crs=row["crs"],
            gsd_m=float(row["gsd_m"]) if row["gsd_m"] is not None else 0.0,
            width=int(row["width"]),
            height=int(row["height"]),
            band_count=int(row["band_count"]),
            band_profile=profile,
            valid_footprint_wkt=row["valid_footprint_wkt"] or "",
            valid_pixel_ratio=float(row["valid_pixel_ratio"] or 0.0),
            cloud_ratio=float(row["cloud_ratio"]) if row["cloud_ratio"] is not None else None,
            cloud_source=row["cloud_source"] or "none",
            nodata=float(row["nodata"]) if row["nodata"] is not None else None,
            image_time=row["image_time"] or "",
            image_time_source=row["image_time_source"] or "unknown",
            sensor=row["sensor"] or "unknown",
            warnings=json.loads(row["warnings_json"] or "[]"),
        )

    def register(
        self,
        path: str,
        user_time: Optional[str] = None,
        image_id: Optional[str] = None,
    ) -> ImageRecord:
        """读取并质检一张影像，写入 SQLite 注册表。"""
        p = str(path)
        try:
            with RasterioDatasetAdapter(p) as adapter:
                record = adapter.get_record()
        except MissingCRSError:
            raise
        except Exception as e:
            raise CatalogImportError(f"无法读取栅格（可能损坏或非 GeoTIFF）：{p}: {e}") from e

        # 若标签/文件名未解析出时间且用户显式提供，则采用 user_input（优先级低于标签/文件名）
        if not record.image_time and user_time:
            t, src = parse_image_time("", tags=None, user_time=user_time)
            if t:
                record = replace(record, image_time=t, image_time_source=src)
                record.warnings = [w for w in record.warnings if "影像时间未解析" not in w]
        if image_id:
            record = replace(record, image_id=str(image_id))

        row = self._to_row(record)
        placeholders = ", ".join(["?"] * len(self._COLUMNS))
        self._conn.execute(
            f"INSERT OR REPLACE INTO images ({', '.join(self._COLUMNS)}) VALUES ({placeholders})",
            [row[c] for c in self._COLUMNS],
        )
        self._conn.commit()
        return record

    def get(self, image_id: str) -> Optional[ImageRecord]:
        cur = self._conn.execute("SELECT * FROM images WHERE image_id = ?", (image_id,))
        row = cur.fetchone()
        return self._from_row(row) if row is not None else None

    def list_images(self) -> List[ImageRecord]:
        cur = self._conn.execute("SELECT * FROM images ORDER BY image_time, image_id")
        return [self._from_row(r) for r in cur.fetchall()]

    def find_by_path(self, path: str) -> Optional[ImageRecord]:
        cur = self._conn.execute(
            "SELECT * FROM images WHERE path IN (?, ?) ORDER BY image_id LIMIT 1",
            (str(path), os.path.abspath(str(path))),
        )
        row = cur.fetchone()
        return self._from_row(row) if row is not None else None

    def get_or_register(self, path: str, **kwargs) -> ImageRecord:
        rec = self.find_by_path(path)
        if rec is not None:
            return rec
        return self.register(path, **kwargs)

    def build_series(
        self,
        members: Union[Sequence[ImageRecord], Sequence[str]],
        series_id: str = "S1",
    ) -> ImageSeries:
        """按采集时间排序构造 ImageSeries；缺失时间直接阻断并抛 MissingTimeError。"""
        records: List[ImageRecord] = []
        for m in members:
            if isinstance(m, str):
                rec = self.get(m)
                if rec is None:
                    raise KeyError(f"影像未注册: {m}")
                records.append(rec)
            else:
                records.append(m)
        missing = [r.image_id for r in records if not r.image_time]
        if missing:
            raise MissingTimeError(
                f"以下影像缺少采集时间，无法排序：{', '.join(missing)}；请用户补填后再进行多期对比"
            )
        ordered = sorted(records, key=lambda r: (r.image_time, r.image_id))
        warnings: List[str] = []
        if ordered:
            gsds = [r.gsd_m for r in ordered if r.gsd_m and r.gsd_m > 0]
            if gsds and max(gsds) / max(min(gsds), 1e-9) > 1.5:
                warnings.append(
                    f"序列内分辨率差异较大：{min(gsds):.2f} m ~ {max(gsds):.2f} m，建议先重采样对齐"
                )
            crs_set = {r.crs for r in ordered if r.crs}
            if len(crs_set) > 1:
                warnings.append(f"序列内存在多个 CRS：{', '.join(sorted(crs_set))}，对比前需统一网格")
        return ImageSeries(series_id=series_id, members=ordered, warnings=warnings)

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "ImageCatalog":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
