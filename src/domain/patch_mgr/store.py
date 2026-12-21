"""变化图斑 SQLite / GeoPackage 台账与复核状态流转。"""

from __future__ import annotations

import json
import math
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import geopandas as gpd
from shapely import wkt as shapely_wkt

from src.domain.water_metrics.schema import CHANGE_STANDARD_FIELDS

REVIEW_STATUS_CODES = ["pending_review", "confirmed_clue", "excluded_natural", "false_positive", "rectified"]
CODE_TO_CN = {
    "pending_review": "待核查",
    "confirmed_clue": "疑似确认",
    "excluded_natural": "自然波动",
    "false_positive": "误报排除",
    "rectified": "已整改",
}
CN_TO_CODE = {v: k for k, v in CODE_TO_CN.items()}
ALLOWED_TRANSITIONS = {
    "pending_review": {"confirmed_clue", "excluded_natural", "false_positive", "rectified"},
    "confirmed_clue": {"false_positive", "excluded_natural", "pending_review", "rectified"},
    "excluded_natural": {"confirmed_clue", "false_positive", "pending_review"},
    "false_positive": {"pending_review"},
    "rectified": {"confirmed_clue", "false_positive", "pending_review"},
}


def normalize_review_status(value: Any) -> str:
    s = str(value or "").strip()
    if s in CODE_TO_CN:
        return s
    if s in CN_TO_CODE:
        return CN_TO_CODE[s]
    return "pending_review"


def _py(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return int(v)
    if hasattr(v, "item"):
        try:
            v = v.item()
        except Exception:
            pass
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


class PatchStore:
    """变化图斑台账（SQLite）+ GeoPackage 导出 + 人工复核状态机。"""

    _TEXT_COLS = {
        "patch_id", "entity_id", "location_desc", "near_water_name", "water_relation",
        "mgmt_zone_source", "scope_source", "scope_notice", "admin_province", "admin_city",
        "admin_county", "admin_name_full", "admin_source", "change_type", "change_type_cn",
        "change_status", "siluan_type", "siluan_type_en", "prev_image_time", "prev_image_id",
        "curr_image_time", "curr_image_id", "change_desc", "evidence_chain", "confidence_level",
        "confidence_basis", "review_priority", "compare_img_path", "before_img_path",
        "after_img_path", "compare_error", "geom_quality", "source_crs", "review_status",
        "reviewer", "review_time", "review_note", "disclaimer",
    }

    def __init__(self, db_path: str = "data/output/patch_ledger.sqlite"):
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        defs = []
        for f in CHANGE_STANDARD_FIELDS:
            if f == "patch_id":
                continue
            if f in self._TEXT_COLS:
                defs.append(f"{f} TEXT")
            elif f in ("admin_cross", "natural_fluctuation"):
                defs.append(f"{f} INTEGER")
            else:
                defs.append(f"{f} REAL")
        defs += ["review_status_cn TEXT", "review_log_json TEXT", "evidence_chain_json TEXT",
                 "natural_basis TEXT", "geometry_wkt TEXT", "created_at TEXT"]
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS change_patches ("
            "patch_id TEXT PRIMARY KEY, " + ", ".join(defs) + ")"
        )
        self._conn.commit()

    def _row_from_gdf_row(self, row, existing: Optional[sqlite3.Row] = None) -> Dict[str, Any]:
        code = normalize_review_status(row.get("review_status", "pending_review"))
        if existing is not None:
            # 重新入库时保留已有复核状态与日志
            prev_code = existing["review_status"] or "pending_review"
            code = normalize_review_status(prev_code)
            reviewer = existing["reviewer"] or ""
            review_time = existing["review_time"] or ""
            review_note = existing["review_note"] or ""
            log_json = existing["review_log_json"] or "[]"
        else:
            reviewer = str(row.get("reviewer", "") or "")
            review_time = str(row.get("review_time", "") or "")
            review_note = str(row.get("review_note", "") or "")
            log_json = "[]"
        out: Dict[str, Any] = {}
        for f in CHANGE_STANDARD_FIELDS:
            if f == "review_status":
                out[f] = code
            else:
                out[f] = _py(row.get(f))
        out["review_status_cn"] = CODE_TO_CN.get(code, "待核查")
        out["review_status"] = code
        out["reviewer"] = reviewer
        out["review_time"] = review_time
        out["review_note"] = review_note
        out["review_log_json"] = log_json
        out["evidence_chain_json"] = str(row.get("evidence_chain_json", "") or "")
        out["natural_basis"] = str(row.get("natural_basis", "") or "")
        geom = row.get("geometry")
        out["geometry_wkt"] = geom.wkt if geom is not None and not geom.is_empty else ""
        out["created_at"] = datetime.now().isoformat(timespec="seconds")
        return out

    def upsert_gdf(self, gdf: gpd.GeoDataFrame) -> int:
        if gdf is None or len(gdf) == 0:
            return 0
        cols = (["patch_id"] + [c for c in CHANGE_STANDARD_FIELDS if c != "patch_id"]
                + ["review_status_cn", "review_log_json", "evidence_chain_json",
                   "natural_basis", "geometry_wkt", "created_at"])
        n = 0
        for _, row in gdf.iterrows():
            pid = str(row.get("patch_id", "") or "")
            if not pid:
                continue
            existing = self._conn.execute(
                "SELECT * FROM change_patches WHERE patch_id = ?", (pid,)
            ).fetchone()
            rec = self._row_from_gdf_row(row, existing)
            placeholders = ", ".join(["?"] * len(cols))
            self._conn.execute(
                f"INSERT OR REPLACE INTO change_patches ({', '.join(cols)}) VALUES ({placeholders})",
                [rec.get(c) for c in cols],
            )
            n += 1
        self._conn.commit()
        return n

    def get(self, patch_id: str) -> Optional[Dict[str, Any]]:
        r = self._conn.execute("SELECT * FROM change_patches WHERE patch_id = ?", (patch_id,)).fetchone()
        return dict(r) if r is not None else None

    def query(
        self,
        admin: Optional[str] = None,
        siluan_type: Optional[str] = None,
        siluan_type_en: Optional[str] = None,
        min_confidence: Optional[float] = None,
        review_status: Optional[str] = None,
        water_relation: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if admin:
            clauses.append(
                "(admin_province LIKE ? OR admin_city LIKE ? OR admin_county LIKE ? OR admin_name_full LIKE ?)"
            )
            like = f"%{admin}%"
            params.extend([like, like, like, like])
        if siluan_type:
            clauses.append("(siluan_type = ? OR siluan_type_en = ?)")
            params.extend([siluan_type, siluan_type])
        if siluan_type_en:
            clauses.append("siluan_type_en = ?")
            params.append(siluan_type_en)
        if min_confidence is not None:
            clauses.append("confidence >= ?")
            params.append(float(min_confidence))
        if review_status:
            code = normalize_review_status(review_status)
            clauses.append("review_status = ?")
            params.append(code)
        if water_relation:
            clauses.append("water_relation = ?")
            params.append(water_relation)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        cur = self._conn.execute(
            f"SELECT * FROM change_patches{where} ORDER BY patch_id", params
        )
        return [dict(r) for r in cur.fetchall()]

    def update_review(
        self,
        patch_id: str,
        new_status: str,
        reviewer: str = "",
        note: str = "",
    ) -> Dict[str, Any]:
        cur = self.get(patch_id)
        if cur is None:
            raise KeyError(f"图斑不存在: {patch_id}")
        old_code = normalize_review_status(cur.get("review_status", "pending_review"))
        new_code = normalize_review_status(new_status)
        if new_code == old_code:
            raise ValueError(f"不允许的复核状态流转：状态未变化（{old_code}）")
        if new_code not in ALLOWED_TRANSITIONS.get(old_code, set()):
            raise ValueError(f"不允许的复核状态流转：{old_code} -> {new_code} 不被允许")
        now = datetime.now().isoformat(timespec="seconds")
        try:
            log = json.loads(cur.get("review_log_json") or "[]")
        except Exception:
            log = []
        log.append({
            "time": now, "from": old_code, "to": new_code,
            "reviewer": reviewer or "", "note": note or "",
        })
        self._conn.execute(
            "UPDATE change_patches SET review_status = ?, review_status_cn = ?, reviewer = ?, "
            "review_time = ?, review_note = ?, review_log_json = ? WHERE patch_id = ?",
            (new_code, CODE_TO_CN.get(new_code, "待核查"), reviewer or "",
             now, note or "", json.dumps(log, ensure_ascii=False), patch_id),
        )
        self._conn.commit()
        return self.get(patch_id) or {}

    def to_gdf(self, rows: Optional[List[Dict[str, Any]]] = None) -> gpd.GeoDataFrame:
        rows = self.query() if rows is None else rows
        cols = list(CHANGE_STANDARD_FIELDS) + [
            "review_status_cn", "review_log_json", "evidence_chain_json", "natural_basis"
        ]
        if not rows:
            return gpd.GeoDataFrame(columns=cols + ["geometry"], geometry="geometry", crs="EPSG:4326")
        polys = []
        geoms = []
        for r in rows:
            polys.append({c: r.get(c) for c in cols})
            try:
                geoms.append(shapely_wkt.loads(r["geometry_wkt"]))
            except Exception:
                geoms.append(None)
        return gpd.GeoDataFrame(polys, geometry=geoms, crs="EPSG:4326")

    def export_gpkg(self, gpkg_path: str, layer: str = "change_patches") -> str:
        gdf = self.to_gdf()
        Path(gpkg_path).parent.mkdir(parents=True, exist_ok=True)
        if os.path.exists(gpkg_path):
            os.remove(gpkg_path)
        gdf.to_file(gpkg_path, layer=layer, driver="GPKG")
        return str(gpkg_path)

    def count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) AS n FROM change_patches").fetchone()["n"])

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "PatchStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
