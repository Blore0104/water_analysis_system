"""影像采集时间解析：TIFF 标签 / 元数据 > 文件名日期 > 用户显式传入。"""

from __future__ import annotations

import os
import re
from datetime import datetime
from typing import Mapping, Optional, Tuple

_DATE_TOKEN_RE = re.compile(
    r"(?<!\d)((?:19|20)\d{2})[-_.]?(0[1-9]|1[0-2])[-_.]?(0[1-9]|[12]\d|3[01])"
    r"(?:[T_\-. ]?(\d{2})(\d{2})(\d{2}))?(?!\d)"
)

_TAG_KEYS = (
    "TIFFTAG_DATETIME",
    "ACQUISITION_DATETIME",
    "ACQUISITION_DATE",
    "ACQUISITION_TIME",
    "IMAGING_DATE",
    "IMAGE_DATE",
    "DATETIME",
    "DATE",
    "creation_time",
    "time_start",
)


def _format_dt(year: str, month: str, day: str, hh: str = "", mm: str = "", ss: str = "") -> Optional[str]:
    try:
        y, m, d = int(year), int(month), int(day)
        if not (1900 <= y <= 2100):
            return None
        if hh and mm and ss:
            dt = datetime(y, m, d, int(hh), int(mm), int(ss))
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        dt = datetime(y, m, d)
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return None


def _parse_text(text: str) -> Optional[str]:
    if not text:
        return None
    s = str(text).strip()
    if not s:
        return None
    # 常见 TIFF/GDAL 日期时间格式
    for fmt in (
        "%Y:%m:%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d",
        "%Y-%m-%d",
        "%Y%m%d",
        "%Y%m%d%H%M%S",
    ):
        try:
            dt = datetime.strptime(s, fmt)
            if "%H" in fmt:
                return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            return dt.strftime("%Y-%m-%d")
        except Exception:
            continue
    m = _DATE_TOKEN_RE.search(s)
    if m:
        return _format_dt(*m.groups())
    return None


def parse_time_from_tags(tags: Optional[Mapping[str, object]]) -> Tuple[str, str]:
    """从 GDAL/TIFF 标签解析；返回 (iso_time, source)。"""
    if not tags:
        return "", ""
    lower_keys = {str(k).strip().lower(): k for k in tags.keys()}
    for key in _TAG_KEYS:
        real_key = lower_keys.get(key.lower())
        if real_key is None:
            continue
        val = _parse_text(str(tags.get(real_key, "")))
        if val:
            source = "tifftag" if str(real_key).upper().startswith("TIFFTAG") else "metadata"
            return val, source
    return "", ""


def parse_time_from_filename(path: str) -> str:
    name = os.path.basename(str(path))
    # 先找带时间的完整 token，再退化为日期
    for m in _DATE_TOKEN_RE.finditer(name):
        val = _format_dt(*m.groups())
        if val:
            return val
    return ""


def parse_image_time(
    path: str,
    tags: Optional[Mapping[str, object]] = None,
    user_time: Optional[str] = None,
) -> Tuple[str, str]:
    """
    返回 (image_time, image_time_source)。
    优先级：TIFF标签/元数据 > 文件名日期 > 用户显式传入；无法解析返回 ("", "unknown")。
    source ∈ {"tifftag", "metadata", "filename", "user_input", "unknown"}。
    """
    t, src = parse_time_from_tags(tags)
    if t:
        return t, src
    t = parse_time_from_filename(path)
    if t:
        return t, "filename"
    if user_time:
        t = _parse_text(str(user_time))
        if t:
            return t, "user_input"
    return "", "unknown"
