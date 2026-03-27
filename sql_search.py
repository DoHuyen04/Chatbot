"""
SQL search helpers for pricing questions.
Uses SQL Server as source of truth for latest prices and stock.
"""

from __future__ import annotations

import os
import re
from typing import List, Dict, Optional

import pyodbc
from dotenv import load_dotenv

load_dotenv()

DB_SERVER = os.environ.get("DB_SERVER", "HUYENPEA")
DB_NAME = os.environ.get("DB_NAME", "WebBanXeMay")
DB_USER = os.environ.get("DB_USER", "")
DB_PASSWORD = os.environ.get("DB_PASSWORD", "")

# Simple Vietnamese stopwords to strip from the hint extraction
_STOPWORDS = {
    "gia", "giá", "bao", "nhiu", "nhieu", "nhiêu", "bao", "nhiêu",
    "nhieu", "bao", "nhieu", "tien", "tiền", "là", "còn", "khong",
    "không", "ko", "xe", "xe", "máy", "may", "của", "nao", "nào",
    "honda", "yamaha", "suzuki", "kawasaki", "cho", "mua", "bán", "ban",
    "nhiu", "nha", "nhà", "giup", "giúp", "hoi", "hỏi", "bao", "nhiu",
}


def _format_price(gia) -> str:
    if gia is None:
        return "Liên hệ"
    try:
        return f"{int(gia):,} đ".replace(",", ".")
    except Exception:
        return str(gia)


def _get_connection():
    drivers = [
        "ODBC Driver 18 for SQL Server",
        "ODBC Driver 17 for SQL Server",
        "ODBC Driver 13 for SQL Server",
        "SQL Server Native Client 11.0",
        "SQL Server",
    ]
    available = [d for d in pyodbc.drivers() if "SQL" in d or "ODBC" in d]
    driver = next((d for d in drivers if d in available), available[0] if available else "SQL Server")

    if DB_USER:
        conn_str = (
            f"DRIVER={{{driver}}};"
            f"SERVER={DB_SERVER};"
            f"DATABASE={DB_NAME};"
            f"UID={DB_USER};"
            f"PWD={DB_PASSWORD};"
            "TrustServerCertificate=yes;"
        )
    else:
        conn_str = (
            f"DRIVER={{{driver}}};"
            f"SERVER={DB_SERVER};"
            f"DATABASE={DB_NAME};"
            "Trusted_Connection=yes;"
            "TrustServerCertificate=yes;"
        )
    return pyodbc.connect(conn_str, timeout=5)


def _extract_tokens(message: str) -> List[str]:
    cleaned = re.sub(r"[^0-9a-zA-ZÀ-ỹ\s]", " ", message.lower())
    tokens = [t for t in cleaned.split() if len(t) > 2 and t not in _STOPWORDS]
    return tokens


def search_price(message: str, top_n: int = 5) -> List[Dict]:
    tokens = _extract_tokens(message)
    if not tokens:
        tokens = _extract_tokens(message.strip())
    if not tokens:
        return []

    conditions = " AND ".join(["TenSP LIKE ?" for _ in tokens])
    patterns = [f"%{t}%" for t in tokens]

    sql = f"""
        SELECT TOP (?) TenSP, Gia, SoLuong, CC
        FROM [dbo].[SanPhams]
        WHERE IsActive = 1 AND {conditions}
        ORDER BY TenSP
    """

    try:
        with _get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, top_n, *patterns)
            rows = cursor.fetchall()
            columns = [c[0] for c in cursor.description]
            return [dict(zip(columns, row)) for row in rows]
    except Exception:
        return []


def format_price_rows(rows: List[Dict]) -> str:
    if not rows:
        return ""
    lines: List[str] = []
    for r in rows:
        price = _format_price(r.get("Gia"))
        qty = r.get("SoLuong")
        qty_text = "" if qty is None else f" | Tồn: {int(qty)}"
        engine = r.get("CC")
        engine_text = "" if not engine else f" | {engine}cc"
        lines.append(f"{r.get('TenSP')}: {price}{qty_text}{engine_text}")
    return "\n".join(lines)


def search_products_live(message: str, top_n: int = 8) -> List[Dict]:
    """
    Search active products from SQL Server as realtime source-of-truth.
    Returns product name, price, stock, category and short description.
    """
    tokens = _extract_tokens(message)

    if tokens:
        conditions = " AND ".join(
            ["(sp.TenSP LIKE ? OR sp.MoTa LIKE ? OR l.TenLoai LIKE ?)" for _ in tokens]
        )
        params = []
        for t in tokens:
            pattern = f"%{t}%"
            params.extend([pattern, pattern, pattern])

        sql = f"""
            SELECT TOP (?)
                sp.TenSP,
                sp.Gia,
                sp.SoLuong,
                sp.CC,
                CAST(sp.MoTa AS NVARCHAR(500)) AS MoTa,
                l.TenLoai
            FROM [dbo].[SanPhams] sp
            LEFT JOIN [dbo].[Loais] l ON sp.MaLoai = l.MaLoai
            WHERE sp.IsActive = 1 AND {conditions}
            ORDER BY sp.TenSP
        """
        query_params = [top_n, *params]
    else:
        sql = """
            SELECT TOP (?)
                sp.TenSP,
                sp.Gia,
                sp.SoLuong,
                sp.CC,
                CAST(sp.MoTa AS NVARCHAR(500)) AS MoTa,
                l.TenLoai
            FROM [dbo].[SanPhams] sp
            LEFT JOIN [dbo].[Loais] l ON sp.MaLoai = l.MaLoai
            WHERE sp.IsActive = 1
            ORDER BY sp.TenSP
        """
        query_params = [top_n]

    try:
        with _get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, *query_params)
            rows = cursor.fetchall()
            columns = [c[0] for c in cursor.description]
            return [dict(zip(columns, row)) for row in rows]
    except Exception:
        return []


def get_product_detail_live(product_name: str) -> Optional[Dict]:
    """Return single best-matched active product by name from SQL Server."""
    if not product_name or not product_name.strip():
        return None

    sql = """
        SELECT TOP (1)
            sp.TenSP,
            sp.Gia,
            sp.SoLuong,
            sp.CC,
            CAST(sp.MoTa AS NVARCHAR(2000)) AS MoTa,
            l.TenLoai
        FROM [dbo].[SanPhams] sp
        LEFT JOIN [dbo].[Loais] l ON sp.MaLoai = l.MaLoai
        WHERE sp.IsActive = 1 AND sp.TenSP LIKE ?
        ORDER BY sp.TenSP
    """

    try:
        with _get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, f"%{product_name.strip()}%")
            row = cursor.fetchone()
            if not row:
                return None
            columns = [c[0] for c in cursor.description]
            return dict(zip(columns, row))
    except Exception:
        return None


def format_product_rows(rows: List[Dict]) -> str:
    """Human-readable lines for tool outputs and debugging."""
    if not rows:
        return ""

    lines: List[str] = []
    for r in rows:
        price = _format_price(r.get("Gia"))
        qty = r.get("SoLuong")
        qty_text = "" if qty is None else f" | Tồn: {int(qty)}"
        category = r.get("TenLoai")
        cat_text = "" if not category else f" | Loại: {category}"
        engine = r.get("CC")
        engine_text = "" if not engine else f" | {engine}cc"
        lines.append(f"{r.get('TenSP')}: {price}{qty_text}{engine_text}{cat_text}")
    return "\n".join(lines)
