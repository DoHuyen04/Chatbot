"""
db_to_kb.py
-----------
Kết nối SQL Server (WebBanXeMay), lấy dữ liệu sản phẩm + loại + đánh giá,
ghi ra knowledge_base.txt rồi tự động build lại RAG index.

Cách chạy:
    python db_to_kb.py
"""

import pyodbc
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# -------------------------------------------------------
# CẤU HÌNH KẾT NỐI SQL SERVER
# Mặc định dùng Windows Authentication (không cần user/pass)
# -------------------------------------------------------
DB_SERVER   = os.environ.get("DB_SERVER", "HUYENPEA")          # hoặc ".\SQLEXPRESS", "(local)"
DB_NAME     = os.environ.get("DB_NAME",   "WebBanXeMay")
DB_USER     = os.environ.get("DB_USER",   "")                   # để trống = Windows Auth
DB_PASSWORD = os.environ.get("DB_PASSWORD", "")

OUTPUT_FILE = Path(__file__).parent / "knowledge_base.txt"


def get_connection():
    """Tạo kết nối đến SQL Server."""
    # Thử lần lượt các driver ODBC có sẵn
    drivers = [
        "ODBC Driver 18 for SQL Server",
        "ODBC Driver 17 for SQL Server",
        "ODBC Driver 13 for SQL Server",
        "SQL Server Native Client 11.0",
        "SQL Server",
    ]

    available = [d for d in pyodbc.drivers() if "SQL" in d or "ODBC" in d]
    print(f"[DB] Drivers có sẵn: {available}")

    driver = next((d for d in drivers if d in available), None)
    if not driver:
        # Lấy driver đầu tiên tìm được
        driver = available[0] if available else "SQL Server"

    print(f"[DB] Dùng driver: {driver}")

    if DB_USER:
        # SQL Server Authentication
        conn_str = (
            f"DRIVER={{{driver}}};"
            f"SERVER={DB_SERVER};"
            f"DATABASE={DB_NAME};"
            f"UID={DB_USER};"
            f"PWD={DB_PASSWORD};"
            "TrustServerCertificate=yes;"
        )
    else:
        # Windows Authentication
        conn_str = (
            f"DRIVER={{{driver}}};"
            f"SERVER={DB_SERVER};"
            f"DATABASE={DB_NAME};"
            "Trusted_Connection=yes;"
            "TrustServerCertificate=yes;"
        )

    return pyodbc.connect(conn_str, timeout=10)


# -------------------------------------------------------
# QUERY DỮ LIỆU
# -------------------------------------------------------
def fetch_products(cursor) -> list[dict]:
    """Lấy sản phẩm JOIN với Loại và tổng hợp đánh giá."""
    cursor.execute("""
        SELECT
            sp.MaSP,
            sp.TenSP,
            sp.Gia,
            sp.SoLuong,
            sp.CC,
            sp.MoTa,
            sp.IsActive,
            l.TenLoai,
            -- Điểm đánh giá trung bình (chỉ lấy đánh giá đã duyệt)
            ROUND(AVG(CAST(dg.DiemDanhGia AS FLOAT)), 1) AS DiemTrungBinh,
            COUNT(dg.MaDanhGia)                          AS SoDanhGia
        FROM [dbo].[SanPhams] sp
        LEFT JOIN [dbo].[Loais]    l  ON sp.MaLoai = l.MaLoai
        LEFT JOIN [dbo].[DanhGias] dg ON sp.MaSP   = dg.MaSP
                                      AND dg.IsApproved = 1
        WHERE sp.IsActive = 1
        GROUP BY
            sp.MaSP, sp.TenSP, sp.Gia, sp.SoLuong,
            sp.CC, sp.MoTa, sp.IsActive, l.TenLoai
        ORDER BY l.TenLoai, sp.TenSP
    """)
    columns = [col[0] for col in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def fetch_categories(cursor) -> list[dict]:
    """Lấy danh sách loại xe."""
    cursor.execute("SELECT MaLoai, TenLoai FROM [dbo].[Loais] ORDER BY TenLoai")
    columns = [col[0] for col in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def fetch_top_reviews(cursor, ma_sp: int, limit: int = 3) -> list[str]:
    """Lấy tối đa 3 đánh giá nổi bật của sản phẩm."""
    cursor.execute("""
        SELECT TOP (?) TenNguoiDanhGia, NoiDung, DiemDanhGia
        FROM [dbo].[DanhGias]
        WHERE MaSP = ? AND IsApproved = 1 AND IsFeatured = 1
        ORDER BY NgayDanhGia DESC
    """, limit, ma_sp)
    rows = cursor.fetchall()
    return [
        f"  ★{row[2]}/5 - {row[0]}: {row[1]}"
        for row in rows if row[1]
    ]


# -------------------------------------------------------
# ĐỊNH DẠNG THÀNH TEXT
# -------------------------------------------------------
def format_gia(gia) -> str:
    if gia is None:
        return "Liên hệ"
    try:
        return f"{int(gia):,} đ".replace(",", ".")
    except Exception:
        return str(gia)


def build_knowledge_base(products: list[dict], cursor) -> str:
    lines = []

    # ── Nhóm sản phẩm theo loại ──────────────────────────
    groups: dict[str, list[dict]] = {}
    for p in products:
        loai = p.get("TenLoai") or "Khác"
        groups.setdefault(loai, []).append(p)

    lines.append("--- SẢN PHẨM XE MÁY ---")
    lines.append("")

    for loai, items in groups.items():
        lines.append(f"== {loai} ==")
        lines.append("")

        for p in items:
            lines.append(f"[{p['TenSP']}]")
            lines.append(f"Giá: {format_gia(p['Gia'])}")

            if p.get("CC"):
                lines.append(f"Động cơ: {p['CC']}cc")

            if p.get("SoLuong") is not None:
                ton = int(p["SoLuong"])
                lines.append(f"Tình trạng: {'Còn hàng' if ton > 0 else 'Hết hàng'} ({ton} xe)")

            if p.get("MoTa"):
                mo_ta = str(p["MoTa"]).strip()
                # Rút gọn nếu quá dài (> 300 ký tự)
                if len(mo_ta) > 300:
                    mo_ta = mo_ta[:297] + "..."
                lines.append(f"Mô tả: {mo_ta}")

            if p.get("DiemTrungBinh") and p.get("SoDanhGia"):
                lines.append(
                    f"Đánh giá: {p['DiemTrungBinh']}/5 "
                    f"({int(p['SoDanhGia'])} lượt đánh giá)"
                )
                # Thêm vài đánh giá nổi bật
                reviews = fetch_top_reviews(cursor, p["MaSP"])
                lines.extend(reviews)

            lines.append("")   # dòng trống giữa các sản phẩm

    return "\n".join(lines)


# -------------------------------------------------------
# MAIN
# -------------------------------------------------------
def main():
    print("[DB] Đang kết nối SQL Server...")
    try:
        conn = get_connection()
    except Exception as e:
        print(f"\n❌ Kết nối thất bại: {e}")
        print("\n💡 Kiểm tra lại:")
        print("   1. SQL Server đang chạy chưa? (Services → SQL Server)")
        print("   2. Tên server đúng chưa? Thường là: localhost, .\\SQLEXPRESS, (localdb)\\MSSQLLocalDB")
        print("   3. Nếu dùng SQL Auth, thêm vào file .env:")
        print("      DB_SERVER=ten_server")
        print("      DB_USER=sa")
        print("      DB_PASSWORD=mat_khau")
        sys.exit(1)

    print("[DB] ✅ Kết nối thành công!")

    cursor = conn.cursor()

    print("[DB] Đang đọc dữ liệu sản phẩm...")
    products = fetch_products(cursor)
    print(f"[DB] → Tìm thấy {len(products)} sản phẩm đang hoạt động")

    if not products:
        print("⚠️  Không có sản phẩm nào (IsActive=1). Kiểm tra lại dữ liệu.")
        conn.close()
        sys.exit(1)

    print("[DB] Đang tạo knowledge_base.txt...")
    kb_content = build_knowledge_base(products, cursor)

    OUTPUT_FILE.write_text(kb_content, encoding="utf-8")
    print(f"[DB] ✅ Đã ghi {OUTPUT_FILE} ({len(kb_content):,} ký tự)")

    conn.close()

    # ── Build lại RAG index ───────────────────────────────
    print("\n[RAG] Đang build lại vector index...")
    import rag
    n = rag.build_index(force=True)
    print(f"[RAG] ✅ Đã index {n} chunks. Chatbot sẵn sàng!")
    print("\n👉 Chạy server: python -m uvicorn chatbot:app --reload")


if __name__ == "__main__":
    main()
