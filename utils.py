"""Module chứa các hàm dùng chung cho tiểu luận Nhóm 15 (UCI Bank Marketing & Google Trends)."""

import io
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)

# Hằng số dùng chung cho dự án
NGUONG_MAU_MAC_DINH = 200  # Ngưỡng cỡ mẫu tối thiểu để nhóm/tháng đủ độ tin cậy


# ==============================================================================
# 1. CÁC HÀM THU THẬP DỮ LIỆU (NOTEBOOK 01)
# ==============================================================================
def tai_du_lieu_uci_bank(save_dir: str = "data/raw") -> tuple[pd.DataFrame, Path]:
    """Tải và giải nén tự động bank-full.csv từ UCI, lưu kèm ngày vào data/raw/.

    Tác giả: Phạm Nguyễn Duy Khương
    """
    url = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    today = datetime.now().strftime("%Y-%m-%d")
    out_file = save_path / f"bank_raw_{today}.csv"

    try:
        print(f"Đang kết nối tới UCI: {url}")
        time.sleep(1)  # Tạm dừng lịch sự trước khi gửi request
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        # Giải nén file zip ngoài (bank+marketing.zip) -> zip trong (bank.zip) -> bank-full.csv
        with zipfile.ZipFile(io.BytesIO(response.content)) as outer_zip:
            if "bank-full.csv" in outer_zip.namelist():
                raw_bytes = outer_zip.read("bank-full.csv")
            elif "bank.zip" in outer_zip.namelist():
                with zipfile.ZipFile(io.BytesIO(outer_zip.read("bank.zip"))) as inner_zip:
                    raw_bytes = inner_zip.read("bank-full.csv")
            else:
                raise FileNotFoundError("Không tìm thấy bank-full.csv trong file nén UCI.")

        out_file.write_bytes(raw_bytes)
        df = pd.read_csv(out_file, sep=";")
        print(f"Tải thành công! Đã lưu tại: {out_file} ({df.shape[0]:,} dòng x {df.shape[1]} cột)")
        return df, out_file

    except requests.exceptions.RequestException as e:
        print(f"Lỗi kết nối mạng khi tải UCI: {e}")
        raise
    except Exception as e:
        print(f"Lỗi xử lý file UCI: {e}")
        raise


def tom_tat_nguon_du_lieu(
    df: pd.DataFrame,
    ten_nguon: str,
    url: str,
    giay_phep: str,
    robots_txt: str,
) -> dict:
    """Trả về thông tin tổng quan của 1 nguồn dữ liệu để lập bảng Chương 2.

    Tác giả: Phạm Nguyễn Duy Khương
    """
    return {
        "Tên nguồn": ten_nguon,
        "URL / Nguồn gốc": url,
        "Số dòng": df.shape[0],
        "Số cột": df.shape[1],
        "Ngày thu thập": datetime.now().strftime("%Y-%m-%d"),
        "Giấy phép": giay_phep,
        "robots.txt / Quy định": robots_txt,
    }


# ==============================================================================
# 2. CÁC HÀM LÀM SẠCH & TẠO BIẾN NGHIỆP VỤ (NOTEBOOK 02)
# ==============================================================================
def evaluate_data_quality(df: pd.DataFrame, name: str = "Dataset") -> dict:
    """Đánh giá nhanh chất lượng dữ liệu: kích thước, NaN, trùng lặp, 'unknown' và ngoại lai IQR.

    Tác giả: Khổng Thị Yến Nhi
    """
    nan_total = int(df.isna().sum().sum())
    dup_total = int(df.duplicated().sum())

    unknown_counts = {}
    for col in df.select_dtypes(include=["object", "string"]).columns:
        unk = int((df[col] == "unknown").sum())
        if unk > 0:
            unknown_counts[col] = unk

    outlier_counts = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outlier_counts[col] = int(((df[col] < lower) | (df[col] > upper)).sum())

    print(f"[{name}] Kích thước: {df.shape} | NaN: {nan_total} | Trùng lặp: {dup_total}")
    return {
        "name": name,
        "shape": df.shape,
        "nan_total": nan_total,
        "duplicates": dup_total,
        "unknown_counts": unknown_counts,
        "outlier_counts": outlier_counts,
    }


def add_business_features(
    df_bank: pd.DataFrame, df_trends: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tạo các biến nghiệp vụ mới cho tập Bank Marketing và Google Trends.

    Tác giả: Khổng Thị Yến Nhi
    """
    bank = df_bank.copy()
    trends = df_trends.copy()

    month_map = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
        "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    }
    if pd.api.types.is_numeric_dtype(bank["month"]):
        m_series = bank["month"].astype(int)
    else:
        m_series = bank["month"].astype(str).str.strip().str.lower().map(month_map)

    current_year, prev_month, years = 2008, None, []
    for m in m_series:
        if prev_month is not None and m < prev_month:
            current_year += 1
        years.append(current_year)
        prev_month = m

    bank["year"] = years
    bank["year_month"] = bank["year"].astype(str) + "-" + m_series.astype(str).str.zfill(2)

    bank["campaign_group"] = pd.cut(
        bank["campaign"],
        bins=[0, 1, 3, 6, np.inf],
        labels=[
            "1 lần (Tiếp cận đầu)",
            "2–3 lần (Theo dõi chuẩn)",
            "4–6 lần (Chăm sóc sâu)",
            "> 6 lần (Quá ngưỡng)",
        ],
    )
    bank["age_group"] = pd.cut(
        bank["age"],
        bins=[0, 30, 50, 60, np.inf],
        labels=["Trẻ (18–30)", "Trung niên (31–50)", "Cận hưu (51–60)", "Hưu trí (> 60)"],
    )

    def _to_bin(s):
        if pd.api.types.is_numeric_dtype(s):
            return s.fillna(0).astype(int)
        return s.astype(str).str.strip().str.lower().map({"yes": 1, "no": 0}).fillna(0).astype(int)

    bank["credit_burden"] = (
        _to_bin(bank["housing"]) + _to_bin(bank["loan"]) + _to_bin(bank["default"])
    )

    trends["Time"] = pd.to_datetime(trends["Time"])
    trends["year_month"] = trends["Time"].dt.strftime("%Y-%m")
    trends["saving_search_index"] = (trends["bank"] + trends["deposit"] + trends["saving"]) / 3.0

    return bank, trends


# ==============================================================================
# 3. CÁC HÀM HỖ TRỢ EDA & TRỰC QUAN HÓA (NOTEBOOK 03)
# ==============================================================================
def fmt_num(value, decimals: int = 2) -> str:
    """Định dạng một giá trị số thực với số chữ số thập phân chỉ định.

    Tác giả: Nguyễn Thị Cẩm Tú
    """
    if pd.isna(value):
        return "N/A"
    return f"{value:,.{decimals}f}"


def fmt_int(value) -> str:
    """Định dạng một giá trị thành số nguyên có dấu phân cách hàng nghìn.

    Tác giả: Nguyễn Thị Cẩm Tú
    """
    if pd.isna(value):
        return "N/A"
    return f"{int(value):,}"


def print_comment(title: str, lines: list[str]) -> None:
    """In tiêu đề và danh sách nhận xét định lượng chuẩn hóa cho từng biểu đồ EDA.

    Tác giả: Nguyễn Thị Cẩm Tú
    """
    print(f"\nNHẬN XÉT – {title}")
    for line in lines:
        print("• " + line)


# ==============================================================================
# 4. CÁC HÀM ĐÁNH GIÁ MÔ HÌNH HỌC MÁY (NOTEBOOK 04)
# ==============================================================================
def evaluate_classification_models(models: dict, X_train, X_test, y_train, y_test):
    """Huấn luyện và so sánh nhiều mô hình phân lớp bằng Accuracy, Precision, Recall, F1.

    Tác giả: Phạm Nguyễn Duy Khương
    """
    results = []
    fitted_models = {}
    cm_dict = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        fitted_models[name] = model
        cm_dict[name] = confusion_matrix(y_test, y_pred)

        results.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
            "F1-score": round(f1_score(y_test, y_pred, zero_division=0), 4),
        })

    return pd.DataFrame(results), fitted_models, cm_dict


def evaluate_kmeans_range(X_scaled, k_range=range(2, 8), random_state: int = 42):
    """Tính Inertia (Elbow) và Silhouette Score cho dải số cụm k.

    Tác giả: Phạm Nguyễn Duy Khương
    """
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(
            X_scaled, labels, sample_size=min(5000, len(X_scaled)), random_state=random_state
        )
        rows.append({
            "k": k,
            "Inertia": round(km.inertia_, 2),
            "Silhouette": round(sil, 4),
        })
    return pd.DataFrame(rows)