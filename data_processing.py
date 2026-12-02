"""Утилиты для загрузки и предобработки временных рядов из датасета Online Retail."""

from pathlib import Path
import urllib.request
import zipfile

import pandas as pd


RETAIL_DATA_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"


def ensure_retail_dataset(excel_path = "retail/Online Retail.xlsx", zip_path = "online+retail.zip", extract_dir = "retail", url: str = RETAIL_DATA_URL) -> Path:
    excel_path = Path(excel_path)
    zip_path = Path(zip_path)
    extract_dir = Path(extract_dir)

    if excel_path.exists():
        return excel_path

    if not zip_path.exists():
        urllib.request.urlretrieve(url, zip_path)

    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(path=extract_dir)

    return excel_path


def load_raw_retail_data(excel_path = "retail/Online Retail.xlsx", zip_path = "online+retail.zip", extract_dir = "retail") -> pd.DataFrame:
    path = ensure_retail_dataset(
        excel_path=excel_path,
        zip_path=zip_path,
        extract_dir=extract_dir,
    )
    return pd.read_excel(path)


def extract_item_daily_sales(df, stock_code: int | str = 82600, description_substr: str = "singing") -> pd.DataFrame:
    mask = (
        (df["StockCode"] == stock_code)
        & (~df["InvoiceNo"].astype(str).str.startswith("C"))
    )
    if description_substr:
        mask = mask & (
            df["Description"].astype(str).str.contains(description_substr, case=False, na=False)
        )

    sales = (
        df.loc[mask]
        .set_index("InvoiceDate")[["Quantity"]]
        .resample("D")
        .sum()
    )
    return sales


def clean_sales_series(sales, outlier_threshold: float = 300, cutoff_date: str | None = "2011-10-07") -> pd.DataFrame:
    cleaned = sales.copy()
    normal_max = cleaned.loc[cleaned["Quantity"] < outlier_threshold, "Quantity"].max()
    cleaned["Quantity"] = cleaned["Quantity"].clip(0, normal_max)

    if cutoff_date is not None:
        cleaned = cleaned.loc[cleaned.index < cutoff_date].copy()

    cleaned = cleaned.asfreq("D", fill_value=0)
    return cleaned


def resample_sales(sales, drop_incomplete_tail: bool = True) -> dict[str, pd.Series]:
    daily = sales["Quantity"] if isinstance(sales, pd.DataFrame) else sales
    daily = daily.asfreq("D", fill_value=0).astype(float)

    weekly = daily.resample("W").sum().astype(float)
    monthly = daily.resample("ME").sum().astype(float)

    if drop_incomplete_tail:
        last_day = daily.index.max()
        # Если последний календарный интервал не завершён на cutoff-дату, отбрасываем его,
        # чтобы не искажать обучение и оценку моделей искусственным провалом в конце ряда.
        if len(weekly) > 0 and weekly.index[-1] > last_day:
            weekly = weekly.iloc[:-1]
        if len(monthly) > 0 and monthly.index[-1] > last_day:
            monthly = monthly.iloc[:-1]

    return {
        "daily": daily,
        "weekly": weekly,
        "monthly": monthly,
    }


def load_processed_sales(excel_path = "retail/Online Retail.xlsx", stock_code: int | str = 82600, description_substr: str = "singing", outlier_threshold: float = 300, cutoff_date: str | None = "2011-10-07", drop_incomplete_tail: bool = True) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Загружает, очищает и агрегирует временной ряд продаж выбранного товара."""
    df = load_raw_retail_data(excel_path=excel_path)
    raw_sales = extract_item_daily_sales(
        df,
        stock_code=stock_code,
        description_substr=description_substr,
    )
    cleaned_sales = clean_sales_series(
        raw_sales,
        outlier_threshold=outlier_threshold,
        cutoff_date=cutoff_date,
    )
    series_dict = resample_sales(
        cleaned_sales,
        drop_incomplete_tail=drop_incomplete_tail,
    )
    return cleaned_sales, series_dict
