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


DEFAULT_HIERARCHY_SPEC: dict[str, list[int | str]] = {
    "Metal Signs": [82600, 21181, 21175, 21166, 82583],
    "Wall Decorations": ["85123A", 22457, 22469, 82482, "82494L"],
    "Tea Sets": [22139, 22699, 22697, 22698, 22423],
}


def filter_valid_sales_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Оставляет только реальные положительные продажи (без возвратов 'C' и складских корректировок)."""
    mask = (
        (~df["InvoiceNo"].astype(str).str.startswith("C"))
        & (df["Quantity"] > 0)
        & (df["UnitPrice"] > 0)
    )
    return df.loc[mask].copy()


def get_bought_often_catalog(df: pd.DataFrame, min_rows: int = 500) -> pd.DataFrame:
    """Формирует сводку по часто продаваемым товарам (аналог bought_often из hw1.ipynb)."""
    valid_df = filter_valid_sales_transactions(df)
    frequent_codes = (
        df.groupby("StockCode")
        .filter(lambda x: x.shape[0] > min_rows)["StockCode"]
        .unique()
    )
    rows = []
    for code in frequent_codes:
        sub_all = df[df["StockCode"] == code]
        sub_valid = valid_df[valid_df["StockCode"] == code]
        desc_mode = sub_valid["Description"].dropna().mode()
        desc = desc_mode.iloc[0] if len(desc_mode) > 0 else ""
        rows.append({
            "StockCode": code,
            "Description": desc,
            "n_rows": int(len(sub_all)),
            "n_valid_rows": int(len(sub_valid)),
            "total_qty": int(sub_valid["Quantity"].sum()),
            "min_date": sub_valid["InvoiceDate"].min(),
            "max_date": sub_valid["InvoiceDate"].max(),
        })
    return pd.DataFrame(rows).sort_values("n_rows", ascending=False).reset_index(drop=True)


def extract_hierarchy_daily_sales(
    df: pd.DataFrame,
    hierarchy_spec: dict[str, list[int | str]] | None = None,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    only_positive_sales: bool = True,
) -> pd.DataFrame:
    """Извлекает дневные ряды продаж для всех товаров иерархии на единую календарную сетку."""
    spec = hierarchy_spec or DEFAULT_HIERARCHY_SPEC
    source_df = filter_valid_sales_transactions(df) if only_positive_sales else (
        df.loc[~df["InvoiceNo"].astype(str).str.startswith("C")].copy()
    )

    all_codes = [code for codes in spec.values() for code in codes]
    subset = source_df[source_df["StockCode"].isin(all_codes)]

    min_dt = pd.Timestamp(start_date).normalize() if start_date is not None else subset["InvoiceDate"].min().normalize()
    max_dt = pd.Timestamp(end_date).normalize() if end_date is not None else subset["InvoiceDate"].max().normalize()
    common_index = pd.date_range(min_dt, max_dt, freq="D", name="InvoiceDate")

    daily_cols = {}
    for category, codes in spec.items():
        for code in codes:
            item_sales = (
                subset.loc[subset["StockCode"] == code]
                .set_index("InvoiceDate")[["Quantity"]]
                .resample("D")
                .sum()["Quantity"]
                .reindex(common_index, fill_value=0.0)
                .astype(float)
            )
            daily_cols[f"{category}/{code}"] = item_sales

    return pd.DataFrame(daily_cols, index=common_index)


def clip_outliers_by_train_quantile(
    daily_df: pd.DataFrame,
    train_days: int,
    quantile: float = 0.95,
    multiplier: float = 3.0,
    clip_test: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ограничивает экстремальные оптовые всплески по порогу multiplier * q(quantile), оцененному на train."""
    cleaned = daily_df.copy()
    diag_rows = []

    for col in daily_df.columns:
        train_slice = daily_df[col].iloc[:train_days]
        test_slice = daily_df[col].iloc[train_days:]
        cap = float(multiplier * train_slice.quantile(quantile))

        n_train_clipped = int((train_slice > cap).sum())
        n_test_clipped = int((test_slice > cap).sum())

        if clip_test:
            cleaned[col] = cleaned[col].clip(lower=0.0, upper=cap)
        else:
            cleaned.iloc[:train_days, cleaned.columns.get_loc(col)] = train_slice.clip(lower=0.0, upper=cap)

        diag_rows.append({
            "unique_id": col,
            "train_mean": float(train_slice.mean()),
            "train_p95": float(train_slice.quantile(quantile)),
            "cap_threshold": cap,
            "train_clipped_days": n_train_clipped,
            "test_exceed_days": n_test_clipped,
            "train_max_raw": float(train_slice.max()),
        })

    return cleaned, pd.DataFrame(diag_rows)


def build_hierarchy_structure(
    hierarchy_spec: dict[str, list[int | str]] | None = None,
) -> tuple[list[str], list[str], list[str], pd.DataFrame, dict[str, object]]:
    """Строит матрицу суммирования S_df и словарь уровней tags для hierarchicalforecast."""
    import numpy as np

    spec = hierarchy_spec or DEFAULT_HIERARCHY_SPEC
    categories = list(spec.keys())
    bottom_ids = [f"{cat}/{code}" for cat, codes in spec.items() for code in codes]
    node_ids = ["Total"] + categories + bottom_ids

    S = np.zeros((len(node_ids), len(bottom_ids)), dtype=float)
    for j, bottom_id in enumerate(bottom_ids):
        cat = bottom_id.split("/")[0]
        S[0, j] = 1.0
        S[node_ids.index(cat), j] = 1.0
        S[node_ids.index(bottom_id), j] = 1.0

    S_df = pd.DataFrame(S, columns=bottom_ids)
    S_df.insert(0, "unique_id", node_ids)

    tags = {
        "Total": np.array(["Total"]),
        "Category": np.array(categories),
        "Product": np.array(bottom_ids),
    }
    return node_ids, categories, bottom_ids, S_df, tags


def aggregate_hierarchy_frequencies(
    bottom_daily_df: pd.DataFrame,
    hierarchy_spec: dict[str, list[int | str]] | None = None,
    drop_incomplete_tail: bool = True,
) -> dict[str, pd.DataFrame]:
    """Агрегирует нижнеуровневые дневные ряды по частотам (daily/weekly/monthly) и уровням иерархии."""
    spec = hierarchy_spec or DEFAULT_HIERARCHY_SPEC
    categories = list(spec.keys())
    bottom_ids = [f"{cat}/{code}" for cat, codes in spec.items() for code in codes]
    node_ids = ["Total"] + categories + bottom_ids

    resampled_per_item = {
        uid: resample_sales(bottom_daily_df[uid], drop_incomplete_tail=drop_incomplete_tail)
        for uid in bottom_ids
    }

    result = {}
    for freq_name in ["daily", "weekly", "monthly"]:
        bottom_wide = pd.DataFrame({
            uid: resampled_per_item[uid][freq_name]
            for uid in bottom_ids
        })
        cat_wide = pd.DataFrame({
            cat: bottom_wide[[f"{cat}/{code}" for code in codes]].sum(axis=1)
            for cat, codes in spec.items()
        })
        total_series = cat_wide.sum(axis=1).rename("Total")
        wide_df = pd.concat([total_series, cat_wide, bottom_wide], axis=1)[node_ids]
        result[freq_name] = wide_df

    return result


def to_nixtla_long_df(wide_df: pd.DataFrame, value_name: str = "y") -> pd.DataFrame:
    """Преобразует широкую таблицу рядов (индекс ds, столбцы unique_id) в длинный формат Nixtla."""
    parts = [
        pd.DataFrame({
            "unique_id": col,
            "ds": wide_df.index,
            value_name: wide_df[col].to_numpy(dtype=float),
        })
        for col in wide_df.columns
    ]
    return pd.concat(parts, ignore_index=True)
