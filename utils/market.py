"""Market price summaries and safe reading of uploaded price files."""

import pandas as pd

COLUMNS = ["date", "crop", "price_per_quintal"]
MAX_ROWS = 200_000


class MarketFileError(ValueError):
    """The uploaded file cannot be used; the message says why."""


def read_market_file(file) -> pd.DataFrame:
    try:
        df = pd.read_csv(file, nrows=MAX_ROWS)
    except (ValueError, UnicodeDecodeError, pd.errors.ParserError):
        raise MarketFileError("This file could not be read as a CSV.") from None
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise MarketFileError(f"Missing column: {', '.join(missing)}. The file needs {', '.join(COLUMNS)}.")
    df = df[COLUMNS].copy()
    text = df["date"].astype(str).str.strip()
    iso = text.str.match(r"^\d{4}-")
    df["date"] = pd.to_datetime(text.where(iso), errors="coerce", format="ISO8601").fillna(
        pd.to_datetime(text.where(~iso), errors="coerce", dayfirst=True, format="mixed"))
    df["price_per_quintal"] = pd.to_numeric(df["price_per_quintal"].astype(str).str.replace(",", ""), errors="coerce")
    df["crop"] = df["crop"].astype("string").str.strip()
    df = df.dropna()
    df = df[(df["price_per_quintal"] > 0) & (df["crop"] != "")]
    if df.empty:
        raise MarketFileError("No usable rows found. Check the dates and prices.")
    return df.groupby(["crop", "date"], as_index=False)["price_per_quintal"].mean().sort_values(["crop", "date"])[COLUMNS]


def summarize(df: pd.DataFrame, crop: str) -> dict:
    s = df[df["crop"] == crop].sort_values("date").set_index("date")["price_per_quintal"]
    end = s.index[-1]
    year, before = s[s.index > end - pd.DateOffset(months=12)], s[s.index <= end - pd.DateOffset(months=3)]
    change = (s.iloc[-1] / before.iloc[-1] - 1) * 100 if len(before) else None
    return {"Crop": crop, "Latest": s.iloc[-1], "Date": f"{end:%d %b %Y}", "Change in 3 months": change,
            "12-month average": year.mean(), "12-month high": year.max(), "12-month low": year.min()}


def monthly_average(df: pd.DataFrame, crop: str) -> pd.Series:
    s = df[df["crop"] == crop]
    out = s.groupby(s["date"].dt.month)["price_per_quintal"].mean()
    out.index = [pd.Timestamp(2024, m, 1).strftime("%B") for m in out.index]
    return out
