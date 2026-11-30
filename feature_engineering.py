from pathlib import Path

import pandas as pd
import yfinance as yf
import numpy as np

def parse_volume(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip().upper().replace(",", "")
    if s in {"", "-", "NA", "N/A", "NAN"}:
        return np.nan
    if s.endswith("K"):
        return float(s[:-1]) * 1e3
    if s.endswith("M"):
        return float(s[:-1]) * 1e6
    if s.endswith("B"):
        return float(s[:-1]) * 1e9
    return float(s)

def Add_features(data):
    data = data.copy()
    data["Date"] = pd.to_datetime(data["Date"]).dt.normalize()
    data = data.sort_values("Date").reset_index(drop=True)

    data["Vol"] = data["Vol"].apply(parse_volume)
     
    #moving averages
    data["MA_10"] = data["Price"].rolling(window=10).mean()
    data["MA_50"] = data["Price"].rolling(window=50).mean()
    data["MA_200"] = data["Price"].rolling(window=200).mean()

    data["Daily_Return"] = data["Price"].pct_change()
    data["Daily_Range"] = (data["High"] - data["Low"]) / data["Price"]
    data["Volatility"] = data["Daily_Return"].rolling(window=30).std()
    next_price = data["Price"].shift(-1)
    data["Target"] = (next_price > data["Price"]).astype(int)
    data.loc[next_price.isna(), "Target"] = np.nan

    for lag in (1, 2, 5):
        data[f"ret_lag_{lag}"] = data["Daily_Return"].shift(lag)

    # Download S&P 500 data from Yahoo Finance for the gold date range.
    sp_data = yf.download(
        "^GSPC",
        start=data["Date"].min().strftime("%Y-%m-%d"),
        end=(data["Date"].max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        auto_adjust=False,
        progress=False,
    )
    if sp_data.empty:
        raise RuntimeError("Yahoo Finance returned no ^GSPC data for the gold date range.")

    if isinstance(sp_data.columns, pd.MultiIndex):
        for level in range(sp_data.columns.nlevels):
            columns = sp_data.columns.get_level_values(level)
            if "Close" in columns:
                sp_data.columns = columns
                break
        else:
            raise ValueError("Yahoo Finance data is missing the ^GSPC Close column.")

    if "Close" not in sp_data.columns:
        raise ValueError("Yahoo Finance data is missing the ^GSPC Close column.")

    sp_data.index = pd.DatetimeIndex(pd.to_datetime(sp_data.index)).tz_localize(None).normalize()
    sp_data.index.name = "Date"
    sp_data = sp_data.rename(
        columns={
            "Open": "sp_open",
            "High": "sp_high",
            "Low": "sp_low",
            "Close": "sp_close",
            "Adj Close": "sp_adj_close",
            "Volume": "sp_volume",
        }
    ).reset_index()

    sp_data["sp_Daily_Return"] = sp_data["sp_close"].pct_change()
    sp_data["sp_Volatility"] = sp_data["sp_Daily_Return"].rolling(window=30).std()
    for lag in (1, 2, 5):
        sp_data[f"sp_ret_lag_{lag}"] = sp_data["sp_Daily_Return"].shift(lag)
    for window in (10, 50, 200):
        sp_data[f"sp_MA_{window}"] = sp_data["sp_close"].rolling(window=window).mean()

    combined_data = data.merge(
        sp_data, on="Date", how="inner", validate="one_to_one"
    ).sort_values("Date").reset_index(drop=True)
    warmup_columns = [
        "MA_10",
        "MA_50",
        "MA_200",
        "Daily_Return",
        "Daily_Range",
        "Volatility",
        "ret_lag_1",
        "ret_lag_2",
        "ret_lag_5",
        "sp_Daily_Return",
        "sp_Volatility",
        "sp_ret_lag_1",
        "sp_ret_lag_2",
        "sp_ret_lag_5",
        "sp_MA_10",
        "sp_MA_50",
        "sp_MA_200",
    ]
    combined_data = combined_data.dropna(subset=warmup_columns + ["Target"]).reset_index(drop=True)
    combined_data["Target"] = combined_data["Target"].astype(int)
    combined_data = combined_data.drop(columns=["Vol"])
    return combined_data


def main():
    gold_path = Path(__file__).resolve().with_name("Gold_Daily.csv")
    gold_data = pd.read_csv(gold_path)
    combined_data = Add_features(gold_data)
    print(combined_data.head())


if __name__ == "__main__":
    main()