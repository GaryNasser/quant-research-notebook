import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore", category=FutureWarning, message="Downcasting object dtype arrays")
warnings.filterwarnings(
    "ignore", category=RuntimeWarning,
    message="invalid value encountered in (greater_equal|less_equal)",
)

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from utils import DATA_DIR, get_pro_api, get_stock_pool_flags, get_trade_calender

DATA_FILE = DATA_DIR / "stock_daily.csv"
COLUMNS = [
    "trade_date", "stock_code", "open", "close", "high", "low",
    "volume", "amount", "pct_chg", "turnover_rate",
    "is_st", "is_limit_up", "is_limit_down",
]


def main():
    parser = argparse.ArgumentParser(description="Download A-share daily data from Tushare into DATA_DIR")
    parser.add_argument("--start-date", default="2010-01-01")
    parser.add_argument("--end-date", default="2026-01-01")
    args = parser.parse_args()

    pro = get_pro_api()
    trade_dates = get_trade_calender(args.start_date, args.end_date)["trade_date"]
    frames = []
    for trade_date in tqdm(trade_dates, desc="Fetching daily data"):
        date_str = trade_date.strftime("%Y%m%d")
        daily = pro.daily(trade_date=date_str)
        basic = pro.daily_basic(
            trade_date=date_str,
            fields="ts_code,trade_date,turnover_rate",
        )
        flags = get_stock_pool_flags(date_str, pro)
        df = daily.merge(basic, on=["ts_code", "trade_date"], how="left")
        df = df.merge(flags, on="ts_code", how="left")
        df["is_st"] = df["is_st"].fillna(False).astype(bool)
        df["is_limit_up"] = df["close"] >= df["up_limit"] - 1e-6
        df["is_limit_down"] = df["close"] <= df["down_limit"] + 1e-6
        df["stock_code"] = df["ts_code"].str.split(".").str[0]
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df["volume"] = df["vol"] * 100
        df["amount"] = df["amount"] * 1000
        df["pct_chg"] = df["pct_chg"] / 100
        frames.append(df[COLUMNS])

    result = pd.concat(frames, ignore_index=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if DATA_FILE.exists():
        existing = pd.read_csv(DATA_FILE, parse_dates=["trade_date"], dtype={"stock_code": str})
        result = pd.concat([existing, result], ignore_index=True)
        result = result.drop_duplicates(subset=["trade_date", "stock_code"], keep="last")
    result = result.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)
    result.to_csv(DATA_FILE, index=False)
    print(f"Saved {len(result)} rows to {DATA_FILE}")


if __name__ == "__main__":
    main()
