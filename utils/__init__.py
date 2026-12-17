import os
from pathlib import Path

import pandas as pd
import tushare as ts
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / "0-data"
RESULT_DIR = ROOT_DIR / "1-results"


def get_pro_api():
    load_dotenv()
    return ts.pro_api(os.getenv("TUSHARE_PRO_KEY"))


def get_trade_calender(start_date, end_date):
    pro = get_pro_api()

    start_date = pd.to_datetime(start_date).strftime("%Y%m%d")
    end_date = pd.to_datetime(end_date).strftime("%Y%m%d")

    trade_date_df = pro.trade_cal(
        exchange="SSE",
        start_date=start_date,
        end_date=end_date,
        is_open="1",
        fields="cal_date,is_open",
    )

    trade_date_df["trade_date"] = pd.to_datetime(trade_date_df["cal_date"], format="%Y%m%d")
    trade_date_df = trade_date_df[trade_date_df["is_open"].astype(int) == 1]
    trade_date_df = trade_date_df[["trade_date"]].sort_values("trade_date").reset_index(drop=True)

    return trade_date_df


def get_stock_pool_flags(trade_date, pro=None):
    pro = pro or get_pro_api()
    trade_date = pd.to_datetime(trade_date).strftime("%Y%m%d")
    st_df = pro.stock_st(trade_date=trade_date)
    limits_df = pro.stk_limit(trade_date=trade_date)
    flags = limits_df[["ts_code", "up_limit", "down_limit"]].copy()
    flags["is_st"] = flags["ts_code"].isin(st_df["ts_code"])
    return flags
