import copy
import random

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from model import AlphaNet
from utils import DATA_DIR

FEATURE_COLS = ['open', 'close', 'high', 'low', 'volume', 'amount', 'pct_chg', 'turnover_rate']
WINDOW_SIZE = 30
SAMPLE_STEP = 2
MAX_TRADE_DAYS = 1500


def load_raw_data():
    df = pd.read_csv(
        DATA_DIR / 'stock_daily.csv',
        parse_dates=['trade_date'],
        dtype={'stock_code': str},
    )
    return df.sort_values(['trade_date', 'stock_code']).reset_index(drop=True)


def process_raw_data(data_df: pd.DataFrame, calender_df, window_size=WINDOW_SIZE, future_size=10,
                     keep_time_series=False, normalize=False, sample_step=1, filter_pool=False):
    codes = data_df['stock_code'].unique()
    grid = pd.MultiIndex.from_product(
        [codes, calender_df['trade_date']],
        names=['stock_code', 'trade_date']
    ).to_frame(index=False)

    full_df = grid.merge(data_df, how='left', on=['trade_date', 'stock_code'])
    full_df = full_df.sort_values(['stock_code', 'trade_date']).reset_index(drop=True)
    full_df['is_suspended'] = full_df['close'].isna()
    if filter_pool:
        for col in ['is_st', 'is_limit_up', 'is_limit_down']:
            full_df[col] = full_df[col].eq(True)

    full_df[FEATURE_COLS] = full_df.groupby('stock_code')[FEATURE_COLS].ffill()

    total = window_size + future_size
    close_idx = FEATURE_COLS.index('close')
    X_lst = []
    y_lst = []

    for _, single_stock_df in full_df.groupby('stock_code'):
        windows = sliding_window_view(
            single_stock_df[FEATURE_COLS].values.astype(float),
            window_shape=total,
            axis=0,
        )[::sample_step]
        start_idx = np.arange(len(windows)) * sample_step
        cross_idx = start_idx + window_size - 1
        next_idx = start_idx + window_size
        y = windows[:, close_idx, -1] / windows[:, close_idx, window_size - 1] - 1
        if filter_pool:
            is_st = single_stock_df['is_st'].to_numpy(dtype=bool)
            limited = (
                single_stock_df['is_limit_up'].to_numpy(dtype=bool)
                | single_stock_df['is_limit_down'].to_numpy(dtype=bool)
            )
            suspended = single_stock_df['is_suspended'].to_numpy(dtype=bool)
            tradable = ~(is_st | limited | suspended)[cross_idx] & ~suspended[next_idx]
            y = np.where(tradable, y, np.nan)
        X_lst.append(windows[..., :window_size])
        y_lst.append(y)

    X_lst = np.array(X_lst).swapaxes(0, 1)  # time, stock, col, feat_time
    y_lst = np.array(y_lst).swapaxes(0, 1)  # time, stock

    with np.errstate(invalid='ignore', divide='ignore'):
        y_zscore = (y_lst - np.nanmean(y_lst, axis=1, keepdims=True)) / np.nanstd(y_lst, axis=1, keepdims=True)

    if keep_time_series:
        if normalize:
            return X_lst, y_lst
        else:
            return X_lst, y_zscore

    X_flat = X_lst.reshape(-1, len(FEATURE_COLS), window_size)
    y_flat = y_zscore.reshape(-1)

    x_valid = ~np.any(np.isnan(X_flat), axis=(1, 2))
    y_valid = ~np.isnan(y_flat)
    mask = x_valid & y_valid

    return X_flat[mask], y_flat[mask]


class OHLCVDataset(Dataset):
    def __init__(self, X, y, sample_dates):
        self.X = X
        self.y = y
        self.sample_dates = sample_dates

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def build_train_val_datasets(raw_df, trade_calender, train_end_date, future_size):
    cal = trade_calender[
        trade_calender['trade_date'] <= pd.to_datetime(train_end_date)
    ].tail(MAX_TRADE_DAYS).reset_index(drop=True)
    raw = raw_df[raw_df['trade_date'].between(cal['trade_date'].iloc[0], cal['trade_date'].iloc[-1])]

    X_ts, y_ts = process_raw_data(
        raw,
        cal,
        window_size=WINDOW_SIZE,
        future_size=future_size,
        keep_time_series=True,
        sample_step=SAMPLE_STEP,
        filter_pool=True,
    )
    valid = ~np.any(np.isnan(X_ts), axis=(2, 3)) & ~np.isnan(y_ts)
    time_idx, stock_idx = np.nonzero(valid)
    X = X_ts[time_idx, stock_idx].astype(np.float32)
    y = y_ts[time_idx, stock_idx].astype(np.float32)

    window_starts = np.arange(0, len(cal) - WINDOW_SIZE - future_size + 1, SAMPLE_STEP)
    cross_dates = cal['trade_date'].iloc[window_starts + WINDOW_SIZE - 1].to_numpy()
    sample_dates = cross_dates[time_idx]

    dataset = OHLCVDataset(X, y, sample_dates)
    split_date = sample_dates[len(sample_dates) // 2]
    train_idx = np.flatnonzero(sample_dates < split_date)
    val_idx = np.flatnonzero(sample_dates >= split_date)
    return (
        Subset(dataset, train_idx),
        Subset(dataset, val_idx),
        cal['trade_date'].iloc[0],
        cal['trade_date'].iloc[-1],
    )


def train_model(train_dataset, val_dataset, epochs, batch_size, lr, device, seed, model_path):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, generator=generator,
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = AlphaNet(input_channels=8, op_d=10, hidden_dim=30, window_size=WINDOW_SIZE).to(device)
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    best_val_loss = float('inf')
    best_state = None
    no_improve = 0
    patience = 5
    model_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        n_train = 0

        for X, y in tqdm(train_loader, desc=f"Epoch {epoch + 1} Trained", leave=False):
            X = X.to(device).float()
            y = y.to(device).float()
            optimizer.zero_grad()
            pred = model(X)
            loss = criterion(pred, y.unsqueeze(1))
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * X.size(0)
            n_train += X.size(0)
        train_loss /= n_train

        model.eval()
        val_loss = 0.0
        n_val = 0

        with torch.no_grad():
            for X, y in tqdm(val_loader, desc="Validating", leave=False):
                X = X.to(device).float()
                y = y.to(device).float()
                pred = model(X)
                loss = criterion(pred, y.unsqueeze(1))
                val_loss += loss.item() * X.size(0)
                n_val += X.size(0)
        val_loss /= n_val

        scheduler.step(val_loss)
        tqdm.write(f"Epoch {epoch+1:2d}/{epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, model_path)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    model.load_state_dict(best_state)
    return model
