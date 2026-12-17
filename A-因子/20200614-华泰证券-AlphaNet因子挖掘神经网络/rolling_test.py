import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

_ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT_DIR))

import train
from utils import RESULT_DIR, get_trade_calender

GROUPS = 5
FEES = [0.0, 0.002]


def parse_args():
    parser = argparse.ArgumentParser(description='Rolling AlphaNet training with IC and layer tests')
    parser.add_argument('--start-date', default='2010-01-01')
    parser.add_argument('--end-date', default='2026-01-01')
    parser.add_argument('--future-size', type=int, default=10)
    parser.add_argument('--n-seeds', type=int, default=10)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
    return parser.parse_args()


def build_roll_dates(trade_dates, start_ts, end_ts):
    roll_dates = []
    current = start_ts
    while current <= end_ts:
        pos = trade_dates.searchsorted(current)
        if pos >= len(trade_dates):
            break
        trade_date = trade_dates.iloc[pos]
        if trade_date > end_ts:
            break
        roll_dates.append(trade_date)
        current = current + pd.DateOffset(months=6)
    return roll_dates


def build_cross_indices(trade_dates, start_ts, end_ts, future_size):
    first_idx = int(trade_dates.searchsorted(start_ts, side='left'))
    indices = []
    i = first_idx
    while i < len(trade_dates) and trade_dates.iloc[i] <= end_ts:
        if i + future_size >= len(trade_dates):
            break
        indices.append(i)
        i += future_size
    return np.asarray(indices, dtype=int)


def build_prediction_slice(raw_df, calendar, cross_indices, window_size, future_size):
    first_idx = int(cross_indices[0])
    last_idx = int(cross_indices[-1])
    slice_start = first_idx - (window_size - 1)
    slice_end = last_idx + future_size
    if slice_start < 0:
        raise ValueError('Not enough trading history before the first cross-section')

    cal_slice = calendar.iloc[slice_start:slice_end + 1].reset_index(drop=True)
    raw_slice = raw_df[raw_df['trade_date'].between(
        cal_slice['trade_date'].iloc[0], cal_slice['trade_date'].iloc[-1],
    )]
    X_ts, y_ts = train.process_raw_data(
        raw_slice,
        cal_slice,
        window_size=window_size,
        future_size=future_size,
        keep_time_series=True,
        sample_step=future_size,
        filter_pool=True,
    )
    codes = np.sort(raw_slice['stock_code'].unique())
    return X_ts, y_ts, codes


def predict_scores(model, X, device, batch_size=4096):
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = torch.tensor(X[start:start + batch_size], dtype=torch.float32, device=device)
            preds.append(model(batch).squeeze(-1).cpu().numpy())
    return np.concatenate(preds)


def train_and_predict(args, raw_df, calendar, device):
    trade_dates = calendar['trade_date']
    start_ts = pd.to_datetime(args.start_date)
    end_ts = pd.to_datetime(args.end_date)
    roll_dates = build_roll_dates(trade_dates, start_ts, end_ts)
    cross_indices = build_cross_indices(trade_dates, start_ts, end_ts, args.future_size)

    cross_dates = pd.DatetimeIndex([trade_dates.iloc[i] for i in cross_indices])
    roll_array = np.asarray(roll_dates, dtype='datetime64[ns]')
    cross_array = np.asarray(cross_dates, dtype='datetime64[ns]')
    roll_positions = np.searchsorted(roll_array, cross_array, side='right') - 1

    predictions = {seed: {} for seed in range(args.n_seeds)}
    ic_records = {seed: [] for seed in range(args.n_seeds)}

    for roll_pos, roll_date in enumerate(roll_dates):
        roll_cross_mask = roll_positions == roll_pos
        if not roll_cross_mask.any():
            continue
        roll_indices = cross_indices[roll_cross_mask]
        dates = cross_dates[roll_cross_mask]

        X_ts, y_ts, codes = build_prediction_slice(
            raw_df, calendar, roll_indices, train.WINDOW_SIZE, args.future_size,
        )
        sections = []
        for j, date in enumerate(dates):
            valid = ~np.any(np.isnan(X_ts[j]), axis=(1, 2)) & ~np.isnan(y_ts[j])
            sections.append((date, codes[valid], X_ts[j][valid].astype(np.float32), y_ts[j][valid]))

        train_ds, val_ds, train_start, train_end = train.build_train_val_datasets(
            raw_df, calendar, roll_date, args.future_size,
        )
        print(
            f"Roll {roll_date.date()}: train {train_start.date()}~{train_end.date()}, "
            f"sections {len(dates)}"
        )

        for seed in range(args.n_seeds):
            model_path = (
                RESULT_DIR / 'weights'
                / f"best_alpha_net_{roll_date:%Y%m%d}_seed{seed}.pth"
            )
            model = train.train_model(
                train_ds,
                val_ds,
                args.epochs,
                args.batch_size,
                args.lr,
                device,
                seed,
                model_path,
            )
            for date, section_codes, X_valid, y_valid in sections:
                pred = predict_scores(model, X_valid, device)
                ic, _ = spearmanr(pred, y_valid)
                ic_records[seed].append((date, float(ic)))
                predictions[seed][date] = (section_codes, pred.astype(np.float32))
            del model

        del train_ds, val_ds, X_ts, y_ts, sections
        gc.collect()

    return predictions, ic_records, cross_dates, cross_indices


def save_ic_results(ic_records, n_seeds, future_size, result_dir):
    result_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    series_frames = []
    for seed in range(n_seeds):
        series = pd.Series(dict(ic_records[seed])).sort_index().dropna()
        series_frames.append(pd.DataFrame({
            'trade_date': series.index,
            'seed': seed,
            'rank_ic': series.values,
        }))
        mean = float(series.mean())
        std = float(series.std(ddof=0))
        summary_rows.append({
            'seed': seed,
            'rank_ic_mean': mean,
            'rank_ic_std': std,
            'icir': mean / std if std else 0.0,
            'ic_positive_ratio': float((series > 0).mean()),
            'n_periods': len(series),
        })

    summary = pd.DataFrame(summary_rows)
    mean_row = summary.drop(columns=['seed']).mean(numeric_only=True)
    mean_row['seed'] = 'mean'
    summary = pd.concat([summary, pd.DataFrame([mean_row])], ignore_index=True)
    summary = summary[['seed', 'rank_ic_mean', 'rank_ic_std', 'icir', 'ic_positive_ratio', 'n_periods']]
    summary.to_csv(result_dir / f'rolling_ic_{future_size}d.csv', index=False)
    pd.concat(series_frames, ignore_index=True).to_csv(
        result_dir / f'rolling_ic_series_{future_size}d.csv', index=False,
    )
    return summary


def build_price_matrices(raw_df, trade_dates, cross_indices, future_size):
    first_cross_idx = int(cross_indices[0])
    last_cross_idx = int(cross_indices[-1])
    first_sim_idx = first_cross_idx + 1
    last_sim_idx = last_cross_idx + future_size
    sim_dates = trade_dates.iloc[first_sim_idx:last_sim_idx + 1].reset_index(drop=True)
    sim_index = pd.DatetimeIndex(sim_dates)

    raw = raw_df[raw_df['trade_date'].between(sim_dates.iloc[0], sim_dates.iloc[-1])].copy()
    raw['vwap'] = raw['amount'] / raw['volume'].where(raw['volume'] > 0)
    close_mat = (
        raw.pivot(index='trade_date', columns='stock_code', values='close')
        .reindex(sim_index).astype(np.float32).ffill()
    )
    vwap_mat = (
        raw.pivot(index='trade_date', columns='stock_code', values='vwap')
        .reindex(sim_index).astype(np.float32)
    )
    vwap_mat = vwap_mat.where(np.isfinite(vwap_mat) & (vwap_mat > 0)).ffill().fillna(close_mat)
    return close_mat.to_numpy(), vwap_mat.to_numpy(), close_mat.columns, len(sim_dates)


def simulate_group_nav(group_positions, close_np, vwap_np, future_size, fee):
    n_cross = len(group_positions)
    nav_values = np.empty(n_cross * future_size, dtype=np.float64)
    prev_cols = None
    prev_entry_pos = None
    prev_notional = None
    for k, cols in enumerate(group_positions):
        pos = k * future_size
        if k == 0:
            new_notional = 1.0 / (1.0 + fee)
        else:
            old_value = prev_notional * (
                vwap_np[pos, prev_cols] / vwap_np[prev_entry_pos, prev_cols]
            ).mean()
            new_notional = old_value * (1.0 - fee) / (1.0 + fee)
        entry_vwap = vwap_np[pos, cols]
        close_seg = close_np[pos:pos + future_size][:, cols]
        nav_values[pos:pos + future_size] = (
            new_notional / len(cols) * (close_seg / entry_vwap[None, :]).sum(axis=1)
        )
        prev_cols = cols
        prev_entry_pos = pos
        prev_notional = new_notional
    return nav_values


def layer_test(predictions, cross_dates, trade_dates, cross_indices, raw_df, args, result_dir):
    result_dir.mkdir(parents=True, exist_ok=True)
    close_np, vwap_np, close_cols, n_days = build_price_matrices(
        raw_df, trade_dates, cross_indices, args.future_size,
    )
    metrics_rows = []

    for seed in range(args.n_seeds):
        groups_by_group = [[] for _ in range(GROUPS)]
        all_positions = []
        for date in cross_dates:
            codes, pred = predictions[seed][date]
            positions = close_cols.get_indexer(codes)
            if (positions < 0).any():
                missing = codes[positions < 0]
                raise ValueError(f'{date}: {missing[:5].tolist()} not in price matrix')
            order = np.argsort(-pred, kind='stable')
            for g, idx in enumerate(np.array_split(order, GROUPS)):
                groups_by_group[g].append(positions[idx])
            all_positions.append(positions)

        for fee in FEES:
            group_navs = [
                np.concatenate([[1.0], simulate_group_nav(groups_by_group[g], close_np, vwap_np, args.future_size, fee)])
                for g in range(GROUPS)
            ]
            bench_nav = np.concatenate(
                [[1.0], simulate_group_nav(all_positions, close_np, vwap_np, args.future_size, fee)]
            )
            group_returns = [nav[1:] / nav[:-1] - 1.0 for nav in group_navs]
            bench_returns = bench_nav[1:] / bench_nav[:-1] - 1.0
            top_ret = group_returns[0]
            bottom_ret = group_returns[-1]
            active_ret = top_ret - bench_returns
            ls_ret = top_ret - bottom_ret

            group_annuals = [nav[-1] ** (252.0 / n_days) - 1.0 for nav in group_navs]
            bench_annual = bench_nav[-1] ** (252.0 / n_days) - 1.0
            excess_nav = np.cumprod(1.0 + active_ret)
            excess_annual = excess_nav[-1] ** (252.0 / n_days) - 1.0
            active_std = active_ret.std(ddof=0)
            info_ratio = active_ret.mean() / active_std * np.sqrt(252) if active_std else 0.0
            running_max = np.maximum.accumulate(excess_nav)
            max_excess_dd = float((excess_nav / running_max - 1.0).min())

            ls_nav = np.cumprod(1.0 + ls_ret)
            ls_annual = ls_nav[-1] ** (252.0 / n_days) - 1.0
            ls_std = ls_ret.std(ddof=0)
            ls_sharpe = ls_ret.mean() / ls_std * np.sqrt(252) if ls_std else 0.0

            metrics_rows.append({
                'fee': fee,
                'seed': seed,
                **{f'group_{g + 1}_annual': group_annuals[g] for g in range(GROUPS)},
                'benchmark_annual': bench_annual,
                'top_excess_annual': excess_annual,
                'information_ratio': info_ratio,
                'max_excess_drawdown': max_excess_dd,
                'long_short_annual': ls_annual,
                'long_short_sharpe': ls_sharpe,
            })

    metrics_df = pd.DataFrame(metrics_rows)
    mean_rows = []
    for fee in FEES:
        mean = metrics_df.loc[metrics_df['fee'] == fee].drop(columns=['fee', 'seed']).mean()
        mean['fee'] = fee
        mean['seed'] = 'mean'
        mean_rows.append(mean)
    metrics_df = pd.concat([metrics_df, pd.DataFrame(mean_rows)], ignore_index=True)
    metrics_df = metrics_df[
        ['fee', 'seed']
        + [f'group_{g + 1}_annual' for g in range(GROUPS)]
        + ['benchmark_annual', 'top_excess_annual', 'information_ratio',
           'max_excess_drawdown', 'long_short_annual', 'long_short_sharpe']
    ]
    metrics_df.to_csv(result_dir / f'rolling_layer_metrics_{args.future_size}d.csv', index=False)
    return metrics_df


def main():
    args = parse_args()
    device = torch.device(
        args.device if args.device != 'auto'
        else ('cuda' if torch.cuda.is_available() else 'cpu')
    )
    result_dir = RESULT_DIR
    result_dir.mkdir(parents=True, exist_ok=True)

    raw_df = train.load_raw_data()
    calendar = get_trade_calender(raw_df['trade_date'].min(), raw_df['trade_date'].max())
    predictions, ic_records, cross_dates, cross_indices = train_and_predict(
        args, raw_df, calendar, device,
    )
    ic_summary = save_ic_results(ic_records, args.n_seeds, args.future_size, result_dir)
    layer_metrics = layer_test(
        predictions, cross_dates, calendar['trade_date'], cross_indices,
        raw_df, args, result_dir,
    )
    print(ic_summary.to_string(index=False))
    print(layer_metrics.to_string(index=False))


if __name__ == '__main__':
    main()
