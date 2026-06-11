# -*- coding: utf-8 -*-


import os
import random
import numpy as np
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# =========================
# REPRODUCIBILITY
# =========================
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
os.environ["PYTHONHASHSEED"] = str(SEED)


def seed_worker(worker_id):

    worker_seed = SEED + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def reset_seed():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


# =========================
# GLOBAL SETTINGS
# =========================
TICKERS = ["NVDA", "MSFT", "AAPL", "GOOG", "GOOGL", "AMZN", "META", "AVGO", "TSLA", "NFLX"]

MARKET_OPEN_H, MARKET_OPEN_M = 9, 30
TARGET_END_H, TARGET_END_M = 10, 30
MARKET_CLOSE_H, MARKET_CLOSE_M = 16, 0
PREMARKET_START_H, PREMARKET_START_M = 4, 30
BAR_MINUTES = 1

CONTEXT_MAX_LEN = 1024
MAX_PREMARKET_BARS = 300

TUCKER_R_T = 8
TUCKER_R_F = 4

def _mins(h, m):
    return int(h) * 60 + int(m)

SEQUENCE_LENGTH = ((_mins(TARGET_END_H, TARGET_END_M) - _mins(MARKET_OPEN_H, MARKET_OPEN_M)) // BAR_MINUTES)

OUTPUT_FILE = None


def dual_print(*args, **kwargs):
    msg = " ".join(map(str, args))
    print(msg, **kwargs)
    if OUTPUT_FILE:
        OUTPUT_FILE.write(msg + "\n")
        OUTPUT_FILE.flush()


# ======================================================================
# Data Loading and Preprocessing
# ======================================================================

def load_data_from_csv(csv_path="data.csv"):
    dual_print(f"\nLoading data from {csv_path}...")
    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    df = df.sort_values(["ticker", "timestamp"]).reset_index(drop=True)

    if df["timestamp"].dt.tz is None:
        df["timestamp"] = df["timestamp"].dt.tz_localize("UTC")
    df["timestamp"] = df["timestamp"].dt.tz_convert("US/Eastern")

    df["hour"] = df["timestamp"].dt.hour
    df["minute"] = df["timestamp"].dt.minute
    df["date"] = df["timestamp"].dt.date

    dual_print(f"   Loaded {len(df)} rows, {df['ticker'].nunique()} tickers")
    return df


def is_in_premarket(hour, minute):
    t = _mins(hour, minute)
    return (_mins(PREMARKET_START_H, PREMARKET_START_M) <= t) and (t < _mins(MARKET_OPEN_H, MARKET_OPEN_M))


def is_in_regular_market(hour, minute):
    t = _mins(hour, minute)
    return (_mins(MARKET_OPEN_H, MARKET_OPEN_M) <= t) and (t < _mins(MARKET_CLOSE_H, MARKET_CLOSE_M))


def is_in_target_window(hour, minute):
    t = _mins(hour, minute)
    return (_mins(MARKET_OPEN_H, MARKET_OPEN_M) <= t) and (t < _mins(TARGET_END_H, TARGET_END_M))


def filter_regular_market_1m(df):
    mask = df.apply(lambda r: is_in_regular_market(r["hour"], r["minute"]), axis=1)
    return df[mask].copy()


def filter_target_window_1m(df):
    mask = df.apply(lambda r: is_in_target_window(r["hour"], r["minute"]), axis=1)
    return df[mask].copy()


def filter_premarket_1m(df):
    mask = df.apply(lambda r: is_in_premarket(r["hour"], r["minute"]), axis=1)
    return df[mask].copy()


def extract_premarket_features(premarket_df, previous_close, stock_volatility=0.02):
    if premarket_df is None or len(premarket_df) == 0:
        return None, None

    seq_features = []
    for i in range(len(premarket_df)):
        row = premarket_df.iloc[i]
        open_norm = (row["Open"] - previous_close) / (previous_close * stock_volatility)
        high_norm = (row["High"] - previous_close) / (previous_close * stock_volatility)
        low_norm = (row["Low"] - previous_close) / (previous_close * stock_volatility)
        close_norm = (row["Close"] - previous_close) / (previous_close * stock_volatility)
        volume = np.log1p(row["Volume"])

        momentum = (
            (row["Close"] - premarket_df.iloc[i - 1]["Close"]) /
            (premarket_df.iloc[i - 1]["Close"] * stock_volatility)
        ) if i > 0 else 0.0

        volatility = (row["High"] - row["Low"]) / (previous_close * stock_volatility)
        seq_features.append([open_norm, high_norm, low_norm, close_norm, volume, momentum, volatility])

    seq_features = np.array(seq_features, dtype=np.float32)

    multiscale = []
    for window in [5, 15, 30, 60, len(premarket_df)]:
        w = min(window, len(premarket_df))
        recent = premarket_df.tail(w)
        if len(recent) > 1:
            ret = (recent["Close"].iloc[-1] - recent["Close"].iloc[0]) / recent["Close"].iloc[0]
            vol = recent["Close"].pct_change().std()
            vol_sum = np.log1p(recent["Volume"].sum())
            hl_range = (recent["High"].max() - recent["Low"].min()) / previous_close
        else:
            ret = vol = vol_sum = hl_range = 0.0
        multiscale.extend([ret, vol, vol_sum, hl_range])

    gap = (premarket_df["Close"].iloc[-1] - previous_close) / previous_close
    multiscale.append(gap)

    return seq_features, np.nan_to_num(np.array(multiscale, dtype=np.float32), nan=0.0)


def build_timesfm_context_1m(ticker_df, prev_date, current_date):
    prev_day = ticker_df[ticker_df["date"] == prev_date].copy()
    prev_reg = filter_regular_market_1m(prev_day).sort_values("timestamp")
    prev_reg_close = prev_reg["Close"].values if len(prev_reg) > 0 else None

    today = ticker_df[ticker_df["date"] == current_date].copy()
    today_pm = filter_premarket_1m(today).sort_values("timestamp")
    today_pm_close = today_pm["Close"].values if len(today_pm) > 0 else None

    if prev_reg_close is None or today_pm_close is None:
        return None
    if len(prev_reg_close) < 100 or len(today_pm_close) < 30:
        return None

    context = np.concatenate([prev_reg_close, today_pm_close], axis=0).astype(np.float32)
    if CONTEXT_MAX_LEN is not None and len(context) > CONTEXT_MAX_LEN:
        context = context[-CONTEXT_MAX_LEN:]
    return context


def context_prices_to_returns(context_seq):

    returns = np.zeros(len(context_seq), dtype=np.float32)
    for j in range(1, len(context_seq)):
        if context_seq[j - 1] != 0:
            returns[j] = ((context_seq[j] - context_seq[j - 1]) / context_seq[j - 1]) * 100.0
    return returns


def pad_context_returns(ctx_returns, max_len=CONTEXT_MAX_LEN):

    padded = np.zeros(max_len, dtype=np.float32)
    n = len(ctx_returns)
    if n >= max_len:
        padded[:] = ctx_returns[-max_len:]
    else:
        padded[max_len - n:] = ctx_returns
    return padded


def extract_context_summary(ctx_returns):

    feats = []
    for w in [10, 30, 60, 120, 240, 390]:
        window = ctx_returns[-w:]
        nonzero = window[window != 0]
        if len(nonzero) > 1:
            feats.extend([
                float(np.mean(nonzero)),
                float(np.std(nonzero)),
                float(np.min(nonzero)),
                float(np.max(nonzero)),
                float(np.sum(nonzero)),
            ])
        else:
            feats.extend([0.0, 0.0, 0.0, 0.0, 0.0])
    feats.append(float(np.sum(ctx_returns)))       # overall cumulative return
    feats.append(float(np.sum(ctx_returns != 0)))   # valid bar count
    return np.array(feats, dtype=np.float32)


def get_previous_close(prev_day_regular_df):
    if prev_day_regular_df is None or len(prev_day_regular_df) == 0:
        return None
    return float(prev_day_regular_df["Close"].iloc[-1])


def compute_stock_volatility_from_dates(df_ticker, dates):
    dates_set = set(dates)
    mask = df_ticker["date"].apply(lambda d: d in dates_set)
    subset = df_ticker[mask].copy()

    reg_subset = filter_regular_market_1m(subset).sort_values("timestamp")

    if len(reg_subset) < 100:
        return 0.02

    returns = reg_subset["Close"].pct_change().dropna()
    stock_vol = max(float(returns.std()), 0.001)

    return stock_vol


def prepare_single_stock_data(df, ticker, train_ratio=0.70):
    df_ticker = df[df["ticker"] == ticker].copy()
    if len(df_ticker) == 0:
        return None

    all_dates = sorted(df_ticker["date"].unique())
    if len(all_dates) < 10:
        return None

    n_train_dates = int(len(all_dates) * train_ratio)
    train_dates = all_dates[:n_train_dates]

    stock_vol = compute_stock_volatility_from_dates(df_ticker, train_dates)
    dual_print(f"   {ticker}: Stock volatility from {len(train_dates)} training dates: {stock_vol:.6f}")

    sequences = []
    ctx_returns_list = []        # NEW: padded context returns for LSTM/BiLSTM
    ctx_summary_list = []        # NEW: context summary features for MLP
    pm_feats_list, ms_feats_list, targets_list, dates_list = [], [], [], []

    for i in range(1, len(all_dates)):
        current_date, prev_date = all_dates[i], all_dates[i - 1]

        day_df = df_ticker[df_ticker["date"] == current_date].copy()
        day_target = filter_target_window_1m(day_df).sort_values("timestamp")

        if len(day_target) < SEQUENCE_LENGTH:
            continue

        day_target = day_target.iloc[:SEQUENCE_LENGTH]

        first_bar = day_target.iloc[0]
        if not (first_bar["hour"] == MARKET_OPEN_H and first_bar["minute"] == MARKET_OPEN_M):
            continue

        prev_df = df_ticker[df_ticker["date"] == prev_date].copy()
        prev_reg = filter_regular_market_1m(prev_df).sort_values("timestamp")
        prev_close = get_previous_close(prev_reg)
        if prev_close is None:
            continue

        context_seq = build_timesfm_context_1m(df_ticker, prev_date, current_date)
        if context_seq is None:
            continue

        today_pm = filter_premarket_1m(day_df).sort_values("timestamp")
        if len(today_pm) < 30:
            continue

        pm_seq, ms_feats = extract_premarket_features(today_pm, prev_close, stock_vol)
        if pm_seq is None:
            continue

        if len(pm_seq) < MAX_PREMARKET_BARS:
            pad = np.zeros((MAX_PREMARKET_BARS - len(pm_seq), 7), dtype=np.float32)
            pm_seq = np.vstack([pad, pm_seq])
        else:
            pm_seq = pm_seq[-MAX_PREMARKET_BARS:]

        # --- Context returns (for LSTM / BiLSTM / MLP) ---
        ctx_rets = context_prices_to_returns(context_seq)
        ctx_padded = pad_context_returns(ctx_rets, CONTEXT_MAX_LEN)
        ctx_summary = extract_context_summary(ctx_padded)

        prices = day_target["Close"].values[:SEQUENCE_LENGTH].astype(np.float32)
        target_returns = np.zeros(SEQUENCE_LENGTH, dtype=np.float32)
        target_returns[0] = ((prices[0] - prev_close) / prev_close) * 100.0
        for j in range(1, SEQUENCE_LENGTH):
            denom = float(prices[j - 1])
            if denom != 0:
                target_returns[j] = ((prices[j] - prices[j - 1]) / denom) * 100.0

        sequences.append(context_seq)
        ctx_returns_list.append(ctx_padded)
        ctx_summary_list.append(ctx_summary)
        pm_feats_list.append(pm_seq)
        ms_feats_list.append(ms_feats)
        targets_list.append(target_returns)
        dates_list.append(current_date)

    if len(targets_list) == 0:
        return None

    return {
        "sequences": sequences,                                          # raw prices for TimesFM
        "context_returns": np.array(ctx_returns_list, dtype=np.float32), # (N, CONTEXT_MAX_LEN)
        "context_summary": np.array(ctx_summary_list, dtype=np.float32), # (N, 32)
        "premarket_features": np.array(pm_feats_list, dtype=np.float32), # (N, 300, 7)
        "multiscale_features": np.array(ms_feats_list, dtype=np.float32),# (N, 21)
        "target_returns": np.array(targets_list, dtype=np.float32),      # (N, 60)
        "dates": dates_list,
        "stock_volatility": stock_vol,
    }


# ======================================================================
# Metrics
# ======================================================================

def calculate_metrics(predictions, actuals):
    errors = predictions - actuals
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    dir_acc = float(np.mean(np.sign(predictions) == np.sign(actuals)) * 100.0)
    cum_pred, cum_actual = predictions.sum(axis=1), actuals.sum(axis=1)
    cum_dir_acc = float(np.mean(np.sign(cum_pred) == np.sign(cum_actual)) * 100.0)

    # Per-day profile correlation
    day_corrs = []
    for i in range(len(predictions)):
        if np.std(predictions[i]) > 1e-12 and np.std(actuals[i]) > 1e-12:
            c = np.corrcoef(predictions[i], actuals[i])[0, 1]
            if not np.isnan(c):
                day_corrs.append(c)
    per_day_corr = float(np.mean(day_corrs)) if day_corrs else 0.0

    # Cross-day cumulative return correlation
    if len(cum_pred) > 2 and np.std(cum_pred) > 1e-12 and np.std(cum_actual) > 1e-12:
        cross_day_corr = float(np.corrcoef(cum_pred, cum_actual)[0, 1])
        if np.isnan(cross_day_corr):
            cross_day_corr = 0.0
    else:
        cross_day_corr = 0.0

    # Flattened correlation (legacy / reference)
    flat_corr = np.corrcoef(predictions.flatten(), actuals.flatten())[0, 1]
    if np.isnan(flat_corr):
        flat_corr = 0.0

    return {
        "mae": mae,
        "rmse": rmse,
        "dir_acc": dir_acc,
        "cum_dir_acc": cum_dir_acc,
        "corr": per_day_corr,
        "cross_day_corr": cross_day_corr,
        "flat_corr": flat_corr,
    }


# ======================================================================
# MODEL 1: Historical Mean  (zero-information baseline)
# ======================================================================

class HistoricalMeanModel:


    def __init__(self):
        self.mean_returns = None

    def fit(self, y, **kwargs):
        self.mean_returns = y.mean(axis=0)

    def predict(self, **kwargs):
        n = kwargs.get("n", 1)
        return np.tile(self.mean_returns, (n, 1))


# ======================================================================
# MODEL 2: MLP  (sees: pm + ms + ctx summary)
# ======================================================================

def create_flat_features(pm, ms, ctx_summary):

    lastK = 60
    pm_tail = pm[:, -lastK:, :].reshape(len(pm), -1)     # last 60 bars flattened
    pm_last = pm[:, -1, :]                                # last bar
    pm_mean_5 = pm[:, -5:, :].mean(axis=1)
    pm_mean_15 = pm[:, -15:, :].mean(axis=1)
    pm_mean_30 = pm[:, -30:, :].mean(axis=1)
    pm_std_30 = pm[:, -30:, :].std(axis=1)
    pm_std_60 = pm[:, -60:, :].std(axis=1)

    X = np.concatenate([
        pm_tail, pm_last, pm_mean_5, pm_mean_15, pm_mean_30,
        pm_std_30, pm_std_60,
        ms,
        ctx_summary,     # <-- NEW: context sequence information
    ], axis=1)
    return np.nan_to_num(X.astype(np.float32), nan=0.0)


class MLPModel:


    def __init__(self, hidden_layer_sizes=(512, 256, 128)):
        self.model = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes, activation='relu', solver='adam',
            alpha=0.001, batch_size=32, learning_rate='adaptive', learning_rate_init=0.001,
            max_iter=500, early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
            random_state=SEED,
        )
        self.scaler_x = StandardScaler()
        self.scaler_y = StandardScaler()

    def fit(self, pm, ms, ctx_summary, y, **kwargs):
        X = self.scaler_x.fit_transform(create_flat_features(pm, ms, ctx_summary))
        self.model.fit(X, self.scaler_y.fit_transform(y))

    def predict(self, pm, ms, ctx_summary, **kwargs):
        X = self.scaler_x.transform(create_flat_features(pm, ms, ctx_summary))
        return self.scaler_y.inverse_transform(self.model.predict(X))


# ======================================================================
# MODELS 3-4: LSTM and BiLSTM  (sees: pm + ctx + ms)
# ======================================================================

class DualBranchLSTMNetwork(nn.Module):


    def __init__(self, pm_dim=7, ms_dim=21,
                 pm_hidden=128, ctx_hidden=64,
                 pm_layers=2, ctx_layers=1,
                 output_dim=60, dropout=0.3, bidirectional=False):
        super().__init__()
        self.pm_hidden = pm_hidden
        self.ctx_hidden = ctx_hidden
        self.bidirectional = bidirectional

        # Branch 1: premarket sequence
        self.pm_lstm = nn.LSTM(
            pm_dim, pm_hidden, pm_layers, batch_first=True,
            dropout=dropout if pm_layers > 1 else 0, bidirectional=bidirectional,
        )

        # Branch 2: context return sequence
        self.ctx_lstm = nn.LSTM(
            1, ctx_hidden, ctx_layers, batch_first=True,
            dropout=0, bidirectional=bidirectional,
        )

        # Static branch: multiscale features
        ms_enc_dim = 64
        self.ms_enc = nn.Sequential(
            nn.Linear(ms_dim, ms_enc_dim),
            nn.LayerNorm(ms_enc_dim),
            nn.GELU(),
        )

        pm_out_dim = pm_hidden * (2 if bidirectional else 1)
        ctx_out_dim = ctx_hidden * (2 if bidirectional else 1)
        fc_input = pm_out_dim + ctx_out_dim + ms_enc_dim

        self.fc = nn.Sequential(
            nn.Linear(fc_input, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, output_dim),
        )
        nn.init.xavier_normal_(self.fc[-1].weight, gain=0.1)
        nn.init.zeros_(self.fc[-1].bias)

    def _extract_lstm_output(self, lstm_out, hidden_dim):
  
        if self.bidirectional:
            fwd_last = lstm_out[:, -1, :hidden_dim]
            bwd_first = lstm_out[:, 0, hidden_dim:]
            return torch.cat([fwd_last, bwd_first], dim=1)
        else:
            return lstm_out[:, -1, :]

    def forward(self, pm, ctx, ms):
  
        pm_out, _ = self.pm_lstm(pm)
        pm_repr = self._extract_lstm_output(pm_out, self.pm_hidden)

        ctx_out, _ = self.ctx_lstm(ctx)
        ctx_repr = self._extract_lstm_output(ctx_out, self.ctx_hidden)

        ms_repr = self.ms_enc(ms)

        combined = torch.cat([pm_repr, ctx_repr, ms_repr], dim=1)
        return self.fc(combined)


class LSTMModel:
 

    def __init__(self, bidirectional=False, pm_hidden=128, ctx_hidden=64,
                 pm_layers=2, ctx_layers=1, dropout=0.3):
        self.net = DualBranchLSTMNetwork(
            pm_dim=7, ms_dim=21,
            pm_hidden=pm_hidden, ctx_hidden=ctx_hidden,
            pm_layers=pm_layers, ctx_layers=ctx_layers,
            output_dim=SEQUENCE_LENGTH, dropout=dropout,
            bidirectional=bidirectional,
        )
        self.scaler_y = StandardScaler()

    def fit(self, pm_train, ms_train, ctx_train, y_train,
            pm_val, ms_val, ctx_val, y_val, epochs=150, lr=1e-3):
        y_scaled = self.scaler_y.fit_transform(y_train)
        y_val_scaled = self.scaler_y.transform(y_val)

        t_pm = torch.FloatTensor(pm_train)
        t_ctx = torch.FloatTensor(ctx_train).unsqueeze(-1)   # (N, 1024) ? (N, 1024, 1)
        t_ms = torch.FloatTensor(ms_train)
        t_y = torch.FloatTensor(y_scaled)

        v_pm = torch.FloatTensor(pm_val)
        v_ctx = torch.FloatTensor(ctx_val).unsqueeze(-1)
        v_ms = torch.FloatTensor(ms_val)
        v_y = torch.FloatTensor(y_val_scaled)

        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.MSELoss()

        best_loss, best_state, patience = float("inf"), None, 0
        for _ in range(epochs):
            self.net.train()
            opt.zero_grad()
            loss = criterion(self.net(t_pm, t_ctx, t_ms), t_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            opt.step()

            self.net.eval()
            with torch.no_grad():
                v_loss = criterion(self.net(v_pm, v_ctx, v_ms), v_y).item()

            if v_loss < best_loss - 1e-4:
                best_loss = v_loss
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= 20:
                    break

        if best_state:
            self.net.load_state_dict(best_state)

    def predict(self, pm, ms, ctx):
        self.net.eval()
        with torch.no_grad():
            t_pm = torch.FloatTensor(pm)
            t_ctx = torch.FloatTensor(ctx).unsqueeze(-1)
            t_ms = torch.FloatTensor(ms)
            preds = self.net(t_pm, t_ctx, t_ms).numpy()
        return self.scaler_y.inverse_transform(preds)


# ======================================================================
# MODEL 5: TimesFM Base  (sees: ctx as raw prices via foundation model)
# ======================================================================

class TimesFMBase:


    def __init__(self):
        self.tfm = None
        self.tfm_available = False
        self._try_load_tfm()

    def _try_load_tfm(self):
        try:
            import timesfm
            self.tfm = timesfm.TimesFm(
                hparams=timesfm.TimesFmHparams(
                    backend="gpu", per_core_batch_size=32, horizon_len=SEQUENCE_LENGTH,
                    num_layers=20, model_dims=1280,
                ),
                checkpoint=timesfm.TimesFmCheckpoint(
                    huggingface_repo_id="google/timesfm-1.0-200m-pytorch"
                ),
            )
            self.tfm_available = True
        except Exception as e:
            dual_print(f"   TimesFM load failed: {e}")
            self.tfm_available = False

    def fit(self, sequences, y):
        pass

    def predict(self, sequences):
        if not self.tfm_available:
            return np.zeros((len(sequences), SEQUENCE_LENGTH), dtype=np.float32)

        preds = []
        for seq in sequences:
            try:
                forecast, _ = self.tfm.forecast([seq], freq=[0])
                forecast = forecast[0, :SEQUENCE_LENGTH]
                base = seq[-1] if len(seq) > 0 else 1.0
                returns = np.zeros(SEQUENCE_LENGTH, dtype=np.float32)
                returns[0] = ((forecast[0] - base) / base) * 100.0 if base != 0 else 0.0
                for i in range(1, SEQUENCE_LENGTH):
                    denom = forecast[i - 1] if forecast[i - 1] != 0 else 1.0
                    returns[i] = ((forecast[i] - forecast[i - 1]) / denom) * 100.0
                preds.append(returns)
            except:
                preds.append(np.zeros(SEQUENCE_LENGTH, dtype=np.float32))
        return np.array(preds, dtype=np.float32)


# ======================================================================
# SHARED: DirectionalLoss
# ======================================================================

class DirectionalLoss(nn.Module):
    def __init__(self, dir_weight=0.3, cum_weight=0.2):
        super().__init__()
        self.dir_weight = dir_weight
        self.cum_weight = cum_weight

    def forward(self, pred, target):
        mse = F.mse_loss(pred, target)
        dir_wrong = (torch.sign(pred) != torch.sign(target)).float()
        dir_penalty = (dir_wrong * torch.abs(target) * torch.abs(pred - target)).mean()
        cum_pred, cum_target = pred.sum(1), target.sum(1)
        cum_wrong = (torch.sign(cum_pred) != torch.sign(cum_target)).float()
        cum_loss = (cum_wrong * torch.abs(cum_pred - cum_target)).mean()
        return mse + self.dir_weight * dir_penalty + self.cum_weight * cum_loss


# ======================================================================
# MODEL 6: TimesFM + Attention + RF
# ======================================================================

class AttentionCorrector(nn.Module):
    def __init__(self, pm_dim=7, ms_dim=21, hidden=128, heads=4, layers=2, dropout=0.3):
        super().__init__()

        self.pm_enc = nn.Sequential(
            nn.Linear(pm_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden),
        )

        self.attn_layers = nn.ModuleList([
            nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
            for _ in range(layers)
        ])
        self.attn_norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])

        self.ff_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden, hidden * 2), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(hidden * 2, hidden),
            )
            for _ in range(layers)
        ])
        self.ff_norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])

        self.tfm_enc = nn.Sequential(
            nn.Linear(SEQUENCE_LENGTH, hidden), nn.LayerNorm(hidden),
            nn.GELU(), nn.Linear(hidden, hidden),
        )
        self.ms_enc = nn.Sequential(
            nn.Linear(ms_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden),
        )

        self.fusion = nn.Sequential(
            nn.Linear(hidden * 3, hidden * 2), nn.LayerNorm(hidden * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden * 2, hidden),
        )

        self.output = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.GELU(),
            nn.Linear(hidden // 2, SEQUENCE_LENGTH),
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, pm, ms, tfm_pred):
        pm_enc = self.pm_enc(pm)
        for attn, attn_norm, ff, ff_norm in zip(
            self.attn_layers, self.attn_norms, self.ff_layers, self.ff_norms
        ):
            out, _ = attn(pm_enc, pm_enc, pm_enc)
            pm_enc = attn_norm(pm_enc + out)
            pm_enc = ff_norm(pm_enc + ff(pm_enc))
        pm_ctx = pm_enc.mean(dim=1)

        combined = torch.cat([pm_ctx, self.tfm_enc(tfm_pred), self.ms_enc(ms)], dim=1)
        return self.output(self.fusion(combined))


class TimesFMHybridAttention:
    def __init__(self, ms_dim=21):
        self.tfm_base = TimesFMBase()
        self.corrector = AttentionCorrector(ms_dim=ms_dim)
        self.rf = MultiOutputRegressor(
            RandomForestRegressor(
                n_estimators=250, max_depth=12, min_samples_leaf=3,
                random_state=SEED, n_jobs=-1,
            )
        )
        self.scaler = StandardScaler()

    def _pm_summary(self, pm):
        return np.array([np.concatenate([
            p[-1, :], p[-5:, :].mean(0), p[-15:, :].mean(0), p[-30:, :].mean(0),
            p[-30:, :].std(0), p[-1, :] - p[-5, :].mean(0),
        ]) for p in pm], dtype=np.float32)

    def fit(self, seq_train, pm_train, ms_train, y_train,
            seq_val, pm_val, ms_val, y_val, epochs=120, lr=5e-4):
        self.tfm_base.fit(seq_train, y_train)
        if not self.tfm_base.tfm_available:
            return

        tfm_train = self.tfm_base.predict(seq_train)
        tfm_val = self.tfm_base.predict(seq_val)

        criterion = DirectionalLoss()
        opt = torch.optim.AdamW(self.corrector.parameters(), lr=lr, weight_decay=1e-4)

        t_pm = torch.FloatTensor(pm_train)
        t_ms = torch.FloatTensor(ms_train)
        t_tfm = torch.FloatTensor(tfm_train)
        t_y = torch.FloatTensor(y_train)
        v_pm = torch.FloatTensor(pm_val)
        v_ms = torch.FloatTensor(ms_val)
        v_tfm = torch.FloatTensor(tfm_val)
        v_y = torch.FloatTensor(y_val)

        best_loss, best_state, patience = float("inf"), None, 0
        for _ in range(epochs):
            self.corrector.train()
            opt.zero_grad()
            loss = criterion(t_tfm + self.corrector(t_pm, t_ms, t_tfm), t_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.corrector.parameters(), 1.0)
            opt.step()

            self.corrector.eval()
            with torch.no_grad():
                v_loss = criterion(
                    v_tfm + self.corrector(v_pm, v_ms, v_tfm), v_y
                ).item()

            if v_loss < best_loss - 5e-4:
                best_loss = v_loss
                best_state = {k: v.clone() for k, v in self.corrector.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= 20:
                    break

        if best_state:
            self.corrector.load_state_dict(best_state)

        self.corrector.eval()
        with torch.no_grad():
            corr_train = self.corrector(t_pm, t_ms, t_tfm).numpy()

        combined = tfm_train + corr_train
        X = self.scaler.fit_transform(np.concatenate([
            self._pm_summary(pm_train), ms_train, tfm_train, combined,
        ], axis=1))
        self.rf.fit(X, y_train - combined)

    def predict(self, sequences, pm, ms):
        tfm_pred = self.tfm_base.predict(sequences)
        self.corrector.eval()
        with torch.no_grad():
            corr = self.corrector(
                torch.FloatTensor(pm), torch.FloatTensor(ms), torch.FloatTensor(tfm_pred)
            ).numpy()
        combined = tfm_pred + corr

        X = self.scaler.transform(np.concatenate([
            self._pm_summary(pm), ms, tfm_pred, combined,
        ], axis=1))
        return combined + self.rf.predict(X), tfm_pred


# ======================================================================
# MODEL 7: TensorGate-FM (Full GatedLinear with RF)
# ======================================================================

class TuckerDecomposition(nn.Module):
    def __init__(self, T=300, F=7, r_T=8, r_F=4):
        super().__init__()
        V_init = torch.randn(T, r_T) * 0.1
        for i in range(r_T):
            V_init[:, i] += torch.linspace(-0.1, 0.1, T)
        self.V = nn.Parameter(V_init)
        self.U = nn.Parameter(torch.randn(F, r_F) * 0.1)

    def forward(self, X):
        Z = torch.einsum('ti,btf,fj->bij', self.V, X, self.U)
        return Z.reshape(Z.size(0), -1)

    def get_temporal_importance(self):
        return torch.norm(self.V, dim=1).detach().cpu().numpy()


class TensorGateMLP(nn.Module):
    def __init__(self, T=300, pm_dim=7, ms_dim=21, r_T=8, r_F=4, hidden=128, dropout=0.25):
        super().__init__()

        self.tucker = TuckerDecomposition(T=T, F=pm_dim, r_T=r_T, r_F=r_F)
        enc_input_dim = r_T * r_F + ms_dim + SEQUENCE_LENGTH

        self.enc = nn.Sequential(
            nn.Linear(enc_input_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU(),
        )

        self.gate = nn.Sequential(nn.Linear(hidden, SEQUENCE_LENGTH), nn.Sigmoid())
        self.resid = nn.Linear(hidden, SEQUENCE_LENGTH)
        nn.init.zeros_(self.resid.weight)
        nn.init.zeros_(self.resid.bias)

    def forward(self, pm, ms, tfm):
        h = self.enc(torch.cat([self.tucker(pm), ms, tfm], dim=1))
        return self.gate(h) * self.resid(h)

    def get_temporal_importance(self):
        return self.tucker.get_temporal_importance()


class TensorGateFM:
    def __init__(self, ms_dim=21, r_T=8, r_F=4):
        self.tfm_base = TimesFMBase()
        self.gated = TensorGateMLP(
            T=MAX_PREMARKET_BARS, pm_dim=7, ms_dim=ms_dim, r_T=r_T, r_F=r_F,
        )
        self.rf = MultiOutputRegressor(
            RandomForestRegressor(
                n_estimators=250, max_depth=12, min_samples_leaf=3,
                random_state=SEED, n_jobs=-1,
            )
        )
        self.scaler = StandardScaler()

    def _pm_summary(self, pm):
        return np.array([np.concatenate([
            p[-1, :], p[-5:, :].mean(0), p[-15:, :].mean(0), p[-30:, :].mean(0),
            p[-30:, :].std(0), p[-1, :] - p[-5, :].mean(0),
        ]) for p in pm], dtype=np.float32)

    def fit(self, seq_train, pm_train, ms_train, y_train,
            seq_val, pm_val, ms_val, y_val, epochs=140, lr=8e-4):
        self.tfm_base.fit(seq_train, y_train)
        if not self.tfm_base.tfm_available:
            return

        tfm_train = self.tfm_base.predict(seq_train)
        tfm_val = self.tfm_base.predict(seq_val)

        t_pm = torch.FloatTensor(pm_train)
        t_ms = torch.FloatTensor(ms_train)
        t_tfm = torch.FloatTensor(tfm_train)
        t_y = torch.FloatTensor(y_train)
        v_pm = torch.FloatTensor(pm_val)
        v_ms = torch.FloatTensor(ms_val)
        v_tfm = torch.FloatTensor(tfm_val)
        v_y = torch.FloatTensor(y_val)

        opt = torch.optim.AdamW(self.gated.parameters(), lr=lr, weight_decay=1e-4)
        crit = DirectionalLoss()

        best_loss, best_state, patience = float("inf"), None, 0
        for _ in range(epochs):
            self.gated.train()
            opt.zero_grad()
            loss = crit(t_tfm + self.gated(t_pm, t_ms, t_tfm), t_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.gated.parameters(), 1.0)
            opt.step()

            self.gated.eval()
            with torch.no_grad():
                v_loss = crit(
                    v_tfm + self.gated(v_pm, v_ms, v_tfm), v_y
                ).item()

            if v_loss < best_loss - 5e-4:
                best_loss = v_loss
                best_state = {k: v.clone() for k, v in self.gated.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= 25:
                    break

        if best_state:
            self.gated.load_state_dict(best_state)

        self.gated.eval()
        with torch.no_grad():
            corr_train = self.gated(t_pm, t_ms, t_tfm).numpy()

        combined = tfm_train + corr_train
        X = self.scaler.fit_transform(np.concatenate([
            self._pm_summary(pm_train), ms_train, tfm_train, combined,
        ], axis=1))
        self.rf.fit(X, y_train - combined)

    def predict(self, sequences, pm, ms):
        tfm_pred = self.tfm_base.predict(sequences)
        self.gated.eval()
        with torch.no_grad():
            corr = self.gated(
                torch.FloatTensor(pm), torch.FloatTensor(ms), torch.FloatTensor(tfm_pred)
            ).numpy()
        combined = tfm_pred + corr

        X = self.scaler.transform(np.concatenate([
            self._pm_summary(pm), ms, tfm_pred, combined,
        ], axis=1))
        return combined + self.rf.predict(X), tfm_pred

    def get_temporal_importance(self):
        return self.gated.get_temporal_importance()


# ======================================================================
# ABLATION MODEL 8: AttnCorrect-NoRF
# ======================================================================

class TimesFMAttentionNoRF:
    def __init__(self, ms_dim=21):
        self.tfm_base = TimesFMBase()
        self.corrector = AttentionCorrector(ms_dim=ms_dim)

    def fit(self, seq_train, pm_train, ms_train, y_train,
            seq_val, pm_val, ms_val, y_val, epochs=120, lr=5e-4):
        self.tfm_base.fit(seq_train, y_train)
        if not self.tfm_base.tfm_available:
            return

        tfm_train = self.tfm_base.predict(seq_train)
        tfm_val = self.tfm_base.predict(seq_val)

        criterion = DirectionalLoss()
        opt = torch.optim.AdamW(self.corrector.parameters(), lr=lr, weight_decay=1e-4)

        t_pm, t_ms, t_tfm, t_y = (
            torch.FloatTensor(pm_train), torch.FloatTensor(ms_train),
            torch.FloatTensor(tfm_train), torch.FloatTensor(y_train),
        )
        v_pm, v_ms, v_tfm, v_y = (
            torch.FloatTensor(pm_val), torch.FloatTensor(ms_val),
            torch.FloatTensor(tfm_val), torch.FloatTensor(y_val),
        )

        best_loss, best_state, patience = float("inf"), None, 0
        for _ in range(epochs):
            self.corrector.train()
            opt.zero_grad()
            loss = criterion(t_tfm + self.corrector(t_pm, t_ms, t_tfm), t_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.corrector.parameters(), 1.0)
            opt.step()

            self.corrector.eval()
            with torch.no_grad():
                v_loss = criterion(
                    v_tfm + self.corrector(v_pm, v_ms, v_tfm), v_y
                ).item()

            if v_loss < best_loss - 5e-4:
                best_loss = v_loss
                best_state = {k: v.clone() for k, v in self.corrector.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= 20:
                    break

        if best_state:
            self.corrector.load_state_dict(best_state)

    def predict(self, sequences, pm, ms):
        tfm_pred = self.tfm_base.predict(sequences)
        self.corrector.eval()
        with torch.no_grad():
            corr = self.corrector(
                torch.FloatTensor(pm), torch.FloatTensor(ms), torch.FloatTensor(tfm_pred)
            ).numpy()
        return tfm_pred + corr, tfm_pred


# ======================================================================
# ABLATION MODEL 9: GatedLinear-NoRF
# ======================================================================

class TensorGateNoRF:
    def __init__(self, ms_dim=21, r_T=8, r_F=4):
        self.tfm_base = TimesFMBase()
        self.gated = TensorGateMLP(
            T=MAX_PREMARKET_BARS, pm_dim=7, ms_dim=ms_dim, r_T=r_T, r_F=r_F,
        )

    def fit(self, seq_train, pm_train, ms_train, y_train,
            seq_val, pm_val, ms_val, y_val, epochs=140, lr=8e-4):
        self.tfm_base.fit(seq_train, y_train)
        if not self.tfm_base.tfm_available:
            return

        tfm_train = self.tfm_base.predict(seq_train)
        tfm_val = self.tfm_base.predict(seq_val)

        t_pm, t_ms, t_tfm, t_y = (
            torch.FloatTensor(pm_train), torch.FloatTensor(ms_train),
            torch.FloatTensor(tfm_train), torch.FloatTensor(y_train),
        )
        v_pm, v_ms, v_tfm, v_y = (
            torch.FloatTensor(pm_val), torch.FloatTensor(ms_val),
            torch.FloatTensor(tfm_val), torch.FloatTensor(y_val),
        )

        opt = torch.optim.AdamW(self.gated.parameters(), lr=lr, weight_decay=1e-4)
        crit = DirectionalLoss()

        best_loss, best_state, patience = float("inf"), None, 0
        for _ in range(epochs):
            self.gated.train()
            opt.zero_grad()
            loss = crit(t_tfm + self.gated(t_pm, t_ms, t_tfm), t_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.gated.parameters(), 1.0)
            opt.step()

            self.gated.eval()
            with torch.no_grad():
                v_loss = crit(
                    v_tfm + self.gated(v_pm, v_ms, v_tfm), v_y
                ).item()

            if v_loss < best_loss - 5e-4:
                best_loss = v_loss
                best_state = {k: v.clone() for k, v in self.gated.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= 25:
                    break

        if best_state:
            self.gated.load_state_dict(best_state)

    def predict(self, sequences, pm, ms):
        tfm_pred = self.tfm_base.predict(sequences)
        self.gated.eval()
        with torch.no_grad():
            corr = self.gated(
                torch.FloatTensor(pm), torch.FloatTensor(ms), torch.FloatTensor(tfm_pred)
            ).numpy()
        return tfm_pred + corr, tfm_pred


# ======================================================================
# ABLATION MODEL 10: GatedLinear-NoGate
# ======================================================================

class BilinearMLPNoGate(nn.Module):
    def __init__(self, T=300, pm_dim=7, ms_dim=21, r_T=8, r_F=4, hidden=128, dropout=0.25):
        super().__init__()

        self.tucker = TuckerDecomposition(T=T, F=pm_dim, r_T=r_T, r_F=r_F)
        enc_input_dim = r_T * r_F + ms_dim + SEQUENCE_LENGTH

        self.enc = nn.Sequential(
            nn.Linear(enc_input_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU(),
        )

        self.output = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.GELU(),
            nn.Linear(hidden // 2, SEQUENCE_LENGTH),
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, pm, ms, tfm):
        h = self.enc(torch.cat([self.tucker(pm), ms, tfm], dim=1))
        return self.output(h)


class TensorGateNoGate:
    def __init__(self, ms_dim=21, r_T=8, r_F=4):
        self.tfm_base = TimesFMBase()
        self.corrector = BilinearMLPNoGate(
            T=MAX_PREMARKET_BARS, pm_dim=7, ms_dim=ms_dim, r_T=r_T, r_F=r_F,
        )

    def fit(self, seq_train, pm_train, ms_train, y_train,
            seq_val, pm_val, ms_val, y_val, epochs=140, lr=8e-4):
        self.tfm_base.fit(seq_train, y_train)
        if not self.tfm_base.tfm_available:
            return

        tfm_train = self.tfm_base.predict(seq_train)
        tfm_val = self.tfm_base.predict(seq_val)

        t_pm, t_ms, t_tfm, t_y = (
            torch.FloatTensor(pm_train), torch.FloatTensor(ms_train),
            torch.FloatTensor(tfm_train), torch.FloatTensor(y_train),
        )
        v_pm, v_ms, v_tfm, v_y = (
            torch.FloatTensor(pm_val), torch.FloatTensor(ms_val),
            torch.FloatTensor(tfm_val), torch.FloatTensor(y_val),
        )

        opt = torch.optim.AdamW(self.corrector.parameters(), lr=lr, weight_decay=1e-4)
        crit = DirectionalLoss()

        best_loss, best_state, patience = float("inf"), None, 0
        for _ in range(epochs):
            self.corrector.train()
            opt.zero_grad()
            loss = crit(t_tfm + self.corrector(t_pm, t_ms, t_tfm), t_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.corrector.parameters(), 1.0)
            opt.step()

            self.corrector.eval()
            with torch.no_grad():
                v_loss = crit(
                    v_tfm + self.corrector(v_pm, v_ms, v_tfm), v_y
                ).item()

            if v_loss < best_loss - 5e-4:
                best_loss = v_loss
                best_state = {k: v.clone() for k, v in self.corrector.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= 25:
                    break

        if best_state:
            self.corrector.load_state_dict(best_state)

    def predict(self, sequences, pm, ms):
        tfm_pred = self.tfm_base.predict(sequences)
        self.corrector.eval()
        with torch.no_grad():
            corr = self.corrector(
                torch.FloatTensor(pm), torch.FloatTensor(ms), torch.FloatTensor(tfm_pred)
            ).numpy()
        return tfm_pred + corr, tfm_pred


# ======================================================================
# ABLATION MODEL 11: GatedLinear-NoBilinear
# ======================================================================

class GatedMLPNoBilinear(nn.Module):
    def __init__(self, last_k=60, pm_dim=7, ms_dim=21, hidden=128, dropout=0.25):
        super().__init__()

        self.last_k = last_k
        enc_input_dim = last_k * pm_dim + ms_dim + SEQUENCE_LENGTH

        self.enc = nn.Sequential(
            nn.Linear(enc_input_dim, hidden * 2), nn.LayerNorm(hidden * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden * 2, hidden), nn.GELU(),
        )

        self.gate = nn.Sequential(nn.Linear(hidden, SEQUENCE_LENGTH), nn.Sigmoid())
        self.resid = nn.Linear(hidden, SEQUENCE_LENGTH)
        nn.init.zeros_(self.resid.weight)
        nn.init.zeros_(self.resid.bias)

    def forward(self, pm, ms, tfm):
        pm_flat = pm[:, -self.last_k:, :].reshape(pm.size(0), -1)
        h = self.enc(torch.cat([pm_flat, ms, tfm], dim=1))
        return self.gate(h) * self.resid(h)


class TensorGateNoBilinear:
    def __init__(self, ms_dim=21, last_k=60):
        self.tfm_base = TimesFMBase()
        self.gated = GatedMLPNoBilinear(last_k=last_k, pm_dim=7, ms_dim=ms_dim)

    def fit(self, seq_train, pm_train, ms_train, y_train,
            seq_val, pm_val, ms_val, y_val, epochs=140, lr=8e-4):
        self.tfm_base.fit(seq_train, y_train)
        if not self.tfm_base.tfm_available:
            return

        tfm_train = self.tfm_base.predict(seq_train)
        tfm_val = self.tfm_base.predict(seq_val)

        t_pm, t_ms, t_tfm, t_y = (
            torch.FloatTensor(pm_train), torch.FloatTensor(ms_train),
            torch.FloatTensor(tfm_train), torch.FloatTensor(y_train),
        )
        v_pm, v_ms, v_tfm, v_y = (
            torch.FloatTensor(pm_val), torch.FloatTensor(ms_val),
            torch.FloatTensor(tfm_val), torch.FloatTensor(y_val),
        )

        opt = torch.optim.AdamW(self.gated.parameters(), lr=lr, weight_decay=1e-4)
        crit = DirectionalLoss()

        best_loss, best_state, patience = float("inf"), None, 0
        for _ in range(epochs):
            self.gated.train()
            opt.zero_grad()
            loss = crit(t_tfm + self.gated(t_pm, t_ms, t_tfm), t_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.gated.parameters(), 1.0)
            opt.step()

            self.gated.eval()
            with torch.no_grad():
                v_loss = crit(
                    v_tfm + self.gated(v_pm, v_ms, v_tfm), v_y
                ).item()

            if v_loss < best_loss - 5e-4:
                best_loss = v_loss
                best_state = {k: v.clone() for k, v in self.gated.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= 25:
                    break

        if best_state:
            self.gated.load_state_dict(best_state)

    def predict(self, sequences, pm, ms):
        tfm_pred = self.tfm_base.predict(sequences)
        self.gated.eval()
        with torch.no_grad():
            corr = self.gated(
                torch.FloatTensor(pm), torch.FloatTensor(ms), torch.FloatTensor(tfm_pred)
            ).numpy()
        return tfm_pred + corr, tfm_pred


# ======================================================================
# ABLATION MODEL 12: AttnCorrect-NoAttn
# ======================================================================

class MeanPoolCorrector(nn.Module):
    def __init__(self, pm_dim=7, ms_dim=21, hidden=128, dropout=0.3):
        super().__init__()

        self.pm_enc = nn.Sequential(
            nn.Linear(pm_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden),
        )

        self.pool_mlp = nn.Sequential(
            nn.Linear(hidden, hidden * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden),
        )

        self.tfm_enc = nn.Sequential(
            nn.Linear(SEQUENCE_LENGTH, hidden), nn.LayerNorm(hidden),
            nn.GELU(), nn.Linear(hidden, hidden),
        )
        self.ms_enc = nn.Sequential(
            nn.Linear(ms_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden),
        )

        self.fusion = nn.Sequential(
            nn.Linear(hidden * 3, hidden * 2), nn.LayerNorm(hidden * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden * 2, hidden),
        )

        self.output = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.GELU(),
            nn.Linear(hidden // 2, SEQUENCE_LENGTH),
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, pm, ms, tfm_pred):
        pm_ctx = self.pool_mlp(self.pm_enc(pm).mean(dim=1))
        combined = torch.cat([pm_ctx, self.tfm_enc(tfm_pred), self.ms_enc(ms)], dim=1)
        return self.output(self.fusion(combined))


class TimesFMMeanPoolNoRF:
    def __init__(self, ms_dim=21):
        self.tfm_base = TimesFMBase()
        self.corrector = MeanPoolCorrector(ms_dim=ms_dim)

    def fit(self, seq_train, pm_train, ms_train, y_train,
            seq_val, pm_val, ms_val, y_val, epochs=120, lr=5e-4):
        self.tfm_base.fit(seq_train, y_train)
        if not self.tfm_base.tfm_available:
            return

        tfm_train = self.tfm_base.predict(seq_train)
        tfm_val = self.tfm_base.predict(seq_val)

        criterion = DirectionalLoss()
        opt = torch.optim.AdamW(self.corrector.parameters(), lr=lr, weight_decay=1e-4)

        t_pm, t_ms, t_tfm, t_y = (
            torch.FloatTensor(pm_train), torch.FloatTensor(ms_train),
            torch.FloatTensor(tfm_train), torch.FloatTensor(y_train),
        )
        v_pm, v_ms, v_tfm, v_y = (
            torch.FloatTensor(pm_val), torch.FloatTensor(ms_val),
            torch.FloatTensor(tfm_val), torch.FloatTensor(y_val),
        )

        best_loss, best_state, patience = float("inf"), None, 0
        for _ in range(epochs):
            self.corrector.train()
            opt.zero_grad()
            loss = criterion(t_tfm + self.corrector(t_pm, t_ms, t_tfm), t_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.corrector.parameters(), 1.0)
            opt.step()

            self.corrector.eval()
            with torch.no_grad():
                v_loss = criterion(
                    v_tfm + self.corrector(v_pm, v_ms, v_tfm), v_y
                ).item()

            if v_loss < best_loss - 5e-4:
                best_loss = v_loss
                best_state = {k: v.clone() for k, v in self.corrector.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= 20:
                    break

        if best_state:
            self.corrector.load_state_dict(best_state)

    def predict(self, sequences, pm, ms):
        tfm_pred = self.tfm_base.predict(sequences)
        self.corrector.eval()
        with torch.no_grad():
            corr = self.corrector(
                torch.FloatTensor(pm), torch.FloatTensor(ms), torch.FloatTensor(tfm_pred)
            ).numpy()
        return tfm_pred + corr, tfm_pred


# ======================================================================
# TRAINING AND EVALUATION
# ======================================================================

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_and_evaluate_stock(df, ticker, verbose=True, run_ablation=True):
    if verbose:
        dual_print(f"\n{'='*80}\nPROCESSING: {ticker}\n{'='*80}")

    data = prepare_single_stock_data(df, ticker, train_ratio=0.70)
    if data is None:
        dual_print(f"   ERROR: Could not prepare data for {ticker}")
        return None

    n_samples = len(data["target_returns"])
    train_idx = int(n_samples * 0.70)
    val_idx = int(n_samples * 0.85)

    # ----- Shared data splits -----
    seq_train = data["sequences"][:train_idx]
    seq_val   = data["sequences"][train_idx:val_idx]
    seq_test  = data["sequences"][val_idx:]

    pm_train = data["premarket_features"][:train_idx]
    pm_val   = data["premarket_features"][train_idx:val_idx]
    pm_test  = data["premarket_features"][val_idx:]

    ms_train = data["multiscale_features"][:train_idx]
    ms_val   = data["multiscale_features"][train_idx:val_idx]
    ms_test  = data["multiscale_features"][val_idx:]

    ctx_train = data["context_returns"][:train_idx]
    ctx_val   = data["context_returns"][train_idx:val_idx]
    ctx_test  = data["context_returns"][val_idx:]

    ctxs_train = data["context_summary"][:train_idx]
    ctxs_val   = data["context_summary"][train_idx:val_idx]
    ctxs_test  = data["context_summary"][val_idx:]

    y_train = data["target_returns"][:train_idx]
    y_val   = data["target_returns"][train_idx:val_idx]
    y_test  = data["target_returns"][val_idx:]

#    if verbose:
#        dual_print(f"   Split: Train={len(y_train)}, Val={len(y_val)}, Test={len(y_test)}")
#        dual_print(f"   Data shapes — pm: {pm_train.shape}, ms: {ms_train.shape}, "
#                    f"ctx: {ctx_train.shape}, ctx_summary: {ctxs_train.shape}")

    results = {}

    # ------------------------------------------------------------------
    # MODEL 1: Historical Mean  (no test-time data)
    # ------------------------------------------------------------------
    if verbose:
        dual_print("   Training baselines...")

    hist_mean = HistoricalMeanModel()
    hist_mean.fit(y=y_train)
    results["01_HistMean"] = calculate_metrics(hist_mean.predict(n=len(y_test)), y_test)

    # ------------------------------------------------------------------
    # MODEL 2: MLP  (pm + ms + ctx_summary)
    # ------------------------------------------------------------------
    reset_seed()
    mlp = MLPModel()
    mlp.fit(pm_train, ms_train, ctxs_train, y_train)
    results["02_MLP"] = calculate_metrics(
        mlp.predict(pm_test, ms_test, ctxs_test), y_test
    )
    if verbose:
        n_mlp_feats = create_flat_features(pm_test[:1], ms_test[:1], ctxs_test[:1]).shape[1]
        dual_print(f"      MLP input features: {n_mlp_feats}")

    # ------------------------------------------------------------------
    # MODEL 3: LSTM  (pm + ctx + ms — dual branch)
    # ------------------------------------------------------------------
    reset_seed()
    lstm = LSTMModel(bidirectional=False)
    lstm.fit(pm_train, ms_train, ctx_train, y_train,
             pm_val, ms_val, ctx_val, y_val)
    results["03_LSTM"] = calculate_metrics(
        lstm.predict(pm_test, ms_test, ctx_test), y_test
    )
    if verbose:
        dual_print(f"      LSTM params: {count_parameters(lstm.net):,}")

    # ------------------------------------------------------------------
    # MODEL 4: BiLSTM  (pm + ctx + ms — dual branch)
    # ------------------------------------------------------------------
    reset_seed()
    bilstm = LSTMModel(bidirectional=True)
    bilstm.fit(pm_train, ms_train, ctx_train, y_train,
               pm_val, ms_val, ctx_val, y_val)
    results["04_BiLSTM"] = calculate_metrics(
        bilstm.predict(pm_test, ms_test, ctx_test), y_test
    )
    if verbose:
        dual_print(f"      BiLSTM params: {count_parameters(bilstm.net):,}")

    # ------------------------------------------------------------------
    # MODEL 5: TimesFM Base  (ctx as raw prices through foundation model)
    # ------------------------------------------------------------------
    reset_seed()
    tfm_base = TimesFMBase()
    tfm_base.fit(seq_train, y_train)
    results["05_TimesFM_Base"] = calculate_metrics(tfm_base.predict(seq_test), y_test)

    # ------------------------------------------------------------------
    # MODELS 6-12: TimesFM hybrids + ablations  (require TimesFM)
    # ------------------------------------------------------------------
    if tfm_base.tfm_available:
        if verbose:
            dual_print("   Training full models...")

        # MODEL 6: AttnCorrect + RF
        reset_seed()
        hybrid_attn = TimesFMHybridAttention(ms_dim=ms_train.shape[1])
        hybrid_attn.fit(seq_train, pm_train, ms_train, y_train,
                        seq_val, pm_val, ms_val, y_val)
        pred_attn, _ = hybrid_attn.predict(seq_test, pm_test, ms_test)
        results["06_AttnCorrect_RF"] = calculate_metrics(pred_attn, y_test)
        if verbose:
            dual_print(f"      AttnCorrect params: {count_parameters(hybrid_attn.corrector):,}")

        # MODEL 7: GatedLinear + RF
        reset_seed()
        tensorgate = TensorGateFM(ms_dim=ms_train.shape[1])
        tensorgate.fit(seq_train, pm_train, ms_train, y_train,
                       seq_val, pm_val, ms_val, y_val)
        pred_tg, _ = tensorgate.predict(seq_test, pm_test, ms_test)
        results["07_GatedLinear_RF"] = calculate_metrics(pred_tg, y_test)
        if verbose:
            dual_print(f"      GatedLinear params: {count_parameters(tensorgate.gated):,}")

        if run_ablation:
            if verbose:
                dual_print("   Training ablation models...")

            # MODEL 8: AttnCorrect-NoRF
            reset_seed()
            attn_no_rf = TimesFMAttentionNoRF(ms_dim=ms_train.shape[1])
            attn_no_rf.fit(seq_train, pm_train, ms_train, y_train,
                           seq_val, pm_val, ms_val, y_val)
            pred_attn_no_rf, _ = attn_no_rf.predict(seq_test, pm_test, ms_test)
            results["08_AttnCorrect_NoRF"] = calculate_metrics(pred_attn_no_rf, y_test)

            # MODEL 9: GatedLinear-NoRF
            reset_seed()
            gated_no_rf = TensorGateNoRF(ms_dim=ms_train.shape[1])
            gated_no_rf.fit(seq_train, pm_train, ms_train, y_train,
                            seq_val, pm_val, ms_val, y_val)
            pred_gated_no_rf, _ = gated_no_rf.predict(seq_test, pm_test, ms_test)
            results["09_GatedLinear_NoRF"] = calculate_metrics(pred_gated_no_rf, y_test)

            # MODEL 10: GatedLinear-NoGate
            reset_seed()
            gated_no_gate = TensorGateNoGate(ms_dim=ms_train.shape[1])
            gated_no_gate.fit(seq_train, pm_train, ms_train, y_train,
                              seq_val, pm_val, ms_val, y_val)
            pred_no_gate, _ = gated_no_gate.predict(seq_test, pm_test, ms_test)
            results["10_GatedLinear_NoGate"] = calculate_metrics(pred_no_gate, y_test)

            # MODEL 11: GatedLinear-NoBilinear
            reset_seed()
            gated_no_bilinear = TensorGateNoBilinear(ms_dim=ms_train.shape[1])
            gated_no_bilinear.fit(seq_train, pm_train, ms_train, y_train,
                                  seq_val, pm_val, ms_val, y_val)
            pred_no_bilinear, _ = gated_no_bilinear.predict(seq_test, pm_test, ms_test)
            results["11_GatedLinear_NoBilinear"] = calculate_metrics(pred_no_bilinear, y_test)

            # MODEL 12: AttnCorrect-NoAttn
            reset_seed()
            attn_no_attn = TimesFMMeanPoolNoRF(ms_dim=ms_train.shape[1])
            attn_no_attn.fit(seq_train, pm_train, ms_train, y_train,
                             seq_val, pm_val, ms_val, y_val)
            pred_no_attn, _ = attn_no_attn.predict(seq_test, pm_test, ms_test)
            results["12_AttnCorrect_NoAttn"] = calculate_metrics(pred_no_attn, y_test)

    return results


def main():
    global OUTPUT_FILE
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"tensorgate_ABLATION_FAIR_results_{timestamp}.txt"
    OUTPUT_FILE = open(output_filename, "w")

      try:
#        dual_print("=" * 100)
#        dual_print("TENSORGATE-FM - ABLATION STUDY (FAIR DATA ACCESS)")
#        dual_print("=" * 100)
#        dual_print(f"Stocks: {', '.join(TICKERS)}")
#        dual_print(f"Models: Baselines (1-5), Full (6-7), Ablations (8-12)")
#        dual_print(f"Random seed: {SEED}")
#        dual_print()
#        dual_print("DATA ACCESS TABLE")
#        dual_print("-" * 80)
#        dual_print(f"  {'Model':<30} {'pm':<6} {'ms':<6} {'ctx':<6} {'TFM':<6} {'RF':<6}")
#        dual_print("-" * 80)
#        dual_print(f"  {'01 HistMean':<30} {'—':<6} {'—':<6} {'—':<6} {'—':<6} {'—':<6}")
#        dual_print(f"  {'02 MLP':<30} {'yes':<6} {'yes':<6} {'sum':<6} {'—':<6} {'—':<6}")
#        dual_print(f"  {'03 LSTM':<30} {'yes':<6} {'yes':<6} {'seq':<6} {'—':<6} {'—':<6}")
#        dual_print(f"  {'04 BiLSTM':<30} {'yes':<6} {'yes':<6} {'seq':<6} {'—':<6} {'—':<6}")
#        dual_print(f"  {'05 TimesFM Base':<30} {'—':<6} {'—':<6} {'raw':<6} {'yes':<6} {'—':<6}")
#        dual_print(f"  {'06 AttnCorrect+RF':<30} {'yes':<6} {'yes':<6} {'via':<6} {'yes':<6} {'yes':<6}")
#        dual_print(f"  {'07 GatedLinear+RF':<30} {'yes':<6} {'yes':<6} {'via':<6} {'yes':<6} {'yes':<6}")
#        dual_print(f"  {'08 AttnCorrect-NoRF':<30} {'yes':<6} {'yes':<6} {'via':<6} {'yes':<6} {'—':<6}")
#        dual_print(f"  {'09 GatedLinear-NoRF':<30} {'yes':<6} {'yes':<6} {'via':<6} {'yes':<6} {'—':<6}")
#        dual_print(f"  {'10 NoGate':<30} {'yes':<6} {'yes':<6} {'via':<6} {'yes':<6} {'—':<6}")
#        dual_print(f"  {'11 NoBilinear':<30} {'yes':<6} {'yes':<6} {'via':<6} {'yes':<6} {'—':<6}")
#        dual_print(f"  {'12 NoAttn':<30} {'yes':<6} {'yes':<6} {'via':<6} {'yes':<6} {'—':<6}")
#        dual_print("-" * 80)
#        dual_print("  pm=premarket bars, ms=multiscale stats, ctx=context sequence")
#        dual_print("  sum=summary stats, seq=full sequence via LSTM, raw=prices to TFM")
#        dual_print("  via=context enters through TFM forecast (not raw)")
#        dual_print("=" * 100)

        df = load_data_from_csv("data.csv")

        all_results = {}
        for ticker in TICKERS:
            if ticker not in df["ticker"].unique():
                continue
            results = train_and_evaluate_stock(df, ticker, verbose=True, run_ablation=True)
            if results:
                all_results[ticker] = results

        # ---- Aggregate results ----
        dual_print("\n" + "=" * 100)
        dual_print("AGGREGATE RESULTS")
        dual_print("=" * 100)

        all_models = sorted(set(m for r in all_results.values() for m in r.keys()))
        avg_results = {}
        for model in all_models:
            metrics = [all_results[t][model] for t in all_results if model in all_results[t]]
            if metrics:
                avg_results[model] = {
                    k: np.mean([m[k] for m in metrics])
                    for k in ['mae', 'rmse', 'corr', 'cross_day_corr', 'flat_corr', 'dir_acc', 'cum_dir_acc']
                }
                avg_results[model]['n'] = len(metrics)

        dual_print(f"\n{'Model':<30} {'MAE(%)':<10} {'RMSE(%)':<10} {'PerDay':<10} "
                    f"{'CrossDay':<10} {'Flat(ref)':<10} {'DirAcc':<10} {'CumDir':<10}")
        dual_print("-" * 100)
        for name, m in sorted(avg_results.items(), key=lambda x: x[1]['rmse']):
            dual_print(f"{name:<30} {m['mae']:<10.4f} {m['rmse']:<10.4f} "
                        f"{m['corr']:<10.4f} {m['cross_day_corr']:<10.4f} "
                        f"{m['flat_corr']:<10.4f} {m['dir_acc']:<10.1f} "
                        f"{m['cum_dir_acc']:<10.1f}")

        # ---- Ablation analysis ----
        dual_print("\n" + "=" * 100)
        dual_print("ABLATION ANALYSIS")
        dual_print("=" * 100)

        comparisons = [
            ("07_GatedLinear_RF", "09_GatedLinear_NoRF", "RF (GatedLinear)"),
            ("06_AttnCorrect_RF", "08_AttnCorrect_NoRF", "RF (AttnCorrect)"),
            ("09_GatedLinear_NoRF", "10_GatedLinear_NoGate", "Gating Mechanism"),
            ("09_GatedLinear_NoRF", "11_GatedLinear_NoBilinear", "Bilinear Projection"),
            ("08_AttnCorrect_NoRF", "12_AttnCorrect_NoAttn", "Self-Attention"),
        ]

        for full_key, ablation_key, name in comparisons:
            if full_key in avg_results and ablation_key in avg_results:
                full = avg_results[full_key]
                ablation = avg_results[ablation_key]
                dual_print(f"\n{name}:")
                dual_print(f"   With:    RMSE={full['rmse']:.4f}%, "
                            f"PerDayCorr={full['corr']:.4f}, "
                            f"CrossDayCorr={full['cross_day_corr']:.4f}")
                dual_print(f"   Without: RMSE={ablation['rmse']:.4f}%, "
                            f"PerDayCorr={ablation['corr']:.4f}, "
                            f"CrossDayCorr={ablation['cross_day_corr']:.4f}")
                dual_print(f"   Delta:   RMSE {ablation['rmse']-full['rmse']:+.4f}%, "
                            f"PerDayCorr {full['corr']-ablation['corr']:+.4f}, "
                            f"CrossDayCorr {full['cross_day_corr']-ablation['cross_day_corr']:+.4f}")

        # ---- Per-stock detailed table ----
        dual_print("\n" + "=" * 100)
        dual_print("PER-STOCK DETAILED RESULTS (for paper tables)")
        dual_print("=" * 100)

        key_models = [
            "01_HistMean", "02_MLP", "03_LSTM", "04_BiLSTM",
            "05_TimesFM_Base", "06_AttnCorrect_RF", "07_GatedLinear_RF",
            "08_AttnCorrect_NoRF", "09_GatedLinear_NoRF",
            "10_GatedLinear_NoGate", "11_GatedLinear_NoBilinear", "12_AttnCorrect_NoAttn",
        ]

        for model_key in key_models:
            dual_print(f"\n--- {model_key} ---")
            dual_print(f"  {'Stock':<8} {'RMSE(%)':<10} {'PerDay':<10} {'CrossDay':<10} "
                        f"{'Flat(ref)':<10} {'DirAcc':<10} {'CumDir':<10}")
            for ticker in TICKERS:
                if ticker in all_results and model_key in all_results[ticker]:
                    m = all_results[ticker][model_key]
                    dual_print(f"  {ticker:<8} {m['rmse']:<10.4f} {m['corr']:<10.4f} "
                                f"{m['cross_day_corr']:<10.4f} {m['flat_corr']:<10.4f} "
                                f"{m['dir_acc']:<10.1f} {m['cum_dir_acc']:<10.1f}")

        dual_print("\n" + "=" * 100)
        dual_print(f"Results saved to: {output_filename}")
        dual_print("=" * 100)

    finally:
        if OUTPUT_FILE:
            OUTPUT_FILE.close()


if __name__ == "__main__":
    main()
