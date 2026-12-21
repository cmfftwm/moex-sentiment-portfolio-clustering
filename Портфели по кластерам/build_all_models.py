"""Расчёт портфелей M0–M3 для 41 бумаги и групп из clusters.json.

M1 и M2 используют общие прогнозы LightGBM с разными весами.
Для M3 дополнительно оценивается вклад сентимента и выхода из акций.
Параметры выборки и порядок запуска приведены в README.md.
"""

import os
import json
import sqlite3
import pandas as pd
import numpy as np
import polars as pl
import lightgbm as lgb

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(BASE_DIR, "Подготовка данных")
LAG_SENT = os.environ.get("LAG_SENT", "0") == "1"   # 0 = новости текущего дня, 1 = сдвиг на торговый день
BASE_41  = os.environ.get("BASE_41", "1") == "1"     # 1 = ограничить обучение 41 бумагой
P21      = os.environ.get("P21", "0") == "1"          # 1 = «41 акция на 2021-2025» (только 41, отдельный прогон)

# Общий набор из 41 бумаги включает все тикеры групп A и B.
UNI41_TICKERS = ["AFLT", "ALRS", "BSPB", "CBOM", "SBER", "SBERP", "T", "VTBR", "PIKK", "SMLT",
                 "PLZL", "AFKS", "MDMG", "CHMF", "GMKN", "MAGN", "MTLR", "NLMK", "RUAL", "FLOT",
                 "BANE", "GAZP", "LKOH", "NVTK", "ROSN", "SNGS", "SNGSP", "TATN", "TATNP", "MGNT",
                 "MTSS", "RTKM", "TRNFP", "MOEX", "PHOR", "FEES", "IRAO", "MSNG", "UPRO", "ENPG", "OZON"]

_period = "2021_2025" if P21 else "2022_2025"
_sfx = ("" if LAG_SENT else "_nolag") + ("_41" if BASE_41 else "")
CACHE_DIR = os.path.join(BASE_DIR, f"_cache_{_period}" + _sfx)
OUT_SUFFIX = "_2021" if P21 else ""
os.makedirs(CACHE_DIR, exist_ok=True)
print(f"LAG_SENT={LAG_SENT} | BASE_41={BASE_41} | P21={P21} (период {_period})")

DS_VOL   = os.path.join(DATA_DIR, "dataset_vol.parquet")
DS_BRENT = os.path.join(DATA_DIR, "dataset_vol_brent.parquet")
CLUSTERS_JSON = os.path.join(BASE_DIR, "clusters.json")

MKT_DIR   = os.path.join(PROJECT_DIR, "Парсер рыночных данных")
DIVS_CSV   = os.path.join(MKT_DIR, "dividends_moex.csv")
USDRUB_CSV = os.path.join(MKT_DIR, "usdrub_cbr.csv")
CBR_CSV    = os.path.join(MKT_DIR, "cbr_key_rate_2020_2025.csv")
IMOEX_DB   = os.path.join(MKT_DIR, "moex_indices.db")

# ─── Параметры периода ────────────────────────────────────────────────────────
if P21:
    TEST_START, TEST_END, COMMON_END_STR = "2021-01-01", "2025-12-01", "2025-12-31"
else:
    TEST_START, TEST_END, COMMON_END_STR = "2022-02-01", "2025-02-01", "2025-02-01"

# кэш ЦБ: календарное начисление (проценты копятся и в выходные) — стандарт; CBR_CAL=0 задаёт начисление по торговым дням
CBR_CAL = os.environ.get("CBR_CAL", "1") == "1"

COMMISSION     = 0.0003
SOFTMAX_TEMP   = 0.1
DECAY_HALFLIFE = 365
FILTER_WINDOW_DAYS   = 252
SENT_P_SOFT = 20
SENT_P_HARD = 10
MIN_HIST_DAYS = 60

TOP_N_MIN, TOP_N_DEFAULT, TOP_N_MAX = 3, 5, 7
SPREAD_HIGH, SPREAD_LOW = 0.02, 0.005

LGB_PARAMS = {
    "objective": "regression", "metric": "mae", "learning_rate": 0.01,
    "num_leaves": 31, "min_data_in_leaf": 30, "feature_fraction": 0.8,
    "bagging_fraction": 0.9, "bagging_freq": 5, "lambda_l1": 0.05,
    "lambda_l2": 0.05, "verbose": -1, "seed": 42,
}

FEAT_BASE = [
    "ticker_sent_1d", "ticker_sent_7d", "ticker_sent_14d", "ticker_sent_mom",
    "ticker_news_count_1d", "ticker_news_count_7d",
    "market_sent_1d", "market_sent_7d", "sector_sent_1d", "sector_sent_7d",
    "ret_1d", "ret_5d", "ret_10d", "ret_20d", "ret_63d", "vol_10d", "vol_20d",
    "rsi_14", "ma_ratio_5_20", "ma_ratio_20_60", "bb_pos",
    "volume_ratio_5d", "volume_ratio_20d",
]
FEAT_MACRO = ["cbr_rate", "imoex_ret_20d", "imoex_vol_20d", "usdrub", "usdrub_ret_20d"]
FEAT_BASE_MACRO = FEAT_BASE + FEAT_MACRO
FEAT_M3 = FEAT_BASE + FEAT_MACRO + [
    "ticker_neg_7d", "ticker_pos_7d", "market_neg_7d", "market_pos_7d",
    "div_yield", "days_to_exdate", "div_season",
    "brent_ret_5d", "brent_ret_20d", "brent_vol_20d",
]

# все сентимент-признаки (для nosent-абляций — исключаются из обучения)
SENT_COLS_ALL = [
    "ticker_sent_1d", "ticker_sent_7d", "ticker_sent_14d", "ticker_sent_mom",
    "ticker_news_count_1d", "ticker_news_count_7d", "market_sent_1d", "market_sent_7d",
    "sector_sent_1d", "sector_sent_7d", "ticker_neg_7d", "ticker_pos_7d",
    "market_neg_7d", "market_pos_7d",
]
FEAT_M3_NOSENT = [c for c in FEAT_M3 if c not in SENT_COLS_ALL]   # 24

SENT_LAG_COLS = [
    "ticker_sent_1d","ticker_sent_7d","ticker_sent_14d","ticker_sent_mom",
    "ticker_news_count_1d","ticker_news_count_7d","market_sent_1d","market_sent_7d",
    "sector_sent_1d","sector_sent_7d","ticker_neg_7d","ticker_pos_7d",
    "market_neg_7d","market_pos_7d",
]

# ─── Общие рыночные ряды ──────────────────────────────────────────────────────

cbr_raw = pd.read_csv(CBR_CSV, parse_dates=["date"])
cbr_raw["daily_ret"] = (1 + cbr_raw["key_rate"] / 100) ** (1 / 365) - 1
cbr_rates    = cbr_raw.set_index("date")["daily_ret"].to_dict()
cbr_rate_map = cbr_raw.set_index("date")["key_rate"]


def cbr_daily_calendar(date_index):
    """Дневная доходность ЦБ с начислением за календарный разрыв между торговыми датами
    (проценты копятся и в выходные/праздники). Возвращает Series по date_index."""
    idx = pd.DatetimeIndex(sorted(pd.unique(date_index)))
    rates = cbr_rate_map.reindex(idx).ffill().bfill()
    gaps = idx.to_series().diff().dt.days.fillna(1).values
    return pd.Series((1 + rates.values / 100) ** (gaps / 365) - 1, index=idx)

con = sqlite3.connect(IMOEX_DB)
im  = pd.read_sql("SELECT time, close FROM imoex ORDER BY time", con, parse_dates=["time"])
# MCFTR - индекс МосБиржи полной доходности "брутто" (учитывает дивиденды).
# Второй бенчмарк рядом с ценовым IMOEX; грузится через index_history_to_sqlite.py.
mc  = pd.read_sql("SELECT time, close FROM mcftr ORDER BY time", con, parse_dates=["time"])
con.close()
im["date"] = im["time"].dt.normalize()
im = im.groupby("date")["close"].last().reset_index().sort_values("date")
mc["date"] = mc["time"].dt.normalize()
mc = mc.groupby("date")["close"].last().reset_index().sort_values("date")
im["imoex_ret_20d"] = im["close"].pct_change(20)
im["imoex_vol_20d"] = im["close"].pct_change().rolling(20).std() * np.sqrt(252)
imoex_macro = im.set_index("date")[["imoex_ret_20d", "imoex_vol_20d"]]
imoex_ret_map = imoex_macro["imoex_ret_20d"].to_dict()

usdrub_df = pd.read_csv(USDRUB_CSV, parse_dates=["date"]).set_index("date")["usdrub"].sort_index()
usdrub_ret20 = usdrub_df.pct_change(20)


def load_dataset(path):
    d = pl.read_parquet(path).to_pandas()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values(["ticker", "date"])
    if LAG_SENT:
        lag = [c for c in SENT_LAG_COLS if c in d.columns]
        d[lag] = d.groupby("ticker")[lag].shift(1)
    # макро
    d["cbr_rate"]      = cbr_rate_map.reindex(d["date"]).ffill().values
    d["imoex_ret_20d"] = imoex_macro["imoex_ret_20d"].reindex(d["date"]).ffill().values
    d["imoex_vol_20d"] = imoex_macro["imoex_vol_20d"].reindex(d["date"]).ffill().values
    d["usdrub"]         = usdrub_df.reindex(d["date"]).ffill().values
    d["usdrub_ret_20d"] = usdrub_ret20.reindex(d["date"]).ffill().values
    return d


print("Загрузка датасетов…")
df_vol   = load_dataset(DS_VOL)
df_brent = load_dataset(DS_BRENT)

if BASE_41:   # обучение и отбор — только на 41 бумаге
    df_vol   = df_vol[df_vol["ticker"].isin(UNI41_TICKERS)].reset_index(drop=True)
    df_brent = df_brent[df_brent["ticker"].isin(UNI41_TICKERS)].reset_index(drop=True)
    print(f"Обучающий набор ограничен до {df_vol['ticker'].nunique()} бумаг")

for d, feats in [(df_vol, FEAT_BASE_MACRO), (df_brent, FEAT_M3)]:
    d[feats] = d[feats].fillna(0)
    d["target"] = d["target"].fillna(0)

# рыночный сентимент по дням — общий для всех вселенных, полная история
daily_sent = df_vol.groupby("date")["market_sent_7d"].mean().sort_index()

# expanding-порог p20 (для M0) и предрасчёт rolling-порогов (для ML)
def build_thresholds():
    dts = daily_sent.index.tolist()
    exp_thr, roll_hard, roll_soft = {}, {}, {}
    hist = []
    from collections import deque
    win = deque()
    for dd in dts:
        exp_thr[dd] = np.percentile(hist, 20) if len(hist) >= MIN_HIST_DAYS else -np.inf
        win.append(daily_sent[dd])
        if len(win) > FILTER_WINDOW_DAYS:
            win.popleft()
        arr = np.array(win)
        roll_hard[dd] = np.percentile(arr, SENT_P_HARD)
        roll_soft[dd] = np.percentile(arr, SENT_P_SOFT)
        hist.append(daily_sent[dd])
    return exp_thr, roll_hard, roll_soft

EXP_THR, ROLL_HARD, ROLL_SOFT = build_thresholds()

# rolling-пороги по imoex_ret_20d (для технического go_cash в nosent-абляциях)
def build_imo_thresholds():
    from collections import deque
    hard, soft = {}, {}
    win = deque()
    for dd in daily_sent.index:
        win.append(imoex_ret_map.get(dd, 0.0))
        if len(win) > FILTER_WINDOW_DAYS:
            win.popleft()
        arr = np.array(win)
        hard[dd] = np.percentile(arr, SENT_P_HARD)
        soft[dd] = np.percentile(arr, SENT_P_SOFT)
    return hard, soft

IMO_HARD, IMO_SOFT = build_imo_thresholds()

# ─── Дивиденды (для M3): коррекция сплит-артефакта ────────────────────────────
# Цены в moex_1m.db приведены к дроблениям, а value дивидендов — нет.
# Дробления акций: тикер -> (дата, множитель).
# Все выплаты ДО даты дробления делим на множитель (приводим к той же базе, что цены).
SPLITS = {"GMKN":  (pd.Timestamp("2024-04-04"), 100),   # Норникель 100:1
          "TRNFP": (pd.Timestamp("2024-02-19"), 100),   # Транснефть 100:1
          "PLZL":  (pd.Timestamp("2025-03-25"), 10)}    # Полюс 10:1
divs_raw = pd.read_csv(DIVS_CSV, parse_dates=["registryclosedate"])
divs_raw = divs_raw[divs_raw["currencyid"] == "RUB"].copy()

divs_adj, n_split = [], 0
for _, row in divs_raw.iterrows():
    ticker, exdate, value = row["ticker"], row["registryclosedate"], row["value"]
    sub = df_brent[(df_brent["ticker"] == ticker) & (df_brent["date"] <= exdate)]
    if sub.empty:
        continue
    close = float(sub["close"].iloc[-1]); tday = sub["date"].iloc[-1]
    if close <= 0:
        continue
    if ticker in SPLITS and exdate < SPLITS[ticker][0]:
        value /= SPLITS[ticker][1]; n_split += 1
    divs_adj.append({"ticker": ticker, "exdate": exdate, "tday": tday, "value": value, "close": close})
divs_adj = pd.DataFrame(divs_adj)
print(f"Коррекция сплит-дивидендов (по офиц. датам): {n_split} выплат")

# доход в дату отсечки = скорр.value / close
div_map = {}
for _, r in divs_adj.iterrows():
    div_map.setdefault(r["tday"], {})[r["ticker"]] = r["value"] / r["close"]

# Расчёт признака div_yield = сумма скорр. дивидендов за 12 мес / close
adj_arr = {t: (g.sort_values("exdate")["exdate"].values.astype("datetime64[ns]"),
               g.sort_values("exdate")["value"].values) for t, g in divs_adj.groupby("ticker")}
_dy = np.zeros(len(df_brent))
_tk = df_brent["ticker"].values; _dt = df_brent["date"].values.astype("datetime64[ns]"); _cl = df_brent["close"].values
for i in range(len(df_brent)):
    a = adj_arr.get(_tk[i])
    if a is None or _cl[i] <= 0:
        continue
    lo = _dt[i] - np.timedelta64(365, "D")
    _dy[i] = a[1][(a[0] > lo) & (a[0] <= _dt[i])].sum() / _cl[i]
df_brent["div_yield"] = _dy

# IMOEX OOS для бенчмарка (окно до COMMON_END, как у стратегий, а не до TEST_END)
im_oos = im[(im["date"] >= pd.Timestamp(TEST_START)) & (im["date"] <= pd.Timestamp(COMMON_END_STR))].copy()
im_oos["ret"] = im_oos["close"].pct_change().fillna(0)
imoex_eq = (1 + im_oos.set_index("date")["ret"]).cumprod()

# MCFTR OOS - тот же расчёт для индекса полной доходности
mc_oos = mc[(mc["date"] >= pd.Timestamp(TEST_START)) & (mc["date"] <= pd.Timestamp(COMMON_END_STR))].copy()
mc_oos["ret"] = mc_oos["close"].pct_change().fillna(0)
mcftr_eq = (1 + mc_oos.set_index("date")["ret"]).cumprod()

# ─── Обучение (универсально, с кешем) ─────────────────────────────────────────

def train_predictions(df, feat_cols, freq, use_decay, cache_name):
    cache = os.path.join(CACHE_DIR, cache_name)
    if os.path.exists(cache):
        p = pd.read_parquet(cache); p["date"] = pd.to_datetime(p["date"]); return p
    # Начало интервалов переобучения отсчитывается от начала тестовой выборки.
    step = {"QS": pd.DateOffset(months=3), "W": "7D"}.get(freq, freq)
    test_periods = pd.date_range(start=TEST_START, end=TEST_END, freq=step)
    preds = []
    for i, ts in enumerate(test_periods):
        if freq == "W":
            te = ts + pd.Timedelta(days=6)
        elif freq == "QS":
            te = ts + pd.DateOffset(months=3) - pd.Timedelta(days=1)
        else:
            te = ts + pd.offsets.MonthEnd()
        train_end = ts - pd.Timedelta(days=1)
        train = df[df["date"] <= train_end]
        test  = df[(df["date"] >= ts) & (df["date"] <= te)]
        tds = sorted(df[df["date"] < ts]["date"].unique())
        leak = tds[-5] if len(tds) >= 5 else pd.Timestamp("2000-01-01")
        tf = train[(train["target_5d"].notna()) & (train["date"] < leak)]
        if len(tf) < 1000 or len(test) == 0:
            continue
        X, y = tf[feat_cols], tf["target_5d"]
        if use_decay:
            de = (tf["date"] - tf["date"].min()).dt.days.values
            w = np.exp(de * np.log(2) / DECAY_HALFLIFE)
        else:
            w = np.ones(len(tf))
        vc = int(len(X) * 0.9)
        dtr = lgb.Dataset(X.iloc[:vc], label=y.iloc[:vc], weight=w[:vc])
        dva = lgb.Dataset(X.iloc[vc:], label=y.iloc[vc:], reference=dtr)
        model = lgb.train(LGB_PARAMS, dtr, num_boost_round=500, valid_sets=[dva],
                          valid_names=["val"],
                          callbacks=[lgb.early_stopping(50, verbose=False),
                                     lgb.log_evaluation(9999)])
        t = test[["date", "ticker", "target"]].copy()
        t["lgb_pred"] = model.predict(test[feat_cols])
        preds.append(t)
    p = pd.concat(preds, ignore_index=True)
    p["date"] = pd.to_datetime(p["date"])
    p.to_parquet(cache, index=False)
    return p

# ─── Бэктест ──────────────────────────────────────────────────────────────────

def softmax_w(scores, temp=SOFTMAX_TEMP):
    s = np.array(scores, float) / temp; s -= s.max(); e = np.exp(s); return e / e.sum()

def dyn_topn(scores):
    a = np.array(scores); sp = a.max() - np.median(a)
    return TOP_N_MIN if sp >= SPREAD_HIGH else (TOP_N_MAX if sp <= SPREAD_LOW else TOP_N_DEFAULT)

def cbr_scale(rate, mode):
    if mode == "2level":
        return 0.25 if rate > 20 else (0.5 if rate > 18 else 1.0)
    if mode == "1level":
        return 0.5 if rate > 18 else 1.0
    return 1.0

def calc_metrics(rets, label):
    eq = (1 + rets).cumprod()
    ar = eq.iloc[-1] ** (252 / len(rets)) - 1
    av = rets.std() * np.sqrt(252)
    return {"label": label, "total": eq.iloc[-1]-1, "annual": ar,
            "vol": av, "sharpe": ar/av if av > 0 else 0,
            "max_dd": (eq/eq.cummax()-1).min()}

YEARS = [2021, 2022, 2023, 2024, 2025]   # неполные годы отсекаются порогом дней ниже

def yearly_metrics(rets):
    out = {}
    for y in YEARS:
        sub = rets[rets.index.year == y]
        if len(sub) < 40:   # отсекаем неполные годы (напр. январь-2025 у кластеров)
            continue
        eq = (1 + sub).cumprod()
        sd = sub.std()
        out[y] = {"return": eq.iloc[-1] - 1,
                  "sharpe": sub.mean() / sd * np.sqrt(252) if sd > 0 else 0.0,
                  "max_dd": (eq / eq.cummax() - 1).min()}
    return out

m_imoex = calc_metrics(im_oos["ret"], "IMOEX")
m_mcftr = calc_metrics(mc_oos["ret"], "MCFTR (полн. доходность)")
cbr_period_dates = [d for d in daily_sent.index if pd.Timestamp(TEST_START) <= d <= pd.Timestamp(TEST_END)]


def backtest(scored, cfg, universe, out_dir, label):
    """scored: DataFrame [date,ticker,target,score]. cfg — конфиг модели.
    Всегда считает равновзвешенную версию; для ML-моделей — ещё и softmax."""
    uni = set(universe) if universe is not None else None
    dates = [d for d in sorted(scored["date"].unique()) if COMMON_START <= d <= COMMON_END]
    is_ml = cfg["kind"] == "ml"
    rows_eq, rows_sm = [], []
    prev_eq, prev_sm = set(), {}
    cbr_day = cbr_daily_calendar(dates) if CBR_CAL else None

    for date in dates:
        cur_rate  = cbr_rate_map.get(date, cbr_rate_map.iloc[-1])
        cbr_daily = cbr_day[date] if CBR_CAL else cbr_rates.get(date, 0.0)
        ms = daily_sent.get(date, 0.0)
        imr = imoex_ret_map.get(date, 0.0)

        # go_cash
        mode = cfg["gocash"]
        if mode == "off":
            gc = False
        elif mode == "expanding_p20":
            gc = ms < EXP_THR.get(date, -np.inf)
        elif mode == "roll_p20":
            gc = ms < ROLL_SOFT.get(date, -np.inf)
        elif mode == "tech_hardsoft":  # без сентимента — по imoex_ret_20d
            gc = (imr < IMO_HARD.get(date, -np.inf)) or \
                 (imr < IMO_SOFT.get(date, -np.inf) and imr < 0)
        else:  # roll_hardsoft (сентимент)
            gc = (ms < ROLL_HARD.get(date, -np.inf)) or \
                 (ms < ROLL_SOFT.get(date, -np.inf) and imr < 0)

        if gc:
            cash_ret = 0.0 if cfg.get("cash_dest", "cbr") == "zero" else cbr_daily
            rows_eq.append({"date": date, "ret": cash_ret, "in_market": False})
            rows_sm.append({"date": date, "ret": cash_ret, "in_market": False})
            continue

        day = scored[scored["date"] == date]
        if uni is not None:
            day = day[day["ticker"].isin(uni)]
        if len(day) == 0:
            rows_eq.append({"date": date, "ret": cbr_daily, "in_market": False})
            rows_sm.append({"date": date, "ret": cbr_daily, "in_market": False})
            continue

        scores = day["score"].values
        n = dyn_topn(scores) if cfg["topn"] == "dynamic" else cfg["topn"]
        top = day.sort_values("score", ascending=False).head(n)

        ps = cbr_scale(cur_rate, cfg["cbr"]); cash = 1.0 - ps
        todays_divs = div_map.get(date, {}) if cfg["dividends"] else {}

        # равновзвешенный
        cur_eq = set(top["ticker"])
        to_eq = len(cur_eq.symmetric_difference(prev_eq)) / max(len(cur_eq), 1)
        er = top["target"].mean() - to_eq * COMMISSION
        er += sum((1/len(cur_eq)) * dy for t, dy in todays_divs.items() if t in cur_eq)
        rows_eq.append({"date": date, "ret": er * ps + cbr_daily * cash, "in_market": True})
        prev_eq = cur_eq

        # softmax по уверенности (только ML)
        if is_ml:
            w = softmax_w(top["score"].values)
            cur_w = dict(zip(top["ticker"], w))
            allt = set(cur_w) | set(prev_sm)
            # оборот = обе ноги (продажа+покупка) = Σ|Δw|, как у равновзвеса (symdiff/n);
            # комиссия 0,03% берётся с каждой сделки, поэтому без деления на 2
            to_w = sum(abs(cur_w.get(t, 0.0) - prev_sm.get(t, 0.0)) for t in allt)
            pr = (top["target"].values * w).sum() - to_w * COMMISSION
            pr += sum(cur_w.get(t, 0.0) * dy for t, dy in todays_divs.items())
            rows_sm.append({"date": date, "ret": pr * ps + cbr_daily * cash, "in_market": True})
            prev_sm = cur_w

    deq = pd.DataFrame(rows_eq).set_index("date")
    deq["equity"] = (1 + deq["ret"]).cumprod()
    m_eq = calc_metrics(deq["ret"], f"{label} равновзв.")
    cash_days = int((~deq["in_market"]).sum())
    cash_pct  = 100 * cash_days / len(deq)

    m_sm, dsm = None, None
    if is_ml:
        dsm = pd.DataFrame(rows_sm).set_index("date")
        dsm["equity"] = (1 + dsm["ret"]).cumprod()
        m_sm = calc_metrics(dsm["ret"], f"{label} softmax")

    cbr_s = (cbr_day.reindex(deq.index) if CBR_CAL
             else pd.Series([cbr_rates.get(d, 0.) for d in deq.index], index=deq.index))
    m_cbr = calc_metrics(cbr_s, "ЦБ")

    os.makedirs(out_dir, exist_ok=True)
    # индекс: даты стратегии + собственные торговые дни IMOEX в окне [COMMON_START, COMMON_END],
    # чтобы бенчмарк IMOEX мерился до своей последней даты (напр. 30.12), а не обрезался
    # последним торговым днём акций (29.12). Стратегии и ЦБ на этих доп-датах = NaN → отбрасываются в make_excel.
    bench_im = imoex_eq[(imoex_eq.index >= COMMON_START) & (imoex_eq.index <= COMMON_END)]
    full_idx = deq.index.union(bench_im.index)
    eq_out = pd.DataFrame({"date": full_idx,
                           "equal_weight": deq["equity"].reindex(full_idx).values,
                           "cbr": (1 + cbr_s).cumprod().reindex(full_idx).values,
                           "imoex": imoex_eq.reindex(full_idx).values,
                           # NaN в даты, которых нет в истории индекса (у MCFTR это 2022-03-24 -
                           # возобновление торгов после паузы, первая котировка только 25-го),
                           # оставляем как есть - так же ведёт себя imoex. make_excel считает
                           # метрики через dropna(), то есть по родному календарю индекса.
                           "mcftr": mcftr_eq.reindex(full_idx).values})
    if dsm is not None:
        eq_out["softmax_weight"] = dsm["equity"].reindex(full_idx).values
    eq_out.to_csv(os.path.join(out_dir, "equity_curve.csv"), index=False)

    with open(os.path.join(out_dir, "backtest_report.txt"), "w", encoding="utf-8") as f:
        f.write(f"{label}\n" + "=" * 60 + "\n")
        f.write(f"Период: {TEST_START} … {TEST_END}\n")
        f.write(f"Вселенная: {len(uni) if uni else '50'} бумаг\n")
        if uni: f.write("  " + ", ".join(sorted(uni)) + "\n")
        f.write(f"Дней в кэше: {cash_days} ({cash_pct:.1f}%)\n\n")
        for m in ([m_sm] if m_sm else []) + [m_eq, m_cbr, m_imoex, m_mcftr]:
            f.write(f"[{m['label']}]\n")
            f.write(f"  Итого: {m['total']:.1%} | CAGR: {m['annual']:.1%} | "
                    f"Vol: {m['vol']:.1%} | CAGR/σ: {m['sharpe']:.3f} | DD: {m['max_dd']:.1%}\n\n")
        prim = dsm if dsm is not None else deq
        f.write(f"Годовая разбивка ({'softmax' if dsm is not None else 'равновзв.'}):\n")
        for y in range(2022, 2026):
            s = prim["equity"]; yr = s[s.index.year == y]
            if len(yr) >= 2: f.write(f"  {y}: {yr.iloc[-1]/yr.iloc[0]-1:+.1%}\n")
    return {"equal": m_eq, "softmax": m_sm, "cash_pct": cash_pct,
            "equal_yearly": yearly_metrics(deq["ret"]),
            "softmax_yearly": yearly_metrics(dsm["ret"]) if dsm is not None else None}


# ─── Конфиги моделей ──────────────────────────────────────────────────────────

# Модели статьи: M0 / M1 / M2 / M3.
#   M1 = базовый ML (23 признака), равновзвес, top-5
#   M2 = тот же базовый ML, но softmax-веса  (M1 и M2 — одна модель, разные веса)
#   M3 = полная (38 признаков), softmax + равновзвес для сравнения
# Конфиги задаются ниже прямо в прогоне.

# ─── Вселенные ────────────────────────────────────────────────────────────────

clusters = json.load(open(CLUSTERS_JSON, encoding="utf-8"))
data_tickers = set(df_vol["ticker"].unique())
uni_A = sorted({t for g in clusters["A"].values() for t in g})
uni_B = sorted({t for g in clusters["B"].values() for t in g})

if P21:   # режим «41 акция на 2021-2025»: только 41, отдельная папка
    UNIVERSES = [("_41_компания_2021", "41 компания", UNI41_TICKERS)]
else:
    UNIVERSES = [("_41_компания", "41 компания", UNI41_TICKERS),
                 ("_вся_A", "вся A", uni_A),
                 ("_вся_B", "вся B", uni_B)]
    for sol in ("A", "B"):
        for grp, ts in clusters[sol].items():
            UNIVERSES.append((os.path.join(f"Кластеризация {sol}", grp), f"{sol}/{grp}", ts))

# ─── Обучение (universal, с кешем) ────────────────────────────────────────────
# Базовый ML (23 признака) → M1 (равновзвес) и M2 (softmax) при 3 переобучениях.
# Прогнозы M3 сохраняются отдельно для каждой частоты переобучения.

print("Обучение моделей…")
BASE_RETRAIN = [("недельн.", "W"), ("месячн.", "MS"), ("квартальн.", "QS")]
CACHE_BASE = {"W": "pred_M1_M2_weekly.parquet", "MS": "pred_M1_M2_monthly.parquet",
              "QS": "pred_M1_M2_quarterly.parquet"}

base_scored = {}
for rname, freq in BASE_RETRAIN:
    p = train_predictions(df_vol, FEAT_BASE, freq, False, CACHE_BASE[freq])
    base_scored[rname] = p.rename(columns={"lgb_pred": "score"})
    print(f"  базовый ML {rname}: {len(base_scored[rname]):,}")

# M3 обучаем на всех трёх частотах переобучения (месячный — pred_M3.parquet)
M3_CACHE = {"недельн.": "pred_M3_weekly.parquet", "месячн.": "pred_M3.parquet",
            "квартальн.": "pred_M3_quarterly.parquet"}
m3_scored_by = {}
for rname, freq in BASE_RETRAIN:
    p = train_predictions(df_brent, FEAT_M3, freq, True, M3_CACHE[rname])
    m3_scored_by[rname] = p.rename(columns={"lgb_pred": "score"})
m0_scored = df_vol[(df_vol["date"] >= TEST_START) & (df_vol["date"] <= TEST_END)][
    ["date", "ticker", "target", "ticker_sent_7d"]].rename(columns={"ticker_sent_7d": "score"})

# Общее окно оценки — фиксированное [TEST_START, TEST_END]. Все модели считаются на
# одном диапазоне (частоты переобучения строго сопоставимы). Недельные/квартальные
# фолды генерируются от TEST_START, поэтому все покрывают период целиком.
COMMON_START = pd.Timestamp(TEST_START)
COMMON_END   = pd.Timestamp(COMMON_END_STR)
print(f"Общее окно оценки: {COMMON_START.date()} → {COMMON_END.date()}")

CFG_M0   = {"kind": "rule", "gocash": "expanding_p20", "cbr": None, "dividends": False, "topn": 10}
CFG_BASE = {"kind": "ml", "gocash": "roll_p20", "cbr": None, "dividends": False, "topn": 5}
CFG_M3   = {"kind": "ml", "gocash": "roll_hardsoft", "cbr": "2level", "dividends": True, "topn": "dynamic"}

# ─── Прогон сравнения моделей M0 / M1 / M2 / M3 ─────────────────────────────────────────
print("\nБэктест сравнения моделей…")
results = {}   # (uname, модель, переобучение, взвешивание) -> metrics
rows_all = []
rows_year = []

def rec(uname, model, retr, wname, mm, cash_pct, yearly=None):
    results[(uname, model, retr, wname)] = mm
    rows_all.append({"вселенная": uname, "модель": model, "переобучение": retr,
                     "взвешивание": wname, "sharpe": round(mm["sharpe"], 3),
                     "cagr": round(mm["annual"], 4), "итого": round(mm["total"], 4),
                     "vol": round(mm["vol"], 4), "max_dd": round(mm["max_dd"], 4),
                     "кэш_pct": round(cash_pct, 1)})
    if yearly:
        for y, ym in yearly.items():
            rows_year.append({"вселенная": uname, "модель": model, "переобучение": retr,
                              "взвешивание": wname, "год": y,
                              "доходность": round(ym["return"], 4),
                              "sharpe": round(ym["sharpe"], 3),
                              "max_dd": round(ym["max_dd"], 4)})

for folder, uname, tickers in UNIVERSES:
    uni = None if tickers is None else [t for t in tickers if t in data_tickers]

    r = backtest(m0_scored, CFG_M0, uni, os.path.join(BASE_DIR, folder, "M0"), f"{uname} — M0")
    rec(uname, "M0", "-", "равновзвес", r["equal"], r["cash_pct"], r["equal_yearly"])

    # M1 (равновзвес) + M2 (softmax) — базовый ML при каждом переобучении
    for rname, freq in BASE_RETRAIN:
        r = backtest(base_scored[rname], CFG_BASE, uni,
                     os.path.join(BASE_DIR, folder, f"M1-M2 {rname}"), f"{uname} — M1/M2 {rname}")
        rec(uname, "M1", rname, "равновзвес", r["equal"], r["cash_pct"], r["equal_yearly"])
        rec(uname, "M2", rname, "softmax", r["softmax"], r["cash_pct"], r["softmax_yearly"])

    # M3 (softmax) на трёх частотах переобучения
    for rname, freq in BASE_RETRAIN:
        outn = "M3" if rname == "месячн." else f"M3 {rname}"
        r = backtest(m3_scored_by[rname], CFG_M3, uni,
                     os.path.join(BASE_DIR, folder, outn), f"{uname} — M3 {rname}")
        rec(uname, "M3", rname, "softmax", r["softmax"], r["cash_pct"], r["softmax_yearly"])
    print(f"  {uname}: готово")

pd.DataFrame(rows_all).to_csv(os.path.join(BASE_DIR, f"SUMMARY_all{OUT_SUFFIX}.csv"),
                              index=False, encoding="utf-8-sig")
pd.DataFrame(rows_year).to_csv(os.path.join(BASE_DIR, f"SUMMARY_yearly{OUT_SUFFIX}.csv"),
                               index=False, encoding="utf-8-sig")

# ─── Абляции M3 — все варианты × три переобучения ─────────────────────────────
print("\nОбучение nosent-M3 (три частоты)…")
M3_NOSENT_CACHE = {"недельн.": "pred_M3_nosent_weekly.parquet",
                   "месячн.":  "pred_M3_nosent.parquet",
                   "квартальн.": "pred_M3_nosent_quarterly.parquet"}
m3_nosent_by = {}
for rname, freq in BASE_RETRAIN:
    m3_nosent_by[rname] = train_predictions(df_brent, FEAT_M3_NOSENT, freq, True,
                          M3_NOSENT_CACHE[rname]).rename(columns={"lgb_pred": "score"})

# (вариант, модель sent|nosent, gocash, cash_dest)
ABLATION_DEFS = [
    ("full",            "sent",   "roll_hardsoft", "cbr"),
    ("cashonly",        "sent",   "roll_hardsoft", "zero"),
    ("nogocash",        "sent",   "off",           "cbr"),
    ("nosent",          "nosent", "tech_hardsoft", "cbr"),
    ("nosent_nogocash", "nosent", "off",           "cbr"),
]

print("Бэктест абляций M3 (× частоты)…")
rows_ab, rows_ab_year = [], []
for folder, uname, tickers in UNIVERSES:
    uni = None if tickers is None else [t for t in tickers if t in data_tickers]
    for rname, freq in BASE_RETRAIN:
        for name, mkey, gocash, cash_dest in ABLATION_DEFS:
            scored = m3_scored_by[rname] if mkey == "sent" else m3_nosent_by[rname]
            cfg = {"kind": "ml", "gocash": gocash, "cash_dest": cash_dest,
                   "topn": "dynamic", "cbr": "2level", "dividends": True}
            outn = f"M3_{name}" if rname == "месячн." else f"M3_{name} {rname}"
            r = backtest(scored, cfg, uni, os.path.join(BASE_DIR, folder, outn),
                         f"{uname} — M3 {name} {rname}")
            for wname, mm in [("равновзвес", r["equal"]), ("softmax", r["softmax"])]:
                if mm is None:
                    continue
                rows_ab.append({"вселенная": uname, "уровень": "M3", "вариант": name,
                                "переобучение": rname, "взвешивание": wname,
                                "sharpe": round(mm["sharpe"], 3), "cagr": round(mm["annual"], 4),
                                "итого": round(mm["total"], 4), "max_dd": round(mm["max_dd"], 4),
                                "кэш_pct": round(r["cash_pct"], 1)})
            if rname == "месячн.":   # Годовая разбивка для ежемесячного переобучения
                for y, ym in (r["softmax_yearly"] or {}).items():
                    rows_ab_year.append({"вселенная": uname, "вариант": name, "год": y,
                                         "доходность": round(ym["return"], 4),
                                         "sharpe": round(ym["sharpe"], 3),
                                         "max_dd": round(ym["max_dd"], 4)})
    print(f"  {uname}: абляции готовы")
pd.DataFrame(rows_ab).to_csv(os.path.join(BASE_DIR, f"SUMMARY_ablation{OUT_SUFFIX}.csv"),
                             index=False, encoding="utf-8-sig")
pd.DataFrame(rows_ab_year).to_csv(os.path.join(BASE_DIR, f"SUMMARY_ablation_yearly{OUT_SUFFIX}.csv"),
                                  index=False, encoding="utf-8-sig")

# ─── Матрица Sharpe / CAGR (txt) ──────────────────────────────────────────────
MATRIX_COLS = [("M0", "-", "равновзвес", "M0"),
               ("M1", "недельн.", "равновзвес", "M1 нед"),
               ("M1", "месячн.", "равновзвес", "M1 мес"),
               ("M1", "квартальн.", "равновзвес", "M1 кв"),
               ("M2", "недельн.", "softmax", "M2 нед"),
               ("M2", "месячн.", "softmax", "M2 мес"),
               ("M2", "квартальн.", "softmax", "M2 кв"),
               ("M3", "недельн.", "softmax", "M3 нед"),
               ("M3", "месячн.", "softmax", "M3 мес"),
               ("M3", "квартальн.", "softmax", "M3 кв")]
uni_names = [u[1] for u in UNIVERSES]

def write_matrix(path, metric, title, fmt):
    width = 20 + 8 * len(MATRIX_COLS)
    with open(path, "w", encoding="utf-8") as f:
        f.write(title + "\n" + "=" * width + "\n")
        f.write(f"Период {TEST_START} … {TEST_END} | IMOEX CAGR/σ {m_imoex['sharpe']:.2f} | "
                f"MCFTR (полн. дох.) CAGR/σ {m_mcftr['sharpe']:.2f}\n")
        f.write("M1 = базовый ML равновзвес | M2 = тот же softmax | M3 = полная (softmax)\n\n")
        f.write(f"{'вселенная':<20}" + "".join(f"{d:>8}" for *_, d in MATRIX_COLS) + "\n")
        f.write("-" * width + "\n")
        for un in uni_names:
            row = f"{un:<20}"
            for model, retr, w, _ in MATRIX_COLS:
                row += f"{results[(un, model, retr, w)][metric]:>8{fmt}}"
            f.write(row + "\n")

write_matrix(os.path.join(BASE_DIR, f"SUMMARY_sharpe{OUT_SUFFIX}.txt"), "sharpe",
             "МАТРИЦА CAGR/σ: вселенные × модели (M0/M1/M2/M3)", ".2f")
write_matrix(os.path.join(BASE_DIR, f"SUMMARY_cagr{OUT_SUFFIX}.txt"), "annual",
             "МАТРИЦА CAGR: вселенные × модели (M0/M1/M2/M3)", ".1%")

print("\nМАТРИЦА CAGR/σ:")
print(open(os.path.join(BASE_DIR, f"SUMMARY_sharpe{OUT_SUFFIX}.txt"), encoding="utf-8").read())
print(f"Модели    → SUMMARY_all.csv ({len(rows_all)} строк)")
print(f"Абляции M3 → SUMMARY_ablation.csv ({len(rows_ab)} строк)")
print("Готово.")
