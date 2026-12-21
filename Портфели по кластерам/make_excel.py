"""Сводные таблицы для 41 бумаги и семи групп.

Доходность/риск равна CAGR, делённому на годовую волатильность.
Коэффициент Шарпа рассчитан по дневным доходностям сверх ставки ЦБ.
"""

import os
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.utils import get_column_letter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "Результаты")
os.makedirs(OUT_DIR, exist_ok=True)
XLSX = os.path.join(OUT_DIR, "Портфели_результаты.xlsx")

# ─── стили ────────────────────────────────────────────────────────────────────
HEAD_FILL = PatternFill("solid", fgColor="1F4E78"); HEAD_FONT = Font(bold=True, color="FFFFFF")
SEC_FILL  = PatternFill("solid", fgColor="2E75B6"); SEC_FONT  = Font(bold=True, color="FFFFFF", size=11)
IDX_FILL  = PatternFill("solid", fgColor="D9E1F2")
BEST_FILL = PatternFill("solid", fgColor="FFF2CC")   # подсветка лучшей по доходности частоты в группе
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
CEN = Alignment(horizontal="center")

# ─── данные ───────────────────────────────────────────────────────────────────
d2  = pd.read_csv(os.path.join(BASE_DIR, "SUMMARY_all.csv"))            # Часть 2: кластеры 2022-25
ab2 = pd.read_csv(os.path.join(BASE_DIR, "SUMMARY_ablation.csv"))
d1  = pd.read_csv(os.path.join(BASE_DIR, "SUMMARY_all_2021.csv"))       # Часть 1: 41 акция 2021-25
ab1 = pd.read_csv(os.path.join(BASE_DIR, "SUMMARY_ablation_2021.csv"))
aby1 = pd.read_csv(os.path.join(BASE_DIR, "SUMMARY_ablation_yearly_2021.csv"))

VAR_ORDER = ["full", "cashonly", "nogocash", "nosent_nogocash"]
VAR_DISP = {"full": "полная", "cashonly": "кэш 0%", "nogocash": "без go_cash",
            "nosent_nogocash": "без сент."}
METR = [("итого", "За период", "0.0%"), ("cagr", "CAGR", "0.0%"),
        ("sharpe", "Доходность/риск", "0.000"), ("sharpe_rf", "Sharpe", "0.000"),
        ("max_dd", "Max DD", "0.0%"), ("кэш_pct", "Кэш %", "0.0%")]
NCOL = len(METR) + 1          # столбец меток + метрики
SHARPE_RF_HI = 1.2            # верх цветовой шкалы для Sharpe (с вычетом ставки значения ниже)
NOTE = ("Доходность/риск = CAGR / σ (без вычета безрисковой ставки). "
        "Sharpe = среднее(r − r_ЦБ) / σ(r − r_ЦБ) · √252, r_ЦБ — дневная доходность по ключевой ставке ЦБ.")

def get(df, uni, model, retr, w, metric):
    x = df[(df["вселенная"] == uni) & (df["модель"] == model) &
           (df["переобучение"] == retr) & (df["взвешивание"] == w)]
    return float(x[metric].iloc[0]) if len(x) else None

def metrics_from_equity(eq):
    eq = pd.Series(eq).dropna().reset_index(drop=True)
    rets = eq.pct_change(); rets.iloc[0] = eq.iloc[0] - 1
    n = len(rets); ar = eq.iloc[-1] ** (252 / n) - 1; av = rets.std() * np.sqrt(252)
    return {"итого": eq.iloc[-1] - 1, "cagr": ar,
            "sharpe": ar / av if av > 0 else None, "max_dd": (eq / eq.cummax() - 1).min()}

def daily_rets(eq):
    """Дневные доходности из кривой капитала (первый день восстанавливается как eq[0] − 1)."""
    eq = pd.Series(eq).reset_index(drop=True)
    r = eq.pct_change(); r.iloc[0] = eq.iloc[0] - 1
    return r

def sharpe_excess(r, rf):
    """Классический Sharpe: среднее(r − rf) / σ(r − rf) · √252."""
    ex = (pd.Series(r).reset_index(drop=True) - pd.Series(rf).reset_index(drop=True)).dropna()
    sd = ex.std()
    return ex.mean() / sd * np.sqrt(252) if sd > 0 else None

def bench(folder):
    """Бенчмарки: ценовой IMOEX, под ним MCFTR (полная доходность, с дивидендами), затем ЦБ."""
    e = pd.read_csv(os.path.join(BASE_DIR, folder, "M3", "equity_curve.csv"))
    cbr_ff = e["cbr"].ffill().bfill()   # у индексов есть собственные даты, где кривая ЦБ = NaN

    def with_rf(col):
        mask = e[col].notna()
        m = metrics_from_equity(e[col])
        m["sharpe_rf"] = sharpe_excess(daily_rets(e.loc[mask, col]), daily_rets(cbr_ff[mask]))
        return m

    b = {"IMOEX (ценовой)": with_rf("imoex"),
         "MCFTR (полн. дох.)": with_rf("mcftr"),
         "ЦБ (депозит)": metrics_from_equity(e["cbr"])}
    b["ЦБ (депозит)"]["sharpe"] = None
    b["ЦБ (депозит)"]["sharpe_rf"] = None   # избыточная доходность ставки над самой собой = 0
    return b

# ─── Sharpe с вычетом ставки ЦБ для каждой строки SUMMARY ─────────────────────
def uni_dir(uni, period):
    if uni == "41 компания":
        return "_41_компания_2021" if period == "2021" else "_41_компания"
    if uni.startswith("вся "):
        return f"_вся_{uni.split()[-1]}"
    sol, grp = uni.split("/")
    return os.path.join(f"Кластеризация {sol}", grp)

def ladder_curve(model, retr):
    """Папка и столбец equity_curve.csv для строки сравнения моделей M0/M1/M2/M3."""
    if model == "M0":
        return "M0", "equal_weight"
    if model in ("M1", "M2"):
        return f"M1-M2 {retr}", ("equal_weight" if model == "M1" else "softmax_weight")
    return ("M3" if retr == "месячн." else f"M3 {retr}"), "softmax_weight"

def ablation_curve(var, retr, w):
    """Папка и столбец equity_curve.csv для строки абляций M3."""
    folder = f"M3_{var}" if retr == "месячн." else f"M3_{var} {retr}"
    return folder, ("softmax_weight" if w == "softmax" else "equal_weight")

_curves = {}
def add_sharpe_rf(df, period, kind):
    """Добавляет столбец sharpe_rf; заодно сверяет CAGR/σ по кривой с тем, что в SUMMARY."""
    out, n_bad = [], 0
    for rec in df.to_dict("records"):
        if kind == "ladder":
            folder, col = ladder_curve(rec["модель"], rec["переобучение"])
        else:
            folder, col = ablation_curve(rec["вариант"], rec["переобучение"], rec["взвешивание"])
        path = os.path.join(BASE_DIR, uni_dir(rec["вселенная"], period), folder, "equity_curve.csv")
        if path not in _curves:
            _curves[path] = pd.read_csv(path)
        e = _curves[path]
        e = e[e[col].notna()]
        if abs(metrics_from_equity(e[col])["sharpe"] - rec["sharpe"]) > 0.002:
            n_bad += 1
        out.append(round(sharpe_excess(daily_rets(e[col]), daily_rets(e["cbr"])), 3))
    df["sharpe_rf"] = out
    if n_bad:
        print(f"  ! {n_bad} строк: CAGR/σ по кривой не совпал с SUMMARY ({period}, {kind})")
    return df

d1  = add_sharpe_rf(d1, "2021", "ladder")
d2  = add_sharpe_rf(d2, "2022", "ladder")
ab1 = add_sharpe_rf(ab1, "2021", "ablation")
ab2 = add_sharpe_rf(ab2, "2022", "ablation")

# ─── помощники записи ─────────────────────────────────────────────────────────
def title(ws, text):
    ws.cell(1, 1, text).font = Font(bold=True, size=13)

def section(ws, r, text, ncols=NCOL):
    for c in range(1, ncols + 1):
        ws.cell(r, c).fill = SEC_FILL
    ws.cell(r, 1, text).font = SEC_FONT
    return r + 1

def metric_header(ws, r):
    ws.cell(r, 1, "Портфель").fill = HEAD_FILL; ws.cell(r, 1).font = HEAD_FONT
    for j, (_, disp, _) in enumerate(METR, start=2):
        c = ws.cell(r, j, disp); c.fill = HEAD_FILL; c.font = HEAD_FONT; c.alignment = CEN
    return r + 1

def metric_row(ws, r, label, vals, kashpct=None, fill=None, bold=False):
    ic = ws.cell(r, 1, label); ic.fill = fill or IDX_FILL
    if bold: ic.font = Font(bold=True)
    for j, (mk, _, fmt) in enumerate(METR, start=2):
        v = (None if kashpct is None else kashpct / 100.0) if mk == "кэш_pct" else vals.get(mk)
        cc = ws.cell(r, j, v); cc.number_format = fmt; cc.border = BORDER; cc.alignment = CEN
        if fill: cc.fill = fill
    return r + 1

def sharpe_scale(ws, c1, r1, r2, lo=0.0, hi=2.2):
    ws.conditional_formatting.add(f"{c1}{r1}:{c1}{r2}", ColorScaleRule(
        start_type="num", start_value=lo, start_color="F8696B",
        mid_type="num", mid_value=(lo + hi) / 2, mid_color="FFEB84",
        end_type="num", end_value=hi, end_color="63BE7B"))

def evolution_table(ws, r, df, uni, B):
    """Таблица эволюции M0→M1→M2→M3 (× частоты) + бенчмарки для одной вселенной."""
    r = metric_header(ws, r)
    data_top = r
    def vr(m, rt, w): return {mk: get(df, uni, m, rt, w, mk) for mk in ("итого", "cagr", "sharpe", "sharpe_rf", "max_dd")}
    r = metric_row(ws, r, "M0 (сент-правило)", vr("M0", "-", "равновзвес"),
                   get(df, uni, "M0", "-", "равновзвес", "кэш_pct"), bold=True)
    for m, w in [("M1", "равновзвес"), ("M2", "softmax"), ("M3", "softmax")]:
        freqs = ["недельн.", "месячн.", "квартальн."]
        tot = {rt: get(df, uni, m, rt, w, "итого") for rt in freqs}
        avail = [rt for rt in freqs if tot[rt] is not None]
        best = max(avail, key=lambda rt: tot[rt]) if avail else None
        for rt in freqs:
            fill = BEST_FILL if rt == best else None   # подсветка лучшего по доходности
            r = metric_row(ws, r, f"{m} · {rt}", vr(m, rt, w),
                           get(df, uni, m, rt, w, "кэш_pct"), fill=fill, bold=(rt == best))
    data_bot = r - 1
    for bn, bm in B.items():
        r = metric_row(ws, r, bn, bm, 0.0 if bn.startswith("ЦБ") else None)
    sharpe_scale(ws, "D", data_top, data_bot)
    sharpe_scale(ws, "E", data_top, data_bot, hi=SHARPE_RF_HI)
    return r


def decomp_table(ws, r0, c0, dfab, uni, freq):
    """Деконструкция M3 (4 варианта) для вселенной uni на частоте freq, начиная со столбца c0."""
    sub = dfab[(dfab["вселенная"] == uni) & (dfab["взвешивание"] == "softmax") &
               (dfab["переобучение"] == freq)]
    for c in range(c0, c0 + NCOL):
        ws.cell(r0, c).fill = SEC_FILL
    ws.cell(r0, c0, f"Деконструкция M3 · {freq}").font = SEC_FONT
    r = r0 + 1
    ws.cell(r, c0, "Вариант").fill = HEAD_FILL; ws.cell(r, c0).font = HEAD_FONT
    for j, (_, disp, _) in enumerate(METR):
        c = ws.cell(r, c0 + 1 + j, disp); c.fill = HEAD_FILL; c.font = HEAD_FONT; c.alignment = CEN
    r += 1
    top = r
    for var in VAR_ORDER:
        sel = sub[sub["вариант"] == var]
        if len(sel) == 0:
            continue
        row = sel.iloc[0]
        ic = ws.cell(r, c0, f"M3 {VAR_DISP[var]}"); ic.fill = IDX_FILL
        if var == "full":
            ic.font = Font(bold=True)
        for j, (mk, _, fmt) in enumerate(METR):
            v = row["кэш_pct"] / 100.0 if mk == "кэш_pct" else row[mk]
            cc = ws.cell(r, c0 + 1 + j, v); cc.number_format = fmt
            cc.border = BORDER; cc.alignment = CEN
        r += 1
    sharpe_scale(ws, get_column_letter(c0 + 3), top, r - 1)
    sharpe_scale(ws, get_column_letter(c0 + 4), top, r - 1, hi=SHARPE_RF_HI)
    return r


def groups_decomp_table(ws, r0, ab, B):
    """Одна таблица: по каждой группе — M3 и её варианты деконструкции (полная/кэш0%/без go_cash/без сент.),
    стопкой; затем базовая M3 (41 акция) и бенчмарки."""
    groups = ["A/Группа 1", "A/Группа 2", "A/Группа 3",
              "B/Группа 1", "B/Группа 2", "B/Группа 3", "B/Группа 4"]
    fmts = [fmt for *_, fmt in METR]
    r = section(ws, r0, "Деконструкция M3 по группам (лучшая частота), 2022–2025 гг.")
    for j, h in enumerate(["Портфель / вариант"] + [disp for _, disp, _ in METR], start=1):
        c = ws.cell(r, j, h); c.fill = HEAD_FILL; c.font = HEAD_FONT; c.alignment = CEN
    r += 1

    def best_freq(uni):
        s = ab[(ab["вселенная"] == uni) & (ab["вариант"] == "full") & (ab["взвешивание"] == "softmax")]
        return s.loc[s["итого"].idxmax(), "переобучение"]

    def block(uni, freq, label):
        nonlocal r
        gc = ws.cell(r, 1, f"{label} · {freq}"); gc.fill = SEC_FILL; gc.font = SEC_FONT
        for c in range(2, NCOL + 1):
            ws.cell(r, c).fill = SEC_FILL
        r += 1
        s = ab[(ab["вселенная"] == uni) & (ab["переобучение"] == freq) & (ab["взвешивание"] == "softmax")].set_index("вариант")
        top = r
        for var in VAR_ORDER:
            if var not in s.index:
                continue
            row = s.loc[var]
            ic = ws.cell(r, 1, f"    M3 {VAR_DISP[var]}"); ic.fill = IDX_FILL
            if var == "full":
                ic.font = Font(bold=True)
            vals = [row["кэш_pct"] / 100.0 if mk == "кэш_pct" else row[mk] for mk, _, _ in METR]
            for j, (v, fmt) in enumerate(zip(vals, fmts), start=2):
                c = ws.cell(r, j, v); c.number_format = fmt; c.alignment = CEN; c.border = BORDER
                if var == "full":
                    c.font = Font(bold=True)
            r += 1
        sharpe_scale(ws, "D", top, r - 1)
        sharpe_scale(ws, "E", top, r - 1, hi=SHARPE_RF_HI)

    for g in groups:
        block(g, best_freq(g), g)
    block("41 компания", "месячн.", "M3 базовый (неперсонализированный)")
    for bn in ("IMOEX (ценовой)", "MCFTR (полн. дох.)", "ЦБ (депозит)"):
        bm = B[bn]; ic = ws.cell(r, 1, bn); ic.fill = IDX_FILL
        bvals = [bm["итого"], bm["cagr"], bm.get("sharpe"), bm.get("sharpe_rf"), bm["max_dd"], None]
        for j, (v, fmt) in enumerate(zip(bvals, fmts), start=2):
            c = ws.cell(r, j, v)
            if v is not None:
                c.number_format = fmt
            c.alignment = CEN; c.border = BORDER
        r += 1
    return r + 1

wb = Workbook()

# ═══ ЛИСТ «Часть 1 · 41 акция 2021-25» ════════════════════════════════════════
ws = wb.active; ws.title = "Часть 1 · 41 акция 2021-25"
title(ws, "Часть 1 · Портфель на 41 акции — период 2021-01-01 … 2025-12-31")
ws.cell(2, 1, NOTE).font = Font(italic=True, size=9)
r = 3
# 1) эволюция
r = section(ws, r, "1. Эволюция портфеля: M0 → M1 → M2 → M3 (× частота переобучения)")
B1 = bench("_41_компания_2021")
r = evolution_table(ws, r, d1, "41 компания", B1)
r += 1
# 2) абляции M3 (месячное)
r = section(ws, r, "2. Деконструкция M3 — вклад компонентов (абляции, месячное переобучение)")
r = metric_header(ws, r)
dA1 = ab1[(ab1["взвешивание"] == "softmax") & (ab1["переобучение"] == "месячн.")]
for var in VAR_ORDER:
    sel = dA1[dA1["вариант"] == var]
    if len(sel) == 0: continue
    row = sel.iloc[0]
    r = metric_row(ws, r, f"M3 {VAR_DISP[var]}", row.to_dict(), row["кэш_pct"], bold=(var == "full"))
r += 1
# 3) по годам — все варианты M3
r = section(ws, r, "3. M3 по годам — все варианты (месячное переобучение, доходность)", ncols=6)
YEARS1 = [2021, 2022, 2023, 2024, 2025]
ws.cell(r, 1, "Вариант M3").fill = HEAD_FILL; ws.cell(r, 1).font = HEAD_FONT
for j, y in enumerate(YEARS1, start=2):
    c = ws.cell(r, j, y); c.fill = HEAD_FILL; c.font = HEAD_FONT; c.alignment = CEN
r += 1
aby = aby1[aby1["вселенная"] == "41 компания"]
for var in VAR_ORDER:
    ic = ws.cell(r, 1, VAR_DISP[var]); ic.fill = IDX_FILL; ic.font = Font(bold=(var == "full"))
    for j, y in enumerate(YEARS1, start=2):
        sel = aby[(aby["вариант"] == var) & (aby["год"] == y)]
        v = float(sel["доходность"].iloc[0]) if len(sel) else None
        cc = ws.cell(r, j, v); cc.number_format = "0.0%"; cc.border = BORDER; cc.alignment = CEN
    r += 1
ws.freeze_panes = "B4"; ws.column_dimensions["A"].width = 22

# ═══ ЛИСТ «Часть 2 · Кластеры 2022-25» ════════════════════════════════════════
ws = wb.create_sheet("Часть 2 · Кластеры 2022-25")
title(ws, "Часть 2 · Портфели по кластерам — период 2022-02-01 … 2025-02-01")
ws.cell(2, 1, "Сверху — сводная деконструкция M3 по группам; ниже — детальные блоки по каждой вселенной (эволюция M0→M3 + деконструкция).").font = Font(italic=True, size=9)
ws.cell(3, 1, NOTE).font = Font(italic=True, size=9)
UNI2 = ["вся A", "вся B", "A/Группа 1", "A/Группа 2", "A/Группа 3",
        "B/Группа 1", "B/Группа 2", "B/Группа 3", "B/Группа 4"]
B2 = bench("_вся_A")   # бенчмарки 2022-25 (рыночные, одинаковы для всех вселенных)
# лучшая частота переобучения по M3 (full, softmax, по доходности) — для деконструкции справа
f_full = ab2[(ab2["вариант"] == "full") & (ab2["взвешивание"] == "softmax")]
best_freq = {}
for uni in UNI2:
    s = f_full[f_full["вселенная"] == uni]
    best_freq[uni] = s.loc[s["итого"].idxmax(), "переобучение"] if len(s) else "месячн."
r = 4
r = groups_decomp_table(ws, r, ab2, B2)   # сводная сверху: по группам — M3 и её варианты деконструкции
r += 1
for uni in UNI2:
    r_top = section(ws, r, uni)
    r_evo = evolution_table(ws, r_top, d2, uni, B2)
    decomp_table(ws, r_top, NCOL + 2, ab2, uni, best_freq[uni])   # деконструкция справа (через пустой столбец), на лучшей частоте
    r = r_evo + 1
ws.freeze_panes = "B5"; ws.column_dimensions["A"].width = 22

# ═══ ЛИСТ «Все результаты (справочно)» ════════════════════════════════════════
ws = wb.create_sheet("Все результаты (справочно)")
d1c = d1.copy(); d1c.insert(0, "период", "2021-2025")
d2c = d2.copy(); d2c.insert(0, "период", "2022-2025")
d2c = d2c[d2c["вселенная"] != "41 компания"]           # убрать 41 акцию из периода 2022-2025
allr = pd.concat([d1c, d2c], ignore_index=True)
cols = ["период", "вселенная", "модель", "переобучение", "взвешивание",
        "sharpe", "sharpe_rf", "cagr", "итого", "vol", "max_dd", "кэш_pct"]
allr = allr[[c for c in cols if c in allr.columns]]
allr = allr.rename(columns={"sharpe": "доходность/риск", "sharpe_rf": "sharpe"})
ws.append(list(allr.columns))
for row in allr.itertuples(index=False):
    ws.append(list(row))
for c in range(1, ws.max_column + 1):
    ws.cell(1, c).fill = HEAD_FILL; ws.cell(1, c).font = HEAD_FONT
ws.freeze_panes = "A2"; ws.auto_filter.ref = f"A1:{get_column_letter(ws.max_column)}{ws.max_row}"

# ─── автоширина ───────────────────────────────────────────────────────────────
for ws in wb.worksheets:
    for col in ws.columns:
        width = max((len(str(c.value)) for c in col if c.value is not None), default=8)
        ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 9), 26)

# столбец A на «Часть 2» шире — под длинную метку «M3 базовый (неперсонализированный)»
wb["Часть 2 · Кластеры 2022-25"].column_dimensions["A"].width = 35

wb.save(XLSX)
print(f"Готово → {XLSX}")
print("Листы:", wb.sheetnames)
