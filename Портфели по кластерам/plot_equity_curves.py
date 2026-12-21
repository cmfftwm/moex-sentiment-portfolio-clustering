"""Кривые накопленной доходности M0–M3 и сравнение групп A и B.
Частоты переобучения выбраны по итоговой доходности за период.
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, NullFormatter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "Результаты")
os.makedirs(OUT_DIR, exist_ok=True)

LOG_SCALE = True          # логарифмическая шкала капитала (False — линейная)
FIG_WIDTH = 6.3           # дюймы ≈ 16 см — ширина полосы набора журнала

FREQS = ["недельн.", "месячн.", "квартальн."]
FREQ_SHORT = {"недельн.": "нед.", "месячн.": "мес.", "квартальн.": "кв."}

# ─── стиль ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5,
    "axes.linewidth": 0.6,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.minor.size": 2,
    "lines.linewidth": 1.1,
    "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42, "ps.fonttype": 42,   # шрифты встраиваются как TrueType
})

# Палитра Okabe–Ito (различима при дальтонизме) + типы линий (читается и в ч/б печати)
BLACK, BLUE, SKY, GREEN, ORANGE, VERM, PURPLE = (
    "#000000", "#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00", "#CC79A7")
INDEX_RED, CBR_GREY = "#B2182B", "#4D4D4D"
# индексы — одно семейство (MCFTR = тот же индекс с дивидендами): сплошная / пунктир одного цвета
BENCH_STYLE = {
    "imoex": dict(color=INDEX_RED, lw=1.3, zorder=3, label="IMOEX (ценовой)"),
    "mcftr": dict(color=INDEX_RED, ls=(0, (4, 1.6)), lw=1.3, zorder=3, label="MCFTR (полная доходность)"),
    "cbr":   dict(color=CBR_GREY, lw=1.5, zorder=3, label="Ключевая ставка ЦБ (депозит)"),
}

# ─── данные ───────────────────────────────────────────────────────────────────
def curve(folder, model_dir, col):
    e = pd.read_csv(os.path.join(BASE_DIR, folder, model_dir, "equity_curve.csv"), parse_dates=["date"])
    return e.set_index("date")[col].dropna()

def best_freq(df, mask):
    """Частота переобучения с максимальной доходностью за период (как подсветка в Excel)."""
    s = df[mask]
    return s.loc[s["итого"].idxmax(), "переобучение"]

def m3_dir(freq):
    return "M3" if freq == "месячн." else f"M3 {freq}"

# ─── оформление осей ──────────────────────────────────────────────────────────
def pct(v, _pos=None):
    """Значение кривой капитала → накопленная доходность в %: 2 → 100%, 0,7 → −30%."""
    r = (v - 1) * 100
    s = f"{r:.0f}%" if abs(r - round(r)) < 1e-6 else f"{r:.1f}%".replace(".", ",")   # десятичная запятая
    return s.replace("-", "−")

def style_axes(ax, series):
    lo = min(s.min() for s in series); hi = max(s.max() for s in series)
    if LOG_SCALE:
        ax.set_yscale("log")
        # «круглые» уровни доходности: крупный набор при большом размахе, мелкий — при малом
        coarse = [0.4, 0.5, 0.7, 1, 1.5, 2, 3, 4, 6, 8, 11]          # −60 … 0, 50, 100, 200, 300, 500, 700, 1000%
        fine = [0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.25, 1.5, 1.75, 2, 2.5, 3]
        cand = coarse if hi / lo > 3 else fine
        ticks = [t for t in cand if lo / 1.08 <= t <= hi * 1.08]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylim(lo / 1.06, hi * 1.06)
    ax.yaxis.set_major_formatter(FuncFormatter(pct))
    ax.axhline(1.0, color="0.7", lw=0.5, zorder=0)
    ax.grid(axis="y", which="major", ls=":", lw=0.4, color="0.8", zorder=0)
    # штрихи — на границах лет, подпись года — по центру года (видна и для неполного первого года)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(NullFormatter())
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=7, bymonthday=1))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(axis="x", which="minor", length=0, pad=4)
    start = min(s.index.min() for s in series); end = max(s.index.max() for s in series)
    ax.set_xlim(start, end)

YLABEL = "Накопленная доходность" + (", % (лог. шкала)" if LOG_SCALE else ", %")

def ylabel(ax):
    ax.set_ylabel(YLABEL)

def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"))
    plt.close(fig)
    print(f"  → Результаты/{name}.png, .pdf")

# ═══ Рис. 1 — 41 акция, 2021–2025 ═════════════════════════════════════════════
d1 = pd.read_csv(os.path.join(BASE_DIR, "SUMMARY_all_2021.csv"))
U1, F1 = "41 компания", "_41_компания_2021"
sel = lambda m, w: (d1["вселенная"] == U1) & (d1["модель"] == m) & (d1["взвешивание"] == w)
f_m1, f_m2, f_m3 = best_freq(d1, sel("M1", "равновзвес")), best_freq(d1, sel("M2", "softmax")), \
                   best_freq(d1, sel("M3", "softmax"))

lines1 = [
    (curve(F1, "M0", "equal_weight"),                   dict(color=ORANGE, lw=1.1, zorder=4, label="M0 (сентимент-правило)")),
    (curve(F1, f"M1-M2 {f_m1}", "equal_weight"),        dict(color=GREEN, ls=(0, (6, 2)), lw=1.0, zorder=4, label=f"M1 ({FREQ_SHORT[f_m1]})")),
    (curve(F1, f"M1-M2 {f_m2}", "softmax_weight"),      dict(color=BLUE, lw=1.1, zorder=4, label=f"M2 ({FREQ_SHORT[f_m2]})")),
    (curve(F1, m3_dir(f_m3), "softmax_weight"),         dict(color=BLACK, lw=1.7, zorder=5, label=f"M3 ({FREQ_SHORT[f_m3]})")),
]
bench1 = {k: curve(F1, m3_dir(f_m3), k) for k in BENCH_STYLE}

print("Рис. 1: 41 акция, 2021–2025")
fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.7), layout="constrained")
for k, s in bench1.items():
    ax.plot(s.index, s.values, **BENCH_STYLE[k])
for s, st in lines1:
    ax.plot(s.index, s.values, **st)
style_axes(ax, [s for s, _ in lines1] + list(bench1.values()))
ylabel(ax)
h, l = ax.get_legend_handles_labels()
order = list(range(len(BENCH_STYLE), len(h)))[::-1] + list(range(len(BENCH_STYLE)))   # M3…M0, затем бенчмарки
fig.legend([h[i] for i in order], [l[i] for i in order], loc="outside lower center", ncol=4,
           handlelength=2.6, columnspacing=1.4)
save(fig, "equity_41_2021-2025")

# ═══ Рис. 2 — группы, 2022–2025 ═══════════════════════════════════════════════
ab2 = pd.read_csv(os.path.join(BASE_DIR, "SUMMARY_ablation.csv"))
full = (ab2["вариант"] == "full") & (ab2["взвешивание"] == "softmax")
GROUP_COLORS = [BLUE, ORANGE, GREEN, PURPLE]   # без красных оттенков — красный занят индексами
base = curve("_41_компания", "M3", "softmax_weight")
bench2 = {k: curve("_41_компания", "M3", k) for k in BENCH_STYLE}

print("Рис. 2: группы, 2022–2025")
fig, axes = plt.subplots(2, 1, figsize=(FIG_WIDTH, 6.6), sharex=True, layout="constrained")
for ax, sol, n_groups, letter in [(axes[0], "A", 3, "а"), (axes[1], "B", 4, "б")]:
    series = [base] + list(bench2.values())
    shared = [ax.plot(s.index, s.values, **BENCH_STYLE[k])[0] for k, s in bench2.items()]
    shared.insert(0, ax.plot(base.index, base.values, color=BLACK, lw=1.7, zorder=5,
                             label="M3 базовая, 41 акция (мес.)")[0])
    groups = []
    for g in range(1, n_groups + 1):
        uni = f"{sol}/Группа {g}"
        fq = best_freq(ab2, full & (ab2["вселенная"] == uni))
        s = curve(os.path.join(f"Кластеризация {sol}", f"Группа {g}"), m3_dir(fq), "softmax_weight")
        groups.append(ax.plot(s.index, s.values, color=GROUP_COLORS[g - 1], lw=1.1, zorder=4,
                              label=f"Группа {g} ({FREQ_SHORT[fq]})")[0])
        series.append(s)
        print(f"  {uni}: {fq}, итого {s.iloc[-1] - 1:+.1%}")
    style_axes(ax, series)
    ax.set_title(f"{letter}) Кластеризация {sol}", loc="left")
    # внутри панели — только группы (верхний левый угол пуст); общие линии — в легенде снизу
    ax.legend(handles=groups, loc="upper left", handlelength=2.6, borderaxespad=0.5)
fig.supylabel(YLABEL, fontsize=plt.rcParams["axes.labelsize"])
fig.legend(handles=shared, loc="outside lower center", ncol=2, handlelength=2.6, columnspacing=2.0)
save(fig, "equity_groups_2022-2025")
print("Готово.")
