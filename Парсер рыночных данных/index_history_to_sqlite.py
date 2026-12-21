"""
index_history_to_sqlite.py

Парсер дневной истории индексов Московской биржи в SQLite.

В отличие от imoex_to_sqlite.py (свечи, запрос на каждый день) берёт данные
из history-эндпоинта ISS одним диапазоном с пагинацией - на порядки быстрее.

Источник: MOEX ISS API
  /iss/history/engines/stock/markets/index/securities/<SECID>

Основное применение - индекс полной доходности MCFTR (учитывает дивиденды),
бенчмарк к портфелям наравне с ценовым IMOEX:
  MCFTR  - Индекс МосБиржи полной доходности "брутто" (без учёта налога)
  MCFTRR - то же, "нетто" по ставке для российских организаций
  MCFTRN - то же, "нетто" по ставке для иностранных организаций

Таблица в moex_indices.db (по умолчанию имя = secid в нижнем регистре):
  time, open, high, low, close, value, volume, boardid
Формат time - "YYYY-MM-DD 23:59:59", как в таблице imoex.

Использование:
  python index_history_to_sqlite.py --secid MCFTR --from 2019-01-01 --till 2025-12-31
  python index_history_to_sqlite.py --secid MCFTR --table mcftr --from 2019-01-01 --till 2025-12-31
"""

import argparse
import datetime as dt
import os
import sqlite3
import time
from typing import Dict, List

import requests


# ─── Константы ───────────────────────────────────────────────────────────────

ISS_BASE = "https://iss.moex.com/iss"
ENGINE   = "stock"
MARKET   = "index"
PAGE     = 100   # ISS отдаёт history постранично

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB = os.path.join(BASE_DIR, "moex_indices.db")


# ─── Логирование ─────────────────────────────────────────────────────────────

def log(msg: str) -> None:
    ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ─── Инициализация БД ─────────────────────────────────────────────────────────

def ensure_db(db_path: str, table: str) -> None:
    con = sqlite3.connect(db_path)
    try:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        con.executescript(f"""
            CREATE TABLE IF NOT EXISTS {table} (
              time    DATETIME NOT NULL,
              open    REAL,
              high    REAL,
              low     REAL,
              close   REAL     NOT NULL,
              value   REAL,
              volume  REAL,
              boardid TEXT,
              PRIMARY KEY (time)
            );

            CREATE INDEX IF NOT EXISTS idx_{table}_time ON {table}(time);
        """)
        con.commit()
        log(f"Таблица {table} готова в {db_path}")
    finally:
        con.close()


# ─── HTTP с ретраями ──────────────────────────────────────────────────────────

def request_json(url: str, params: Dict, timeout: int,
                 max_retries: int, sleep_base: float) -> Dict:
    attempt = 0
    while True:
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
            r.raise_for_status()
            return r.json()
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as e:
            attempt += 1
            if attempt > max_retries:
                raise
            sleep_s = sleep_base * (2 ** (attempt - 1))
            log(f"Предупреждение: {e}. Повтор через {sleep_s:.1f}с "
                f"(попытка {attempt}/{max_retries})...")
            time.sleep(sleep_s)


# ─── Загрузка истории ─────────────────────────────────────────────────────────

def fetch_history(secid: str, date_from: dt.date, date_till: dt.date,
                  timeout: int, max_retries: int, sleep_base: float) -> List[Dict]:
    url = (f"{ISS_BASE}/history/engines/{ENGINE}/markets/{MARKET}"
           f"/securities/{secid}.json")
    rows: List[Dict] = []
    offset = 0

    while True:
        params = {"from": date_from.isoformat(), "till": date_till.isoformat(),
                  "start": offset, "iss.meta": "off"}
        j = request_json(url, params, timeout, max_retries, sleep_base)
        block = j.get("history", {})
        data, cols = block.get("data", []), block.get("columns", [])
        if not data:
            break

        ix = {c: i for i, c in enumerate(cols)}
        for d in data:
            close = d[ix["CLOSE"]]
            if close is None:
                continue
            rows.append({
                "time":    f"{d[ix['TRADEDATE']]} 23:59:59",
                "open":    d[ix.get("OPEN")]   if "OPEN"   in ix else None,
                "high":    d[ix.get("HIGH")]   if "HIGH"   in ix else None,
                "low":     d[ix.get("LOW")]    if "LOW"    in ix else None,
                "close":   close,
                "value":   d[ix.get("VALUE")]  if "VALUE"  in ix else None,
                "volume":  d[ix.get("VOLUME")] if "VOLUME" in ix else None,
                "boardid": d[ix.get("BOARDID")] if "BOARDID" in ix else None,
            })

        offset += len(data)
        log(f"  получено {len(rows)} строк (offset={offset})")
        if len(data) < PAGE:
            break

    return rows


# ─── Upsert ───────────────────────────────────────────────────────────────────

def upsert(db_path: str, table: str, rows: List[Dict]) -> int:
    if not rows:
        return 0
    con = sqlite3.connect(db_path)
    try:
        con.executemany(
            f"""
            INSERT INTO {table} (time, open, high, low, close, value, volume, boardid)
            VALUES (:time, :open, :high, :low, :close, :value, :volume, :boardid)
            ON CONFLICT(time) DO UPDATE SET
              open    = excluded.open,
              high    = excluded.high,
              low     = excluded.low,
              close   = excluded.close,
              value   = COALESCE(excluded.value,  {table}.value),
              volume  = COALESCE(excluded.volume, {table}.volume),
              boardid = excluded.boardid
            """,
            rows,
        )
        con.commit()
        return len(rows)
    finally:
        con.close()


# ─── CLI ──────────────────────────────────────────────────────────────────────

def parse_date(s: str) -> dt.date:
    return dt.datetime.strptime(s, "%Y-%m-%d").date()


def main() -> None:
    p = argparse.ArgumentParser(
        description="Загрузка дневной истории индекса MOEX (ISS history) в SQLite")
    p.add_argument("--secid", required=True, help="Код индекса, например MCFTR или IMOEX")
    p.add_argument("--table", default=None,
                   help="Имя таблицы (по умолчанию secid в нижнем регистре)")
    p.add_argument("--from", dest="date_from", required=True, help="Начало, YYYY-MM-DD")
    p.add_argument("--till", dest="date_till", required=True, help="Конец, YYYY-MM-DD")
    p.add_argument("--db", default=DEFAULT_DB, help=f"SQLite-файл (по умолчанию {DEFAULT_DB})")
    p.add_argument("--timeout", type=int, default=30, help="Таймаут HTTP (сек)")
    p.add_argument("--max-retries", type=int, default=5, help="Максимум ретраев")
    p.add_argument("--sleep-base", type=float, default=1.5, help="База экспоненциальной паузы (сек)")
    a = p.parse_args()

    secid = a.secid.upper()
    table = a.table or secid.lower()
    date_from, date_till = parse_date(a.date_from), parse_date(a.date_till)

    log(f"{secid} [{ENGINE}/{MARKET}] -> таблица {table}")
    log(f"Период: {date_from} -> {date_till}")

    ensure_db(a.db, table)
    rows = fetch_history(secid, date_from, date_till, a.timeout, a.max_retries, a.sleep_base)
    n = upsert(a.db, table, rows)

    log(f"=== ИТОГО: вставлено/обновлено {n} записей ===")
    if rows:
        log(f"Диапазон: {rows[0]['time'][:10]} .. {rows[-1]['time'][:10]}")


if __name__ == "__main__":
    main()
