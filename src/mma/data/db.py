"""SQLite schema and read helpers. The snapshot is opened read-only at run time (replayable, tamper-proof)."""
from __future__ import annotations

import sqlite3
import threading
from pathlib import Path


class _Rows:
    def __init__(self, rows):
        self._rows = rows

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return self._rows

    def __iter__(self):
        return iter(self._rows)


class LockedConnection(sqlite3.Connection):
    """LangGraph runs parallel agents in threads: every query is serialised and fully materialised under a lock
    (a shared sqlite3 connection is not thread-safe)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._lock = threading.RLock()

    def execute(self, sql, params=()):
        with self._lock:
            return _Rows(super().execute(sql, params).fetchall())

SCHEMA = """
CREATE TABLE snapshot_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE sectors (code TEXT PRIMARY KEY, name TEXT NOT NULL, index_code TEXT NOT NULL);
CREATE TABLE issuers (
    ticker TEXT PRIMARY KEY, name TEXT NOT NULL,
    sector TEXT NOT NULL REFERENCES sectors(code)
);
CREATE TABLE positions (
    portfolio_id TEXT NOT NULL, ticker TEXT NOT NULL REFERENCES issuers(ticker),
    quantity INTEGER NOT NULL, avg_cost REAL NOT NULL,
    PRIMARY KEY (portfolio_id, ticker)
);
-- No UNIQUE(date, ticker, source): real vendor feeds can contain duplicates, we must detect them.
CREATE TABLE prices (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL, ticker TEXT NOT NULL, source TEXT NOT NULL,
    close REAL, volume INTEGER
);
CREATE INDEX ix_prices ON prices(ticker, source, date);
CREATE TABLE index_levels (
    date TEXT NOT NULL, index_code TEXT NOT NULL, level REAL NOT NULL,
    PRIMARY KEY (date, index_code)
);
CREATE TABLE corporate_actions (
    ticker TEXT NOT NULL, ex_date TEXT NOT NULL, action TEXT NOT NULL, ratio REAL NOT NULL
);
CREATE TABLE news (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    published_at TEXT NOT NULL,          -- ISO-8601 UTC
    source TEXT NOT NULL, scope TEXT NOT NULL CHECK (scope IN ('macro','sector','issuer')),
    ticker TEXT, sector TEXT, headline TEXT NOT NULL, body TEXT NOT NULL
);
CREATE INDEX ix_news ON news(published_at);
-- Simulated outages of data sources, used to replay "source failure" scenarios deterministically.
CREATE TABLE source_status (date TEXT NOT NULL, source TEXT NOT NULL, status TEXT NOT NULL, message TEXT);
"""


def create(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    return conn


def connect(path: Path, read_only: bool = True) -> sqlite3.Connection:
    if not Path(path).exists():
        raise FileNotFoundError(f"Snapshot not found: {path}. Run `python scripts/build_snapshot.py` first.")
    uri = f"file:{Path(path).as_posix()}?mode=ro" if read_only else f"file:{Path(path).as_posix()}"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False, factory=LockedConnection)
    conn.row_factory = sqlite3.Row
    return conn


def trading_days(conn: sqlite3.Connection) -> list[str]:
    """The official calendar is the market index calendar (never the vendor feed, which may be faulty)."""
    rows = conn.execute("SELECT date FROM index_levels WHERE index_code='MKT' ORDER BY date").fetchall()
    return [r[0] for r in rows]


def holdings(conn: sqlite3.Connection, portfolio_id: str) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT p.ticker, p.quantity, p.avg_cost, i.name, i.sector, s.index_code
           FROM positions p JOIN issuers i USING(ticker) JOIN sectors s ON s.code = i.sector
           WHERE p.portfolio_id = ? ORDER BY p.ticker""",
        (portfolio_id,),
    ).fetchall()


def source_down(conn: sqlite3.Connection, date: str, source: str) -> str | None:
    row = conn.execute(
        "SELECT message FROM source_status WHERE date=? AND source=? AND status='down'", (date, source)
    ).fetchone()
    return None if row is None else (row[0] or f"{source} unavailable")
