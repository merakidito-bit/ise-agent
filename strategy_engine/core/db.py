"""SQLite connections for the engine's two databases.

The engine keeps two separate SQLite databases, and this module
owns the connections to both. They serve different jobs and must
not be confused:

1. Checkpoint database. LangGraph writes graph execution
   snapshots here through a ``SqliteSaver``. This is what lets a
   run pause at a human-in-the-loop interrupt and resume later on
   the same thread. We do not design its schema -- the saver owns
   it -- we only open the connection and call ``setup`` once.
2. Evidence-ledger database. Our own nodes write domain records
   here (sources, evidence, hypotheses). We own this schema. This
   module creates the connection and a minimal table skeleton;
   the full typed models live in ``models/ledger.py`` and are
   filled in later.

Connection style follows the checkpointer pattern used in class:
open one long-lived ``sqlite3`` connection with
``check_same_thread=False`` and hand it to ``SqliteSaver``. The
flag matters because Streamlit re-runs the script on a different
thread per interaction; without it, resuming an interrupted run
from another thread raises a SQLite threading error. One shared
connection reused across reruns keeps interrupt-and-resume stable.

Both database files live under a ``data`` directory that is
created on demand and is git-ignored (``*.db``), so no database
file is ever committed.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

# Database files live here. Overridable via env for tests.
DATA_DIR = Path(os.getenv("ENGINE_DATA_DIR", "data"))
CHECKPOINTS_DB = "checkpoints.db"
EVIDENCE_LEDGER_DB = "evidence_ledger.db"


def _ensure_data_dir(data_dir: Path | None = None) -> Path:
    """Create the data directory if missing and return its path."""
    target = data_dir or DATA_DIR
    target.mkdir(parents=True, exist_ok=True)
    return target


def _connect(db_file: str, data_dir: Path | None = None) -> sqlite3.Connection:
    """Open a SQLite connection safe for Streamlit's threading.

    ``check_same_thread=False`` is required because Streamlit runs
    each interaction on a possibly different thread while we keep
    one long-lived connection. The connection is returned open;
    the caller owns its lifetime.
    """
    target = _ensure_data_dir(data_dir)
    return sqlite3.connect(
        target / db_file, check_same_thread=False
    )


def get_checkpointer(
    data_dir: Path | None = None,
) -> tuple[SqliteSaver, sqlite3.Connection]:
    """Build the LangGraph checkpointer over its own connection.

    Returns both the saver and the underlying connection so the
    caller can hold the connection for the app's lifetime and
    close it on shutdown. ``setup`` creates the checkpoint tables
    on first use; it is safe to call again.

    The saver is passed to ``graph.compile(checkpointer=...)`` so
    the graph can persist state at every step and resume from an
    interrupt.
    """
    conn = _connect(CHECKPOINTS_DB, data_dir)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver, conn


def get_ledger_connection(
    data_dir: Path | None = None,
) -> sqlite3.Connection:
    """Open the evidence-ledger connection and ensure its tables.

    This is the database our own nodes write domain records to.
    Only a minimal table skeleton is created here so the rest of
    the build has something to write against; the typed Pydantic
    models and any richer schema are defined in ``models/ledger``
    and layered on later.
    """
    conn = _connect(EVIDENCE_LEDGER_DB, data_dir)
    _init_ledger_schema(conn)
    return conn


def _init_ledger_schema(conn: sqlite3.Connection) -> None:
    """Create the minimal ledger tables if they do not exist.

    Skeleton plus the run envelope. The per-record tables (sources,
    evidence, hypotheses) each carry a ``run_id`` so records can be
    grouped per run. The ``runs`` table holds one row per completed
    run -- the ``RunRecord`` envelope the memory node persists as
    JSON -- keyed by ``run_id`` and ordered by ``created_at`` for
    retrieval. Columns beyond the essentials are added when the
    typed models land.
    """
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS sources (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            payload TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS evidence (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            payload TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS hypotheses (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            payload TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            payload TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_sources_run
            ON sources (run_id);
        CREATE INDEX IF NOT EXISTS idx_evidence_run
            ON evidence (run_id);
        CREATE INDEX IF NOT EXISTS idx_hypotheses_run
            ON hypotheses (run_id);
        CREATE INDEX IF NOT EXISTS idx_runs_created
            ON runs (created_at);
        """
    )
    conn.commit()


def save_run_record(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    created_at: str,
    payload: dict,
) -> None:
    """Persist one run envelope into the ``runs`` table.

    Model-agnostic on purpose: the caller (the memory node) builds
    and validates the typed ``RunRecord`` and passes its JSON-mode
    dump here, so this layer stays plain SQL with no domain import.
    Keyed by ``run_id`` with insert-or-replace, so persisting the
    same run twice overwrites rather than raising -- a re-run after
    a request-more loop is not an error.
    """
    conn.execute(
        "INSERT OR REPLACE INTO runs (run_id, created_at, payload) "
        "VALUES (?, ?, ?)",
        (run_id, created_at, json.dumps(payload)),
    )
    conn.commit()


def load_run_record(
    conn: sqlite3.Connection, run_id: str
) -> dict | None:
    """Return the stored run envelope as a dict, or None if absent.

    Reads the JSON payload back for retrieval. The caller may
    re-validate it through ``RunRecord`` if a typed object is
    wanted; this layer just returns the parsed dict.
    """
    row = conn.execute(
        "SELECT payload FROM runs WHERE run_id = ?", (run_id,)
    ).fetchone()
    return json.loads(row[0]) if row else None
