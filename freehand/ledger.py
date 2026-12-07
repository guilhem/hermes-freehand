"""Profile-local SQLite usage accounting and transactional consultation quota."""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from collections.abc import Iterator
from contextlib import closing, contextmanager
from time import sleep
from typing import Any

from .runtime import PLUGIN_ID

_USAGE_FIELDS = (
    "calls", "input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens", "reasoning_tokens",
)
_SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS agents (
    session_id TEXT PRIMARY KEY NOT NULL,
    parent_session_id TEXT,
    model TEXT,
    provider TEXT,
    harness TEXT,
    depth INTEGER
);
CREATE INDEX IF NOT EXISTS agents_parent ON agents(parent_session_id);
CREATE TABLE IF NOT EXISTS usage (
    session_id TEXT NOT NULL REFERENCES agents(session_id),
    kind TEXT NOT NULL CHECK (kind IN ('agent', 'digest', 'advisor')),
    model TEXT,
    provider TEXT,
    calls INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL,
    cache_read_tokens INTEGER NOT NULL,
    cache_write_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    reasoning_tokens INTEGER NOT NULL,
    cost_usd REAL,
    cost_status TEXT
);
CREATE INDEX IF NOT EXISTS usage_session ON usage(session_id);
CREATE TABLE IF NOT EXISTS consults (
    root_session_id TEXT NOT NULL,
    request_id TEXT NOT NULL,
    PRIMARY KEY (root_session_id, request_id)
) WITHOUT ROWID;
PRAGMA user_version=1;
COMMIT;
"""
_OWN = "WITH nodes(session_id) AS (SELECT session_id FROM agents WHERE session_id = ?)"
_LINEAGE = """
WITH RECURSIVE lineage(session_id) AS (
    VALUES (?1)
    UNION
    SELECT a.session_id FROM agents a JOIN lineage n ON a.parent_session_id = n.session_id
)
"""
_SUBTREE = _LINEAGE + ", nodes AS (SELECT session_id FROM lineage)"
_DESCENDANTS = _LINEAGE + ", nodes AS (SELECT session_id FROM lineage WHERE session_id <> ?1)"
_ROLLUP = """
SELECT a.session_id, a.parent_session_id, a.model, a.provider, a.harness, a.depth,
       u.kind, u.model AS usage_model,
       SUM(u.calls) AS calls, SUM(u.input_tokens) AS input_tokens,
       SUM(u.cache_read_tokens) AS cache_read_tokens, SUM(u.cache_write_tokens) AS cache_write_tokens,
       SUM(u.output_tokens) AS output_tokens, SUM(u.reasoning_tokens) AS reasoning_tokens,
       COALESCE(SUM(u.cost_usd), 0.0) AS cost_usd, MAX(u.cost_usd IS NULL) AS cost_unknown,
       MIN(CASE WHEN u.cost_status = 'included' THEN 1 ELSE 0 END) AS cost_included
FROM nodes n JOIN agents a ON a.session_id = n.session_id
LEFT JOIN usage u ON a.session_id = u.session_id
GROUP BY a.session_id, u.kind, u.model
ORDER BY a.rowid, u.kind, u.model
"""
_NODE_FIELDS = ("session_id", "parent_session_id", "model", "provider", "harness", "depth")


def _open() -> sqlite3.Connection:
    from plugins.plugin_storage import plugin_db

    for delay in (0.01, 0.02, 0.04, 0.08):
        try:
            return plugin_db(PLUGIN_ID, "ledger.db")
        except sqlite3.OperationalError as exc:
            # SQLite may skip its busy timeout while two connections switch a new file to WAL.
            if str(exc).lower() != "database is locked":
                raise
            sleep(delay)
    return plugin_db(PLUGIN_ID, "ledger.db")


def _summary(agents: int) -> dict[str, Any]:
    return {"agents": agents, "by_kind": {}, "by_model": {}}


def _add_bucket(summary: dict[str, Any], row: sqlite3.Row, *, display: bool = False) -> None:
    if row["kind"] is None:
        return
    for key, group in (("by_kind", row["kind"]), ("by_model", row["usage_model"])):
        bucket = summary[key].setdefault(group, dict.fromkeys(_USAGE_FIELDS, 0) | {
            "cost_usd": 0.0, "cost_unknown": False,
        })
        for field in (*_USAGE_FIELDS, "cost_usd"):
            bucket[field] += row[field]
        bucket["cost_unknown"] |= bool(row["cost_unknown"])
        if display:
            bucket["cost_included"] = bucket.get("cost_included", True) and bool(row["cost_included"])


class Ledger:
    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(_open()) as conn:
            conn.row_factory = sqlite3.Row
            if conn.execute("PRAGMA user_version").fetchone()[0] == 0:
                conn.executescript(_SCHEMA)
            with conn:
                yield conn

    def note_agent(self, session_id: str, *, parent_session_id: str | None = None,
                   model: str | None = None, provider: str | None = None,
                   harness: str | None = None, depth: int | None = None) -> None:
        with self._connect() as conn:
            if parent_session_id is not None:
                conn.execute("INSERT OR IGNORE INTO agents (session_id) VALUES (?)", (parent_session_id,))
            conn.execute("""
                INSERT INTO agents (session_id, parent_session_id, model, provider, harness, depth)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (session_id) DO UPDATE SET
                    parent_session_id = COALESCE(excluded.parent_session_id, agents.parent_session_id),
                    model = COALESCE(excluded.model, agents.model),
                    provider = COALESCE(excluded.provider, agents.provider),
                    harness = COALESCE(excluded.harness, agents.harness),
                    depth = COALESCE(excluded.depth, agents.depth)
            """, (session_id, parent_session_id, model, provider, harness, depth))

    def add_usage(self, session_id: str, kind: str, *, model: str | None,
                  provider: str | None = None, calls: int = 1, input_tokens: int = 0,
                  cache_read_tokens: int = 0, cache_write_tokens: int = 0,
                  output_tokens: int = 0, reasoning_tokens: int = 0,
                  cost_usd: float | None = None, cost_status: str | None = None) -> None:
        with self._connect() as conn:
            conn.execute("INSERT OR IGNORE INTO agents (session_id) VALUES (?)", (session_id,))
            conn.execute("""
                INSERT INTO usage (session_id, kind, model, provider, calls, input_tokens,
                    cache_read_tokens, cache_write_tokens, output_tokens, reasoning_tokens, cost_usd, cost_status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (session_id, kind, model, provider, calls, input_tokens, cache_read_tokens,
                  cache_write_tokens, output_tokens, reasoning_tokens, cost_usd, cost_status))

    def root_of(self, session_id: str) -> str:
        with self._connect() as conn:
            return self._root_of(conn, session_id)

    @staticmethod
    def _root_of(conn: sqlite3.Connection, session_id: str) -> str:
        parents = dict(conn.execute("""
            WITH RECURSIVE ancestry(session_id, parent_session_id) AS (
                SELECT session_id, parent_session_id FROM agents WHERE session_id = ?
                UNION
                SELECT a.session_id, a.parent_session_id FROM agents a
                JOIN ancestry n ON a.session_id = n.parent_session_id
            )
            SELECT session_id, parent_session_id FROM ancestry
        """, (session_id,)))
        # Cycle protection for malformed edges. All nodes in a cycle choose the same root.
        chain: dict[str, int] = {}
        current = session_id
        while (parent := parents.get(current)) is not None:
            if current in chain:
                return min(node for node, idx in chain.items() if idx >= chain[current])
            chain[current] = len(chain)
            current = parent
        return current

    def _rows(self, session_id: str, scope: str) -> list[sqlite3.Row]:
        with self._connect() as conn:
            return conn.execute(scope + _ROLLUP, (session_id,)).fetchall()

    def _aggregate(self, session_id: str, scope: str, *, display: bool = False) -> dict[str, Any]:
        rows = self._rows(session_id, scope)
        result = _summary(len({row["session_id"] for row in rows}))
        for row in rows:
            _add_bucket(result, row, display=display)
        return result

    def own(self, session_id: str) -> dict[str, Any]:
        return self._aggregate(session_id, _OWN)

    def subtree(self, session_id: str) -> dict[str, Any]:
        return self._aggregate(session_id, _SUBTREE)

    def descendants(self, session_id: str) -> dict[str, Any]:
        """Use one SQLite SELECT snapshot, with the caller excluded in SQL."""
        return self._aggregate(session_id, _DESCENDANTS)

    def _subtree_for_display(self, session_id: str) -> dict[str, Any]:
        return self._aggregate(session_id, _SUBTREE, display=True)

    def tree(self, root_session_id: str) -> list[dict[str, Any]]:
        return self._tree(root_session_id)

    def _tree(self, root_session_id: str, *, display: bool = False) -> list[dict[str, Any]]:
        nodes: dict[str, dict[str, Any]] = {}
        children: dict[str, list[str]] = defaultdict(list)
        for row in self._rows(root_session_id, _SUBTREE):
            session_id = row["session_id"]
            if session_id not in nodes:
                nodes[session_id] = {field: row[field] for field in _NODE_FIELDS} | {"own": _summary(1)}
                if session_id != root_session_id:
                    children[row["parent_session_id"]].append(session_id)
            _add_bucket(nodes[session_id]["own"], row, display=display)
        if not nodes:
            return []
        pending = [root_session_id]
        result = []
        while pending:
            session_id = pending.pop()
            result.append(nodes[session_id])
            pending.extend(reversed(children.get(session_id, ())))
        return result

    def latest_root(self) -> str | None:
        with self._connect() as conn:
            row = conn.execute("""
                SELECT session_id FROM agents WHERE parent_session_id IS NULL ORDER BY rowid DESC LIMIT 1
            """).fetchone()
        return row[0] if row is not None else None

    def reserve_consult(self, root_session_id: str, limit: int, request_id: str) -> tuple[bool, int]:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            root = self._root_of(conn, root_session_id)
            used, exists = self._consult_usage(conn, root, request_id)
            if exists:
                return True, used
            if used >= limit:
                return False, used
            conn.execute("INSERT INTO consults (root_session_id, request_id) VALUES (?, ?)",
                         (root, request_id))
            return True, used + 1

    @staticmethod
    def _consult_usage(conn: sqlite3.Connection, root: str, request_id: str | None = None) -> tuple[int, bool]:
        # Old keys remain where they were stored. Traverse current lineage to include
        # old roots that were later attached, even if the request IDs overlap.
        used, exists = conn.execute(_LINEAGE + """
            SELECT COUNT(DISTINCT c.request_id), MAX(c.request_id = ?2)
            FROM lineage n JOIN consults c ON n.session_id = c.root_session_id
        """, (root, request_id)).fetchone()
        return used, bool(exists)

    def consults_used(self, root_session_id: str) -> int:
        with self._connect() as conn:
            conn.execute("BEGIN")
            root = self._root_of(conn, root_session_id)
            used, _ = self._consult_usage(conn, root)
            return used
