"""Durable local spool for normalized comments, with one committing writer."""
from contextlib import closing
import json
import sqlite3


def enqueue(path, rows, capacity=100_000):
    """Persist a batch atomically; reject it before accepting more than capacity."""
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS pending (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
        conn.execute("BEGIN IMMEDIATE")
        current = conn.execute("SELECT count(*) FROM pending").fetchone()[0]
        if current + len(rows) > capacity:
            raise ValueError("comment spool is full; drain it before adding more")
        conn.executemany("INSERT INTO pending(payload) VALUES (?)",
                         [(json.dumps(row, ensure_ascii=False),) for row in rows])


def drain(path, writer, batch_size=500):
    """Acknowledge each batch only after the writer returns from its commit."""
    if not 1 <= batch_size <= 1000:
        raise ValueError("batch_size must be between 1 and 1000")
    total = 0
    with closing(sqlite3.connect(path, timeout=30)) as conn, conn:
        while True:
            conn.execute("BEGIN IMMEDIATE")
            batch = conn.execute("SELECT id,payload FROM pending ORDER BY id LIMIT ?", (batch_size,)).fetchall()
            if not batch:
                return total
            writer([json.loads(payload) for _, payload in batch])
            conn.executemany("DELETE FROM pending WHERE id=?", [(key,) for key, _ in batch])
            conn.commit()
            total += len(batch)


def upsert_comments(session, rows):
    """Write one bounded MySQL transaction without scanning existing comment IDs."""
    from sqlalchemy.dialects.mysql import insert
    from .storage import Comment, digest
    values = []
    for row in rows:
        details = {key: value for key, value in row.items() if key != "text"}
        values.append(dict(id=row["id"], event_id=digest(row["topic"]), text=row["text"], details=details))
    if values:
        # First-seen text and event assignment remain stable across retries.
        stmt = insert(Comment.__table__).values(values)
        session.execute(stmt.on_duplicate_key_update(id=Comment.__table__.c.id))



def pending_count(path):
    from pathlib import Path
    if not Path(path).is_file():
        return 0
    with closing(sqlite3.connect(path)) as conn:
        exists=conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='pending'").fetchone()
        return conn.execute("SELECT count(*) FROM pending").fetchone()[0] if exists else 0

