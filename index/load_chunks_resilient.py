"""Resilient JSONL -> Postgres loader. Retries on disconnect; upserts by id."""

from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path

import psycopg

from index.load_chunks import INSERT_SQL, _row, resolve_db_url

JSONL = Path(os.environ.get("LOAD_JSONL", "data/chunks.jsonl"))
BATCH = int(os.environ.get("LOAD_BATCH", "50"))
PROGRESS = Path(os.environ.get("LOAD_PROGRESS", "checkpoints/supabase_load_progress.txt"))


def db_count(url: str) -> int:
    with psycopg.connect(url, connect_timeout=30) as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM chunks")
        return int(cur.fetchone()[0])


def main() -> None:
    url = resolve_db_url(None)
    start_line = 0
    if PROGRESS.exists():
        try:
            start_line = int(PROGRESS.read_text().strip() or "0")
        except ValueError:
            start_line = 0
    print(f"resume_line={start_line} batch={BATCH} db_count={db_count(url)}", flush=True)

    while True:
        try:
            conn = psycopg.connect(url, connect_timeout=30, keepalives=1, keepalives_idle=30, keepalives_interval=10, keepalives_count=5)
            # After a disk-full incident Postgres can stay session-read-only until reset.
            conn.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ WRITE")
            conn.execute("SET default_transaction_read_only = off")
            conn.execute("SET statement_timeout = 0")
            batch: list[dict] = []
            line_no = 0
            with JSONL.open() as f, conn.cursor() as cur:
                for line in f:
                    line_no += 1
                    if line_no <= start_line:
                        continue
                    if not line.strip():
                        continue
                    row = _row(json.loads(line))
                    if row is None:
                        continue
                    batch.append(row)
                    if len(batch) >= BATCH:
                        cur.executemany(INSERT_SQL, batch)
                        conn.commit()
                        batch.clear()
                        start_line = line_no
                        PROGRESS.write_text(str(start_line))
                        if start_line % 2000 == 0:
                            print(f"line={start_line}", flush=True)
                if batch:
                    cur.executemany(INSERT_SQL, batch)
                    conn.commit()
                    start_line = line_no
                    PROGRESS.write_text(str(start_line))
            conn.close()
            print(f"DONE line={start_line} db_count={db_count(url)}", flush=True)
            return
        except Exception:
            traceback.print_exc()
            print(f"failed at line≈{start_line}; retry in 3s", flush=True)
            time.sleep(3)


if __name__ == "__main__":
    main()
