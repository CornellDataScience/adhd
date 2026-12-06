"""Load chunks from JSONL into Postgres database.

Usage:
    uv run python index/load_chunks.py data/chunks.jsonl
    uv run python index/load_chunks.py data/chunks.jsonl --db-url "$DATABASE_URL"
    uv run python index/load_chunks.py data/chunks.jsonl --incremental
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import psycopg

DEFAULT_DB_URL = "postgresql://adhd:dev_password_change_in_prod@localhost:5432/adhd_rag"
REQUIRED = (
    "id",
    "repo",
    "path",
    "start_line",
    "end_line",
    "language",
    "kind",
    "commit_sha",
    "source_url",
    "file_hash",
    "token_count",
    "text",
)
INSERT_SQL = """
INSERT INTO chunks (
    id, repo, path, start_line, end_line, symbol,
    language, kind, commit_sha, source_url, file_hash,
    token_count, text
) VALUES (
    %(id)s, %(repo)s, %(path)s, %(start_line)s, %(end_line)s, %(symbol)s,
    %(language)s, %(kind)s, %(commit_sha)s, %(source_url)s, %(file_hash)s,
    %(token_count)s, %(text)s
)
ON CONFLICT (id) DO UPDATE SET
    repo = EXCLUDED.repo,
    path = EXCLUDED.path,
    start_line = EXCLUDED.start_line,
    end_line = EXCLUDED.end_line,
    symbol = EXCLUDED.symbol,
    language = EXCLUDED.language,
    kind = EXCLUDED.kind,
    commit_sha = EXCLUDED.commit_sha,
    source_url = EXCLUDED.source_url,
    file_hash = EXCLUDED.file_hash,
    token_count = EXCLUDED.token_count,
    text = EXCLUDED.text,
    updated_at = NOW()
"""


def resolve_db_url(db_url: str | None) -> str:
    return db_url or os.environ.get("DATABASE_URL") or DEFAULT_DB_URL


def get_db_connection(db_url: str | None = None):
    """Connect to Postgres database."""
    url = resolve_db_url(db_url)
    try:
        return psycopg.connect(url)
    except psycopg.OperationalError as e:
        print(f"Failed to connect to database: {e}", file=sys.stderr)
        print("Set DATABASE_URL or pass --db-url (Supabase direct URI with sslmode=require).", file=sys.stderr)
        sys.exit(1)


def _row(chunk: dict) -> dict | None:
    for field in REQUIRED:
        if field not in chunk:
            return None
    return {
        "id": chunk["id"],
        "repo": chunk["repo"],
        "path": chunk["path"],
        "start_line": chunk["start_line"],
        "end_line": chunk["end_line"],
        "symbol": chunk.get("symbol"),
        "language": chunk["language"],
        "kind": chunk["kind"],
        "commit_sha": chunk["commit_sha"],
        "source_url": chunk["source_url"],
        "file_hash": chunk["file_hash"],
        "token_count": chunk["token_count"],
        "text": chunk["text"],
    }


def load_chunks(
    jsonl_path: Path,
    incremental: bool = False,
    db_url: str | None = None,
    batch_size: int = 200,
):
    """Stream JSONL into Postgres with periodic commits."""
    if not jsonl_path.exists():
        print(f"File not found: {jsonl_path}", file=sys.stderr)
        sys.exit(1)
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    conn = get_db_connection(db_url)
    inserted = 0
    skipped = 0
    batch: list[dict] = []

    try:
        with conn.cursor() as cur:
            if not incremental:
                print("Clearing existing chunks...", flush=True)
                cur.execute("DELETE FROM chunks")
                conn.commit()

            # Trigger still fills text_search; keep it for correctness.
            print(f"Streaming {jsonl_path} (commit every {batch_size})...", flush=True)
            with jsonl_path.open() as f:
                for line_num, line in enumerate(f, 1):
                    if not line.strip():
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError as e:
                        print(f"Skipping invalid JSON on line {line_num}: {e}", flush=True)
                        skipped += 1
                        continue
                    row = _row(chunk)
                    if row is None:
                        print(f"Skipping chunk missing fields on line {line_num}", flush=True)
                        skipped += 1
                        continue
                    batch.append(row)
                    if len(batch) >= batch_size:
                        cur.executemany(INSERT_SQL, batch)
                        conn.commit()
                        inserted += len(batch)
                        batch.clear()
                        if inserted % (batch_size * 10) == 0:
                            print(f"loaded {inserted}", flush=True)

            if batch:
                cur.executemany(INSERT_SQL, batch)
                conn.commit()
                inserted += len(batch)
                batch.clear()

        print("Loading complete!", flush=True)
        print(f"  Inserted/upserted: {inserted}", flush=True)
        print(f"  Skipped: {skipped}", flush=True)

        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM chunks")
            total = cur.fetchone()[0]
            cur.execute(
                """
                SELECT repo, COUNT(*), AVG(token_count)::int
                FROM chunks
                GROUP BY repo
                ORDER BY COUNT(*) DESC
                LIMIT 15
                """
            )
            print(f"\nDatabase stats: {total} chunks", flush=True)
            print("Top repos:", flush=True)
            for row in cur.fetchall():
                print(f"  {row[0]}: {row[1]} chunks (avg {row[2]} tokens)", flush=True)
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description="Load chunks from JSONL into Postgres")
    parser.add_argument("jsonl_path", type=Path, help="Path to chunks JSONL file")
    parser.add_argument("--incremental", action="store_true", help="Do not delete existing chunks first")
    parser.add_argument("--db-url", default=None, help="Database URL (default: DATABASE_URL or local adhd_rag)")
    parser.add_argument("--batch-size", type=int, default=200, help="Rows per commit (default: 200)")
    args = parser.parse_args()
    load_chunks(args.jsonl_path, args.incremental, args.db_url, args.batch_size)


if __name__ == "__main__":
    main()
