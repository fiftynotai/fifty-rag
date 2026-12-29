"""``PostgresStore``: vectors in PostgreSQL with the ``pgvector`` extension.

Requires the ``postgres`` extra: ``pip install 'fifty-rag[postgres]'``. Use it when several
servers share one collection, or when you already run PostgreSQL.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Sequence
from typing import Any, Final, TypeVar

from fifty_rag.errors import VectorStoreError
from fifty_rag.store.filters import RANGE_OPS, Where, parse_where
from fifty_rag.store.keywords import BM25_B, BM25_K1, idf, tokenize
from fifty_rag.store.models import EmbeddingRecord, StoredChunk, StoreHit

_T = TypeVar("_T")

# pgvector can index up to 2000 dimensions as `vector` and up to 4000 as `halfvec`.
_MAX_VECTOR_DIM: Final[int] = 2000
_MAX_HALFVEC_DIM: Final[int] = 4000
_LARGE_TABLE: Final[int] = 1000
_SQL_OPS: Final = {"$gt": ">", "$gte": ">=", "$lt": "<", "$lte": "<="}


class PostgresStore:
    """A :class:`~fifty_rag.store.protocol.VectorStore` over one PostgreSQL table.

    The table, its indexes and the ``vector`` extension are created on the first write.
    Creating the extension may need an administrator: run ``CREATE EXTENSION vector`` once
    beforehand if your user cannot.

    Args:
        url: Connection string, e.g. ``postgresql://user:password@host/database``.
        table: Table name. Use one per corpus.
        max_connections: Most connections this store opens at a time.
    """

    def __init__(self, url: str, *, table: str = "fifty_rag", max_connections: int = 10) -> None:
        try:
            from psycopg import sql
            from psycopg_pool import ConnectionPool
        except ImportError as exc:
            raise VectorStoreError(
                "PostgresStore needs psycopg: pip install 'fifty-rag[postgres]'",
                context={"wrapped": type(exc).__name__},
            ) from exc
        self._sql = sql
        self._name = table
        self._table = sql.Identifier(table)
        self._dim: int | None = None
        self._pool = ConnectionPool(
            url, min_size=0, max_size=max_connections, timeout=15, open=True
        )
        # Otherwise its threads complain when the program ends without close().
        weakref.finalize(self, self._pool.close)

    def __repr__(self) -> str:
        return f"PostgresStore(table={self._name!r})"

    def close(self) -> None:
        """Close the connections."""
        self._pool.close()

    def upsert(self, records: Sequence[EmbeddingRecord]) -> int:
        """Insert records, replacing any with the same id. All of them are stored or none."""
        if not records:
            return 0
        from psycopg.types.json import Jsonb

        dim = len(records[0].embedding)
        rows = []
        for r in records:
            tokens = r.tokens
            rows.append(
                (r.id, _vector(r.embedding), r.document, Jsonb(r.metadata), tokens, len(tokens))
            )
        insert = self._format(
            "INSERT INTO {t} (id, embedding, document, metadata, terms, n_terms) "
            "VALUES (%s, %s::vector, %s, %s, %s, %s) ON CONFLICT (id) DO UPDATE SET "
            "embedding = EXCLUDED.embedding, document = EXCLUDED.document, "
            "metadata = EXCLUDED.metadata, terms = EXCLUDED.terms, n_terms = EXCLUDED.n_terms"
        )

        def run(conn: Any) -> None:
            if self._stored_dim(conn) is None:
                self._create(conn, dim)
            with conn.cursor() as cursor:
                cursor.executemany(insert, rows)

        self._run("upsert", run)
        return len(records)

    def query(
        self, vector: Sequence[float], *, k: int, where: Where | None = None
    ) -> list[StoreHit]:
        """Return up to ``k`` matching records, most similar first."""
        condition, params = self._where(where)

        def run(conn: Any) -> list[StoreHit]:
            dim = self._stored_dim(conn)
            if dim is None:
                return []
            kind = "vector" if dim <= _MAX_VECTOR_DIM else "halfvec"
            distance = f"embedding::{kind}({dim}) <=> %s::{kind}({dim})"
            # Look at enough candidates for k, and keep going when a filter rejects them.
            conn.execute(
                "SELECT set_config('hnsw.ef_search', %s, true)", [str(min(1000, max(40, k)))]
            )
            if self._can_keep_scanning(conn):
                conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
            elif where or k > 1000:
                # Before pgvector 0.8 the index could return too few rows: read the table.
                conn.execute("SET LOCAL enable_indexscan = off")
            text = _vector(vector)
            rows = conn.execute(
                self._format(f"SELECT id, document, metadata, 1 - ({distance}) FROM {{t}} WHERE ")
                + condition
                + self._sql.SQL(f" ORDER BY {distance} LIMIT %s"),
                [text, *params, text, k],
            ).fetchall()
            return [
                # The similarity to an all-zero vector is NaN: call it no match.
                StoreHit(id=i, document=d, metadata=m, score=min(1.0, s) if s > 0 else 0.0)
                for i, d, m, s in rows
            ]

        return self._run("query", run)

    def keyword_search(self, query: str, *, k: int, where: Where | None = None) -> list[StoreHit]:
        """Return up to ``k`` matching records that share a word with ``query``, best first."""
        condition, params = self._where(where)
        terms = sorted(set(tokenize(query)))
        if not terms:
            return []

        def run(conn: Any) -> list[StoreHit]:
            if self._stored_dim(conn) is None:
                return []
            total, average = conn.execute(
                self._format("SELECT count(*), avg(n_terms)::float8 FROM {t} WHERE ") + condition,
                params,
            ).fetchone()
            containing = conn.execute(
                self._format("SELECT (SELECT count(*) FROM {t} WHERE terms @> ARRAY[term] AND ")
                + condition
                + self._sql.SQL(") FROM unnest(%s::text[]) WITH ORDINALITY q(term, n) ORDER BY n"),
                [*params, terms],
            ).fetchall()
            counts = [n for (n,) in containing]
            weights = [idf(total, n) for n in counts]
            # Reading every row because of a word like "the" is slow and finds nothing useful.
            required = terms
            if total > _LARGE_TABLE:
                required = [t for t, n in zip(terms, counts, strict=True) if n < total / 5] or terms
            rows = conn.execute(
                self._format(
                    "SELECT id, document, metadata, s.score FROM {t} CROSS JOIN LATERAL ("
                    " SELECT sum(q.weight * x.n * (%s + 1) / (x.n + %s * (1 - %s + %s * n_terms / %s)))"
                    "  AS score FROM unnest(%s::text[], %s::float8[]) q(term, weight)"
                    " CROSS JOIN LATERAL"
                    "  (SELECT cardinality(array_positions(terms, q.term))::float8 AS n) x"
                    ") s WHERE terms && %s::text[] AND "
                )
                + condition
                + self._sql.SQL(" ORDER BY s.score DESC, id LIMIT %s"),
                [
                    *(BM25_K1, BM25_K1, BM25_B, BM25_B, average or 1.0),
                    terms,
                    weights,
                    required,
                    *params,
                    k,
                ],
            ).fetchall()
            return [StoreHit(id=i, document=d, metadata=m, score=s) for i, d, m, s in rows]

        return self._run("keyword_search", run)

    def get(self, where: Where | None = None, *, limit: int | None = None) -> list[StoredChunk]:
        """Return the matching records."""
        rows = self._select("id, document, metadata", where, limit)
        return [StoredChunk(id=i, document=d, metadata=m) for i, d, m in rows]

    def ids(self, where: Where | None = None) -> list[str]:
        """Return the ids of all matching records."""
        return [row[0] for row in self._select("id", where)]

    def delete(self, ids: Sequence[str]) -> None:
        """Delete records by id. Unknown ids are ignored."""

        def run(conn: Any) -> None:
            if self._stored_dim(conn) is not None:
                conn.execute(self._format("DELETE FROM {t} WHERE id = ANY(%s)"), [list(ids)])

        if ids:
            self._run("delete", run)

    def count(self) -> int:
        """Return how many records are stored."""
        return int((self._select("count(*)", None) or [(0,)])[0][0])

    def _select(
        self, columns: str, where: Where | None, limit: int | None = None
    ) -> list[tuple[Any, ...]]:
        condition, params = self._where(where)
        query = self._format(f"SELECT {columns} FROM {{t}} WHERE ") + condition
        query += self._sql.SQL(" LIMIT %s")

        def run(conn: Any) -> list[tuple[Any, ...]]:
            if self._stored_dim(conn) is None:
                return []
            return list(conn.execute(query, [*params, limit]).fetchall())

        return self._run("select", run)

    def _format(self, text: str) -> Any:
        return self._sql.SQL(text).format(t=self._table)

    def _where(self, where: Where | None) -> tuple[Any, list[Any]]:
        from psycopg.types.json import Jsonb

        parts, params = ["true"], []
        for key, op, value in parse_where(where):
            if op in RANGE_OPS:
                parts.append(
                    "CASE WHEN jsonb_typeof(metadata -> %s) = 'number' "
                    f"THEN (metadata ->> %s)::numeric {_SQL_OPS[op]} %s ELSE false END"
                )
                params += [key, key, value]
            else:
                # Containment can use the index on metadata.
                options = value if op == "$in" else [value]
                parts.append("(" + " OR ".join(["metadata @> %s"] * len(options)) + ")")
                params += [Jsonb({key: option}) for option in options]
        return self._sql.SQL(" AND ".join(parts)), params

    def _stored_dim(self, conn: Any) -> int | None:
        """Return the table's vector size, or ``None`` if there is no table yet."""
        if self._dim is None:
            row = conn.execute(
                "SELECT atttypmod FROM pg_attribute "
                "WHERE attrelid = to_regclass(%s) AND attname = 'embedding' AND NOT attisdropped",
                [self._table.as_string(conn)],
            ).fetchone()
            self._dim = row[0] if row else None
        return self._dim

    @staticmethod
    def _can_keep_scanning(conn: Any) -> bool:
        row = conn.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
        return tuple(int(n) for n in row[0].split(".")[:2]) >= (0, 8)

    def _create(self, conn: Any, dim: int) -> None:
        # Two processes may write first at the same time: the lock makes one wait.
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", [f"fifty_rag:{self._name}"])
        if self._stored_dim(conn) is not None:
            return
        if not conn.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector'").fetchone():
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(
            self._format(
                f"CREATE TABLE {{t}} (id text PRIMARY KEY, embedding vector({dim}) NOT NULL, "
                "document text NOT NULL, metadata jsonb NOT NULL, terms text[] NOT NULL, "
                "n_terms integer NOT NULL)"
            )
        )
        conn.execute(self._format("CREATE INDEX ON {t} USING gin (metadata jsonb_path_ops)"))
        conn.execute(self._format("CREATE INDEX ON {t} USING gin (terms)"))
        if dim <= _MAX_HALFVEC_DIM:
            kind = "vector" if dim <= _MAX_VECTOR_DIM else "halfvec"
            conn.execute(
                self._format(
                    f"CREATE INDEX ON {{t}} USING hnsw "
                    f"((embedding::{kind}({dim})) {kind}_cosine_ops)"
                )
            )

    def _run(self, action: str, fn: Callable[[Any], _T]) -> _T:
        known = self._dim
        try:
            with self._pool.connection() as conn:
                return fn(conn)
        except Exception as exc:  # psycopg and its pool raise unrelated types
            self._dim = known  # a rolled back CREATE TABLE left nothing behind
            raise VectorStoreError(
                f"PostgreSQL {action} on {self._name!r} failed: {type(exc).__name__}",
                context={"table": self._name, "action": action, "wrapped": type(exc).__name__},
            ) from exc


def _vector(values: Sequence[float]) -> str:
    return "[" + ",".join(map(repr, map(float, values))) + "]"


__all__ = ["PostgresStore"]
