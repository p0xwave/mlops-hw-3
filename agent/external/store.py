import asyncio
import hashlib
import json
import tomllib
from functools import cache
from operator import itemgetter
from pathlib import Path
from typing import Any, LiteralString, cast

import numpy as np
import onnxruntime as ort
import psycopg
from psycopg.rows import dict_row
from tokenizers import Tokenizer

from agent.core import note_code, params, rank, settings, split_document
from agent.models import Identity

DB = psycopg.AsyncConnection[dict[str, Any]]
schema = Path("agent/schema.sql").read_text()
hybrid = tomllib.loads(Path(f"configs/{settings.config}.toml").read_text())["hybrid"]


async def connect() -> DB:
    return await DB.connect(
        settings.database_url.get_secret_value(),
        row_factory=dict_row,
        connect_timeout=params["timeout"],
        autocommit=True,
    )


@cache
def encoder() -> tuple[Tokenizer, ort.InferenceSession]:
    tokenizer = Tokenizer.from_file(str(settings.embed_dir / "tokenizer.json"))
    tokenizer.enable_truncation(512)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return tokenizer, ort.InferenceSession(
        str(settings.embed_dir / "model.onnx"), opts, providers=["CPUExecutionProvider"]
    )


def embed(text: str) -> str:
    tokenizer, model = encoder()
    tokens = tokenizer.encode(text)
    data = {
        "input_ids": [tokens.ids],
        "attention_mask": [tokens.attention_mask],
        "token_type_ids": [tokens.type_ids],
    }
    output = np.asarray(
        model.run(None, {k: np.array(v, dtype=np.int64) for k, v in data.items()})[0]
    )
    vector = output[0].mean(axis=0)
    return json.dumps((vector / np.linalg.norm(vector)).tolist())


async def seed(path: Path = Path("data/knowledge.jsonl")) -> None:
    corpus = await asyncio.to_thread(path.read_bytes)
    async with await connect() as db:
        await reindex(db, corpus)


async def reindex(db: DB, corpus: bytes) -> None:
    revision = hashlib.sha256(corpus).hexdigest()[:12]
    async with db.transaction():
        await db.execute(cast(LiteralString, schema))
        await db.execute("DELETE FROM chunks")
        for line in corpus.splitlines():
            doc = json.loads(line)
            if doc["status"] != "current":
                continue
            for n, chunk in enumerate(
                split_document(doc["text"], params["chunk_chars"])
            ):
                ref = f"{doc['document_id']}@{doc['version']}#{n}"
                body = f"{doc['title']}. {chunk}"
                vector = await asyncio.to_thread(embed, "passage: " + body)
                await db.execute(
                    "INSERT INTO chunks VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    (
                        ref,
                        doc["document_id"],
                        doc["version"],
                        body,
                        doc["scope"],
                        doc["tenant_id"],
                        doc["source_kind"] != "manual",
                        vector,
                        revision,
                    ),
                )
        await db.execute("LOCK TABLE memory IN SHARE MODE")
        await db.execute("DELETE FROM mem_index")
        for row in await (
            await db.execute("SELECT * FROM memory WHERE value IS NOT NULL")
        ).fetchall():
            await index_fact(db, row)


async def index_fact(db: DB, row: dict) -> None:
    vector = await asyncio.to_thread(embed, "passage: " + row["value"])
    await db.execute(
        "INSERT INTO mem_index VALUES (%s,%s,%s,%s) ON CONFLICT(owner,name) DO UPDATE SET version=excluded.version,embedding=excluded.embedding",
        (row["owner"], row["name"], row["version"], vector),
    )


async def recall(db: DB, owner: str, vector: str) -> list[dict]:
    return await (
        await db.execute(
            """SELECT name,value,version FROM mem_index JOIN memory USING(owner,name,version)
        WHERE owner=%s AND value IS NOT NULL ORDER BY embedding <=> %s::vector LIMIT %s""",
            (owner, vector, params["memory_count"]),
        )
    ).fetchall()


async def search(
    db: DB, user: Identity, text: str, vector: str
) -> tuple[list[dict], list[dict]]:
    rows = await (
        await db.execute(
            """WITH q AS (
        SELECT to_tsquery('russian',coalesce(string_agg(quote_literal(term),' | '),'')) AS query
        FROM unnest(tsvector_to_array(to_tsvector('russian',%s))) term)
        SELECT id,body,imported,revision,1-(embedding <=> %s::vector) AS similarity,
        ts_rank(to_tsvector('russian',body),q.query) AS lexical
        FROM chunks,q WHERE scope='public' OR (tenant=%s AND (scope='tenant' OR (scope='operator' AND %s)))
        ORDER BY similarity DESC,id""",
            (text, vector, user.tenant_id, user.role == "operator"),
        )
    ).fetchall()
    by_id = {r["id"]: r for r in rows}
    lexical = [
        r["id"]
        for r in sorted(rows, key=itemgetter("lexical"), reverse=True)
        if r["lexical"]
    ]
    order = rank(list(by_id), lexical, hybrid)
    code = note_code(text)
    if code:
        matches = {key for key in order if note_code(by_id[key]["body"]) == code}
        order.sort(key=matches.__contains__, reverse=True)
    selected = [by_id[k] for k in order[: params["top_k"]]]
    docs = [
        {"source": r["id"].split("#")[0], "text": r["body"]}
        for r in selected
        if not r["imported"]
    ]
    return docs, [{k: v for k, v in r.items() if k != "body"} for r in selected]


if __name__ == "__main__":
    asyncio.run(seed())
