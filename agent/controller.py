import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing
from time import perf_counter
from typing import Literal
from uuid import UUID, uuid4

import anyio
import httpx
import openai
import psycopg
from fastapi import Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from psycopg.types.json import Jsonb

from agent.auth import Actor, Auth
from agent.core import params, settings
from agent.engine import RunAgent, agent, slots
from agent.external.http import encode, http
from agent.external.store import DB, connect, index_fact
from agent.external.tools import remote
from agent.external.tracing import phase, tracer
from agent.models import Confirmation, Fact, Message, Name


async def health() -> dict:
    async with await connect() as db:
        await db.execute("SELECT '[1]'::vector")
    (await http.get(settings.tools_url + "/health")).raise_for_status()
    try:
        response = await http.get(settings.llm_url + "/models")
        ready = response.is_success and any(
            r["id"] == params["model"] for r in response.json()["data"]
        )
    except httpx.HTTPError:
        ready = False
    return {"db": True, "tools": True, "llm": ready, "config": settings.config}


async def save(name: Name, fact: Fact, actor: Auth) -> dict:
    async with await connect() as db, db.transaction():
        row = await (
            await db.execute(
                """INSERT INTO memory(owner,name,value,version) VALUES(%s,%s,%s,1) ON CONFLICT(owner,name)
        DO UPDATE SET value=excluded.value, version=memory.version+1,changed=now() RETURNING *""",
                (actor.owner, name, fact.value),
            )
        ).fetchone()
        assert row
        await index_fact(db, row)
        return {"name": name, "version": row["version"]}


async def forget(name: Name, actor: Auth) -> dict:
    async with await connect() as db:
        await db.execute(
            "UPDATE memory SET changed=now(),value=NULL,version=version+1 WHERE owner=%s AND name=%s AND value IS NOT NULL",
            (actor.owner, name),
        )
    return {"deleted": name}


async def confirm(
    proposal: UUID,
    body: Confirmation,
    actor: Auth,
    x_fault: Literal["", "lost_write_response_once"] = Header(default=""),
) -> dict:
    log: list[dict] = []
    with tracer.start_as_current_span("confirm", record_exception=False) as span:
        try:
            async with await connect() as db:
                row = await (
                    await db.execute(
                        """UPDATE proposals SET confirm_key=%s WHERE owner=%s AND id=%s
                    AND ((active AND confirm_key IS NULL) OR confirm_key=%s) RETURNING id""",
                        (body.key, actor.owner, proposal, body.key),
                    )
                ).fetchone()
                if not row:
                    raise HTTPException(409, "Предложение недоступно или изменено")
        except psycopg.errors.UniqueViolation as exc:
            raise HTTPException(409) from exc
        try:
            async with asyncio.timeout(params["deadline"]):
                ticket = await remote(
                    {"proposal": str(proposal), "key": body.key}, actor, log, x_fault
                )
        except (httpx.HTTPError, TimeoutError) as exc:
            raise HTTPException(
                503, "Статус записи неизвестен. Повторите с тем же ключом."
            ) from exc
        return {
            "ticket_id": ticket["ticket_id"],
            "trace_id": f"{span.get_span_context().trace_id:032x}",
            "events": [r["stage"] for r in log],
            "durations": [r["seconds"] for r in log if "seconds" in r],
        }


def sse(kind: str, value: object) -> str:
    return f"event: {kind}\ndata: {encode(value)}\n\n"


async def persist(
    db: DB,
    actor: Actor,
    msg: Message,
    rid: UUID,
    status: str,
    answer: str,
    proposal: str,
    trace: dict,
) -> None:
    async with db.transaction():
        if proposal and status == "done":
            await db.execute(
                "UPDATE proposals SET active=false WHERE owner=%s AND session=%s",
                (actor.owner, msg.session),
            )
            await db.execute(
                "INSERT INTO proposals VALUES(%s,%s,%s,%s,true,NULL)",
                (rid, actor.owner, msg.session, proposal),
            )
        await db.execute(
            "UPDATE turns SET status=%s,answer=%s,trace=%s WHERE id=%s",
            (status, answer if status == "done" else None, Jsonb(trace), rid),
        )


async def stream(
    db: DB,
    actor: Actor,
    msg: Message,
    rid: UUID,
    start: float,
    run_agent: RunAgent = agent,
) -> AsyncGenerator[str]:
    log: list[dict] = []
    text = ""
    proposal = ""
    status = "cancelled"
    with tracer.start_as_current_span("chat", record_exception=False) as span:
        trace = {
            "request_id": str(rid),
            "trace_id": f"{span.get_span_context().trace_id:032x}",
            "events": log,
            "config": settings.config,
            "revision": settings.revision,
        }
        span.set_attribute("request.id", str(rid))
        span.set_attribute("config", settings.config)
        try:
            yield sse("start", str(rid))
            async with asyncio.timeout(params["deadline"]), slots:
                with phase(log, "stream"):
                    async for kind, part in run_agent(
                        db, actor, msg.session, msg.text, log
                    ):
                        if kind == "proposal":
                            proposal = part
                            yield sse(kind, str(rid))
                        else:
                            text += part
                            if part.strip():
                                trace.setdefault("ttft", perf_counter() - start)
                            yield sse(kind, part)
                if not text.strip():
                    raise ValueError("empty")
                status = "done"
        except (
            httpx.HTTPError,
            openai.APIError,
            ValueError,
            RuntimeError,
            TimeoutError,
            psycopg.Error,
            StopAsyncIteration,
        ) as exc:
            trace["error"] = (
                str(exc)
                if isinstance(exc, RuntimeError)
                and str(exc) in ("budget", "input_limit", "output_limit")
                else type(exc).__name__
            )
            status = "error"
        finally:
            trace["duration"] = perf_counter() - start
            trace["status"] = status
            trace["gpu_rub_standalone_estimate"] = (
                trace["duration"] * params["hourly_rub"] / 3600
            )
            span.set_attribute("result", status)
            if not actor.space:
                for item in log:
                    item.pop("context", None)
                    item.pop("result", None)
            with anyio.CancelScope(shield=True), phase([], "persist"):
                await persist(db, actor, msg, rid, status, text, proposal, trace)
        yield sse("end", {"status": status, "error": trace.get("error")})


async def chat(msg: Message, actor: Auth, request: Request) -> StreamingResponse:
    start = perf_counter()
    db = await connect()
    created = None
    try:
        lock = await (
            await db.execute(
                "SELECT pg_try_advisory_lock(hashtextextended(%s,0)) AS ok",
                (actor.owner + ":" + msg.session,),
            )
        ).fetchone()
        if not lock or not lock["ok"]:
            raise HTTPException(409, "Диалог занят")
        rid = uuid4()
        created = await (
            await db.execute(
                """INSERT INTO turns(id,owner,session,key,question,status,config) VALUES(%s,%s,%s,%s,%s,'running',%s)
            ON CONFLICT DO NOTHING RETURNING id""",
                (rid, actor.owner, msg.session, msg.key, msg.text, settings.config),
            )
        ).fetchone()
        if not created:
            old = await (
                await db.execute(
                    """SELECT *, EXISTS(SELECT 1 FROM proposals p WHERE p.id=turns.id AND active) AS proposed
                    FROM turns WHERE owner=%s AND key=%s""",
                    (actor.owner, msg.key),
                )
            ).fetchone()
            if (
                not old
                or old["question"] != msg.text
                or old["session"] != msg.session
                or old["status"] != "done"
            ):
                raise HTTPException(409)
            chunks = [
                sse("start", str(old["id"])),
                sse("text", old["answer"]),
                sse("end", {"status": "done", "replay": True}),
            ]
            if old["proposed"]:
                chunks.insert(1, sse("proposal", str(old["id"])))
            return StreamingResponse(iter(chunks), media_type="text/event-stream")

        response = stream(db, actor, msg, rid, start, request.app.state.run_agent)
        return StreamingResponse(events(db, response), media_type="text/event-stream")
    finally:
        if not created:
            await db.close()


async def events(db: DB, response: AsyncGenerator[str]) -> AsyncGenerator[str]:
    try:
        async with aclosing(response):
            async for part in response:
                yield part
    finally:
        with anyio.CancelScope(shield=True):
            await db.close()
