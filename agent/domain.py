from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, Header, HTTPException
from psycopg.types.json import Jsonb

from agent.auth import Auth, trusted
from agent.core import state, visible
from agent.external.store import connect
from agent.models import Account, Action, Create, Status, Ticket

app = FastAPI()


@app.get("/health")
async def health() -> bool:
    async with await connect() as db:
        await db.execute("SELECT 1")
    return True


@app.post("/read")
async def read(action: Action, actor: Auth) -> Account | Status | Ticket:
    user = actor.user
    account = next(a for a in state["accounts"] if a["tenant_id"] == user.tenant_id)
    if action.kind == "get_account":
        return Account(**account)
    if action.kind == "get_service_status":
        for row in state["service_statuses"]:
            if (
                row["region"] == account["region"]
                and row["service_id"] == action.service_id
            ):
                return Status(**row)
    if action.kind == "get_ticket":
        async with await connect() as db:
            found = await (
                await db.execute(
                    """SELECT payload FROM tickets JOIN proposals ON proposal=id
                WHERE split_part(owner,':',1)=%s AND payload->>'ticket_id'=%s""",
                    (actor.space, action.ticket_id),
                )
            ).fetchall()
        for ticket in state["tickets"] + [r["payload"] for r in found]:
            if ticket["ticket_id"] == action.ticket_id and visible(
                user, ticket["tenant_id"], "ticket", ticket["user_id"]
            ):
                return Ticket(**ticket)
    raise HTTPException(404, "Нет доступа или данных")


@app.post("/create")
async def create(
    request: Create,
    actor: Auth,
    x_internal: str = Header(),
    x_fault: Literal["", "lost_write_response_once"] = Header(default=""),
) -> Ticket:
    if not trusted(x_internal):
        raise HTTPException(403)
    async with await connect() as db, db.transaction():
        proposal = await (
            await db.execute(
                "SELECT body FROM proposals WHERE id=%s AND owner=%s AND confirm_key=%s FOR UPDATE",
                (request.proposal, actor.owner, request.key),
            )
        ).fetchone()
        if not proposal:
            raise HTTPException(409)
        row = await (
            await db.execute(
                "SELECT payload FROM tickets WHERE proposal=%s", (request.proposal,)
            )
        ).fetchone()
        if row:
            return Ticket(**row["payload"])
        result = Ticket(
            ticket_id="T" + uuid4().hex.upper(),
            tenant_id=actor.user.tenant_id,
            user_id=actor.user.user_id,
            description=proposal["body"],
            subject=proposal["body"][:80],
            status="open",
            priority="P3",
            service_id="support",
        )
        await db.execute(
            "INSERT INTO tickets VALUES (%s,%s)",
            (request.proposal, Jsonb(result.model_dump())),
        )
    if x_fault and actor.space:
        raise HTTPException(504, "Ответ потерян после записи")
    return result
