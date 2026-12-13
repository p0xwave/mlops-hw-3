import asyncio
import json
import sys
from collections.abc import AsyncIterator
from functools import partial
from uuid import uuid4

import httpx
from psycopg import sql

from agent.app import create_app
from agent.core import identities, settings
from agent.engine import agent
from agent.external.store import connect, embed, recall, reindex, search
from scripts.bench import evidence
from scripts.client import headers, message


async def fake(*args: object) -> AsyncIterator[str]:
    yield '{"kind":"draft"}'


async def update_index() -> None:
    schema = "demo_" + uuid4().hex
    async with await connect() as db, db.transaction(force_rollback=True):
        await db.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        await db.execute(
            sql.SQL("SET LOCAL search_path TO {},public").format(sql.Identifier(schema))
        )
        row = {
            "document_id": "demo",
            "status": "current",
            "scope": "public",
            "tenant_id": None,
            "source_kind": "manual",
            "title": "Демо",
        }
        vector = await asyncio.to_thread(embed, "query: лимит")
        for version in (1, 1, 2):
            row.update(version=version, text=f"Лимит {version} ГиБ")
            await reindex(db, json.dumps(row).encode())
            docs, _ = await search(db, identities["alice"], "лимит", vector)
            assert len(docs) == 1 and docs[0]["source"] == f"demo@{version}"


async def main() -> None:
    if not __debug__:
        raise RuntimeError("Assertions required")
    space = uuid4().hex
    alice = headers("alice", space)
    other = headers("boris", space)
    app = create_app(partial(agent, generate=fake))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=settings.api_url
    ) as client:
        result = await message(
            client, alice, "demo", "Подготовь обращение: проблема входа", key="one"
        )
        assert (
            await message(
                client,
                alice,
                "demo",
                "Подготовь обращение: проблема входа",
                key="one",
            )
        )["replay"]
        assert (
            await client.post(
                "/chat",
                headers=alice,
                json={"session": "demo", "key": "one", "text": "change"},
            )
        ).status_code == 409
        url = "/confirm/" + result["proposal"]
        assert (
            await client.post(url, headers=other, json={"key": "key"})
        ).status_code == 409
        assert not (await evidence(space))["tickets"]
        response = await client.post(
            url,
            headers={**alice, "X-Fault": "lost_write_response_once"},
            json={"key": "key"},
        )
        ticket = response.raise_for_status().json()
        assert "retry" in ticket["events"]
        again = await client.post(url, headers=alice, json={"key": "key"})
        assert (
            again.json()["ticket_id"] == ticket["ticket_id"]
            and len((await evidence(space))["tickets"]) == 1
        )
        denied = await message(client, other, "s", "Покажи " + ticket["ticket_id"])
        assert "Нет доступа" in denied["answer"]
        for value in ("old", "new"):
            (
                await client.put("/memory/color", headers=alice, json={"value": value})
            ).raise_for_status()
        vector = await asyncio.to_thread(embed, "query: color")
        async with await connect() as db:
            assert (await recall(db, space + ":alice", vector))[0]["value"] == "new"
            assert not await recall(db, space + ":boris", vector)
            (await client.delete("/memory/color", headers=alice)).raise_for_status()
            assert not await recall(db, space + ":alice", vector)
    await update_index()
    sys.stdout.write(
        "PASS access, confirmation, replay, lost response, memory, index 1 → 1 → 2\n"
    )


if __name__ == "__main__":
    asyncio.run(main())
