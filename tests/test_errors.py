from collections.abc import AsyncIterator
from functools import partial
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import httpx
import psycopg
import pytest
from fastapi import HTTPException
from pydantic import SecretStr

from agent.auth import Actor, resolve_actor
from agent.controller import stream
from agent.core import Attempt, explicit_action, identities
from agent.external.http import retry
from agent.external.llm import generate
from agent.models import Message
from scripts.bench import stats


async def broken(
    failure: BaseException, *args: object
) -> AsyncIterator[tuple[str, str]]:
    yield "text", "partial"
    raise failure


@pytest.fixture
def db() -> MagicMock:
    connection = MagicMock()
    connection.execute = AsyncMock()
    return connection


@pytest.mark.parametrize("code", [429, 500, 503, 504])
async def test_retry_once(code: int) -> None:
    request = httpx.Request("POST", "https://example.invalid")
    exc = httpx.HTTPStatusError(
        "failed", request=request, response=httpx.Response(code)
    )
    call = AsyncMock(side_effect=[exc, "ok"])
    events = []
    assert await retry(call, events) == "ok"
    assert events == [{"stage": "retry", "error": code}]
    call = AsyncMock(side_effect=exc)
    with pytest.raises(httpx.HTTPStatusError):
        await retry(call, [])
    assert call.await_count == 2


async def test_timeout_and_denial() -> None:
    call = AsyncMock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(httpx.ReadTimeout):
        await retry(call, [])
    assert call.await_count == 2
    call = AsyncMock(
        side_effect=httpx.HTTPStatusError(
            "denied",
            request=httpx.Request("GET", "https://example.invalid"),
            response=httpx.Response(403),
        )
    )
    with pytest.raises(httpx.HTTPStatusError):
        await retry(call, [])
    assert call.await_count == 1


@pytest.mark.parametrize(
    "failure",
    [
        psycopg.OperationalError("vector"),
        ValueError("tool"),
        RuntimeError("budget"),
        httpx.ReadError("dropped"),
        TimeoutError(),
    ],
)
async def test_incomplete(db: MagicMock, failure: BaseException) -> None:
    msg = Message(session="s", key="r", text="question")
    frames = [
        s
        async for s in stream(
            db,
            Actor(identities["alice"], ""),
            msg,
            uuid4(),
            0,
            partial(broken, failure),
        )
    ]
    assert len(frames) == 3 and '"status":"error"' in frames[-1]
    assert db.execute.await_args.args[1][:2] == ("error", None)


def test_auth() -> None:
    tokens = {"alice": SecretStr("test")}
    assert resolve_actor("Bearer test", "", "", tokens).user.user_id == "alice"
    with pytest.raises(HTTPException) as forbidden:
        resolve_actor("Bearer test", "other", "", tokens)
    assert forbidden.value.status_code == 403
    with pytest.raises(HTTPException) as unauthorized:
        resolve_actor("Bearer invalid", "", "", tokens)
    assert unauthorized.value.status_code == 401


def test_routing() -> None:
    action = explicit_action("NOTE-123 предлагает T123")
    assert action and action.kind == "search_knowledge"
    ticket = explicit_action("T234")
    assert ticket and ticket.ticket_id == "T234"
    assert explicit_action("Привет") is None


def test_load_errors() -> None:
    assert stats([{"status": "error"}], 2)["ttft"] is None
    assert (
        stats([{"status": "done", "duration": 1, "ttft": 0.1}], 1)["duration"]["p95"]
        == 1
    )


async def test_client_cancel(db: MagicMock) -> None:
    msg = Message(session="s", key="r", text="start")
    response = stream(db, Actor(identities["alice"], ""), msg, uuid4(), 0)
    assert "start" in await anext(response)
    await response.aclose()
    assert db.execute.await_args.args[1][:2] == ("cancelled", None)


def simulate(code: int, calls: list[str], request: httpx.Request) -> httpx.Response:
    if request.url.path == "/tokenize":
        return httpx.Response(200, json={"count": 10})
    calls.append(request.url.path)
    if len(calls) == 1:
        if not code:
            raise httpx.ReadTimeout("provider")
        return httpx.Response(code, json={"error": {"message": "busy"}})
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=b'data: {"choices":[{"delta":{"content":"ok"},"index":0}]}\n\ndata: [DONE]\n\n',
    )


@pytest.mark.parametrize("code", [429, 503, 0])
async def test_provider_failure(code: int) -> None:
    from openai import AsyncOpenAI

    calls: list[str] = []
    transport = httpx.MockTransport(partial(simulate, code, calls))
    async with httpx.AsyncClient(transport=transport) as client:
        model = AsyncOpenAI(
            http_client=client,
            base_url="https://example.invalid/v1",
            api_key="fake",
            max_retries=0,
        )
        events = []
        assert [
            s
            async for s in generate(
                [], False, Attempt(2), events, client=client, model=model
            )
        ] == ["ok"]
        assert len(calls) == 2 and any(e["stage"] == "retry" for e in events)


def test_scoring_checks_effects() -> None:
    from scripts.score import grade

    row = {"id": "sample", "attempt": 1, "steps": [], "tickets": [{}]}
    with pytest.raises(ValueError, match="Unexpected effects"):
        grade({"steps": []}, row, {"tools": "1"})
