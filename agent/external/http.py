import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import openai

from agent.core import params

http = httpx.AsyncClient(timeout=params["timeout"], trust_env=False)


def encode(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


async def retry[T](call: Callable[[], Awaitable[T]], log: list[dict]) -> T:
    try:
        return await call()
    except (
        httpx.TransportError,
        openai.APIConnectionError,
        httpx.HTTPStatusError,
        openai.APIStatusError,
    ) as exc:
        code = (
            exc.response.status_code
            if isinstance(exc, (httpx.HTTPStatusError, openai.APIStatusError))
            else 0
        )
        if code and code != 429 and code < 500:
            raise
        log.append({"stage": "retry", "error": code or type(exc).__name__})
        await asyncio.sleep(params["backoff"])
        return await call()
