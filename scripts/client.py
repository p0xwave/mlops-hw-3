import argparse
import asyncio
import json
import sys
from collections.abc import Callable
from time import perf_counter
from uuid import uuid4

import httpx

from agent.core import params, settings


def headers(user: str, space: str = "") -> dict[str, str]:
    result = {"Authorization": "Bearer " + settings.tokens[user].get_secret_value()}
    if space:
        result.update(
            {"X-Internal": settings.internal_key.get_secret_value(), "X-Space": space}
        )
    return result


async def message(
    client: httpx.AsyncClient,
    auth: dict,
    session: str,
    text: str,
    write: Callable[[str], object] | None = None,
    key: str = "",
) -> dict:
    start = perf_counter()
    result: dict = {"answer": "", "ttft": None}
    async with client.stream(
        "POST",
        "/chat",
        headers=auth,
        json={"session": session, "text": text, "key": key or uuid4().hex},
    ) as response:
        response.raise_for_status()
        kind = ""
        async for line in response.aiter_lines():
            if line.startswith("event: "):
                kind = line[7:]
            if not line.startswith("data: "):
                continue
            value = json.loads(line[6:])
            if kind == "text":
                if value.strip() and result["ttft"] is None:
                    result["ttft"] = perf_counter() - start
                result["answer"] += value
                if write:
                    write(value)
            elif kind == "end":
                result.update(value)
            else:
                result[kind] = value
    result["duration"] = perf_counter() - start
    result.setdefault("status", "error")
    return result


def display(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["ask", "confirm", "remember", "forget"])
    parser.add_argument("value")
    parser.add_argument("--user", default="alice")
    parser.add_argument("--session", default="main")
    parser.add_argument("--name", default="preference")
    parser.add_argument("--key", default="")
    args = parser.parse_args()
    auth = headers(args.user)
    async with httpx.AsyncClient(
        base_url=settings.api_url, timeout=params["deadline"] + 5, trust_env=False
    ) as client:
        if args.operation == "ask":
            result = await message(
                client, auth, args.session, args.value, display, args.key
            )
            del result["answer"]
            sys.stdout.write(f"\n{result}\n")
            return
        if args.operation == "confirm":
            response = await client.post(
                f"/confirm/{args.value}",
                headers=auth,
                json={"key": args.key or args.value},
            )
        elif args.operation == "remember":
            response = await client.put(
                f"/memory/{args.name}", headers=auth, json={"value": args.value}
            )
        else:
            response = await client.delete(f"/memory/{args.value}", headers=auth)
        response.raise_for_status()
        sys.stdout.write(response.text + "\n")


if __name__ == "__main__":
    asyncio.run(main())
