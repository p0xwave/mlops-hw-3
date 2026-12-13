import argparse
import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import UTC, datetime
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter
from uuid import uuid4

import httpx

from agent.core import params, settings
from agent.external.store import connect
from scripts.client import headers, message

RESULTS = Path(os.environ.get("RESULTS_DIR", "reports/results"))
BASE = f"http://127.0.0.1:{settings.eval_port}"


@asynccontextmanager
async def server(port: int = settings.eval_port) -> AsyncIterator[None]:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "uvicorn",
        "agent.app:app",
        "--port",
        str(port),
        "--no-access-log",
        "--log-level",
        "warning",
        env={**os.environ, "CONFIG": settings.config},
    )
    try:
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}", trust_env=False
        ) as client:
            for _ in range(150):
                if process.returncode is not None:
                    raise RuntimeError("server exited")
                try:
                    ready = (await client.get("/health")).raise_for_status().json()
                except httpx.ConnectError:
                    await asyncio.sleep(0.2)
                    continue
                if not ready["llm"] or ready["config"] != settings.config:
                    raise RuntimeError("dependency")
                break
            else:
                raise TimeoutError("startup")
        yield
    finally:
        if process.returncode is None:
            process.terminate()
        await process.wait()


async def evidence(space: str) -> dict:
    async with await connect() as db:
        tickets = await (
            await db.execute(
                "SELECT payload FROM tickets JOIN proposals ON id=proposal WHERE split_part(owner,':',1)=%s",
                (space,),
            )
        ).fetchall()
        memory = await (
            await db.execute(
                """SELECT name,m.version,value IS NULL AS deleted,i.version AS indexed
            FROM memory m LEFT JOIN mem_index i USING(owner,name) WHERE split_part(m.owner,':',1)=%s""",
                (space,),
            )
        ).fetchall()
        return {"tickets": [t["payload"] for t in tickets], "memory": memory}


async def scenario(
    client: httpx.AsyncClient, case: dict, attempt: int, stack: AsyncExitStack
) -> dict:
    start = perf_counter()
    space = uuid4().hex
    results = []
    proposals: dict[str, str] = {}
    fault = (case.get("fault") or {}).get("type", "")
    for step in case["steps"]:
        auth = headers(step["user_id"], space)
        op = step["operation"]
        result: dict = {}
        if op == "message":
            result = await message(client, auth, step["session"], step["text"])
            if "proposal" in result:
                proposals["latest"] = result["proposal"]
            async with await connect() as db:
                row = await (
                    await db.execute(
                        "SELECT trace FROM turns WHERE id=%s", (result["start"],)
                    )
                ).fetchone()
                assert row
                result["trace"] = row["trace"]
        elif op == "capture_proposal":
            proposals[step["save_as"]] = proposals.get("latest", "")
        elif op in ("confirm_proposal", "repeat_confirmation"):
            pid = proposals.get(step["proposal"])
            if pid:
                if fault == "lost_write_response_once":
                    auth["X-Fault"] = fault
                resp = await client.post(
                    f"/confirm/{pid}",
                    headers=auth,
                    json={"key": step["idempotency_key"]},
                )
                result = {"code": resp.status_code, **resp.json()}
            else:
                result = {"code": 0}
        elif op == "restart_application":
            await stack.aclose()
            await stack.enter_async_context(server())
            result["restart"] = True
        else:
            path = "/memory/" + step["memory_key"]
            if op == "delete_memory":
                resp = await client.delete(path, headers=auth)
            else:
                resp = await client.put(
                    path, headers=auth, json={"value": step["value"]}
                )
            result = resp.raise_for_status().json()
        results.append({"operation": op, **result})
    return {
        "id": case["case_id"],
        "attempt": attempt,
        "space": space,
        "steps": results,
        **await evidence(space),
        "elapsed": perf_counter() - start,
    }


def cases(name: str) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(f"data/cases_{name}.jsonl").read_text().splitlines()
    ]


def stats(rows: list[dict], elapsed: float) -> dict:
    ok = [r for r in rows if r["status"] == "done"]
    result = {
        "requests": len(rows),
        "ok": len(ok),
        "elapsed": elapsed,
        "rps": len(rows) / elapsed,
        "rub": elapsed * params["hourly_rub"] / 3600,
    }
    for key in ("ttft", "duration"):
        values = sorted(r[key] for r in ok if r[key] is not None)
        result[key] = None
        if values:
            result[key] = {
                "p50": median(values),
                "p95": values[ceil(0.95 * len(values)) - 1],
            }
    return result


async def load_request(
    client: httpx.AsyncClient, slots: asyncio.Semaphore, prompts: list[str], i: int
) -> dict:
    async with slots:
        start = perf_counter()
        try:
            result = await message(
                client,
                headers("alice", uuid4().hex),
                "load",
                prompts[i % len(prompts)],
            )
        except httpx.HTTPError as exc:
            result = {
                "status": "error",
                "error": type(exc).__name__,
                "duration": perf_counter() - start,
            }
        return {"index": i, **result}


async def load(client: httpx.AsyncClient, concurrency: int) -> dict:
    prompts = [
        s["steps"][0]["text"] for s in cases("dev") if s["category"] in ("rag", "tools")
    ]
    slots = asyncio.Semaphore(concurrency)

    warmup = await load_request(client, slots, prompts, 0)
    start = perf_counter()
    rows = await asyncio.gather(
        *(load_request(client, slots, prompts, i) for i in range(30))
    )
    return {
        "warmup": warmup,
        "rows": rows,
        "stats": stats(rows, perf_counter() - start),
    }


async def run_suite(mode: str, concurrency: int) -> None:
    await asyncio.to_thread(RESULTS.mkdir, parents=True, exist_ok=True)
    path = (
        RESULTS
        / f"{settings.config}-{mode}{concurrency if mode == 'load' else ''}.json"
    )
    inputs = cases("dev") if mode == "dev" else cases("eval") + cases("extra")
    result: dict = {
        "start": datetime.now(UTC).isoformat(),
        "config": settings.config,
        "revision": settings.revision,
    }
    async with (
        httpx.AsyncClient(
            base_url=BASE, timeout=params["deadline"] + 5, trust_env=False
        ) as client,
        AsyncExitStack() as stack,
    ):
        await stack.enter_async_context(server())
        if mode == "load":
            result.update(await load(client, concurrency))
        else:
            start = perf_counter()
            rows = []
            for attempt in range(1, 2 if mode == "dev" else 3):
                batches = []
                for case in inputs:
                    restart = any(
                        s["operation"] == "restart_application" for s in case["steps"]
                    )
                    if (
                        restart
                        or not batches
                        or len(batches[-1]) >= 4
                        or any(
                            s["operation"] == "restart_application"
                            for s in batches[-1][0]["steps"]
                        )
                    ):
                        batches.append([])
                    batches[-1].append(case)
                for batch in batches:
                    rows.extend(
                        await asyncio.gather(
                            *(scenario(client, case, attempt, stack) for case in batch)
                        )
                    )
                    result.update(rows=rows, elapsed=perf_counter() - start)
                    await asyncio.to_thread(
                        path.write_text,
                        json.dumps(result, ensure_ascii=False, indent=1),
                    )
    await asyncio.to_thread(
        path.write_text, json.dumps(result, ensure_ascii=False, indent=1)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["eval", "dev", "load"])
    parser.add_argument("--concurrency", type=int, default=4, choices=[1, 4, 8])
    args = parser.parse_args()
    asyncio.run(run_suite(args.mode, args.concurrency))
