import json
from collections.abc import AsyncIterator, Callable
from functools import partial
from time import perf_counter
from typing import Any

import httpx
import openai
from openai.types.chat import ChatCompletionMessageParam

from agent.core import Attempt, params, settings
from agent.external.http import encode, http, retry
from agent.external.tracing import phase
from agent.models import Action

llm = openai.AsyncOpenAI(
    base_url=settings.llm_url,
    api_key=settings.llm_key.get_secret_value(),
    max_retries=0,
    timeout=params["timeout"],
    http_client=httpx.AsyncClient(trust_env=False),
)


async def start_generation(
    model: openai.AsyncOpenAI,
    messages: list[ChatCompletionMessageParam],
    plan: bool,
    budget: Attempt,
    log: list[dict],
    extra: dict,
) -> tuple[Any, Any]:
    budget.take()
    with phase(log, "llm.start", attempt=budget.count):
        stream = await model.chat.completions.create(
            model=params["model"],
            messages=messages,
            temperature=params["temperature"],
            stream=True,
            stream_options={"include_usage": True},
            max_tokens=128 if plan else params["max_tokens"],
            extra_body=extra,
        )
        try:
            return stream, await anext(stream)
        except (openai.APIError, httpx.HTTPError, StopAsyncIteration):
            await stream.close()
            raise


async def generate(
    messages: list[ChatCompletionMessageParam],
    plan: bool,
    budget: Attempt,
    log: list[dict],
    *,
    client: httpx.AsyncClient,
    model: openai.AsyncOpenAI,
) -> AsyncIterator[str]:
    extra: dict = {"chat_template_kwargs": {"enable_thinking": False}}
    if plan:
        extra["structured_outputs"] = {"json": Action.model_json_schema()}
    while True:
        tokenize_start = perf_counter()
        response = await client.post(
            str(model.base_url).rstrip("/").removesuffix("/v1") + "/tokenize",
            json={"model": params["model"], "messages": messages},
            headers={"Authorization": "Bearer " + model.api_key},
        )
        response.raise_for_status()
        log.append(
            {
                "stage": "tokenize",
                "tokens": response.json()["count"],
                "seconds": perf_counter() - tokenize_start,
            }
        )
        if response.json()["count"] <= params["max_input"]:
            break
        context = json.loads(str(messages[-1].get("content")))
        key = next((k for k in ("history", "memory", "docs") if context.get(k)), None)
        if key is None:
            raise RuntimeError("input_limit")
        context[key].pop(0 if key == "history" else -1)
        messages[-1] = {"role": "user", "content": encode(context)}

    begin = perf_counter()
    with phase(
        log,
        "llm",
        model=params["model"],
        kind="plan" if plan else "answer",
        context=messages,
        temperature=params["temperature"],
        max_tokens=128 if plan else params["max_tokens"],
        cost_basis="shared GPU time",
        revision=settings.revision,
    ) as event:
        stream, chunk = await retry(
            partial(start_generation, model, messages, plan, budget, log, extra), log
        )
        async with stream:
            while chunk is not None:
                if chunk.usage:
                    event.update(
                        input=chunk.usage.prompt_tokens,
                        output=chunk.usage.completion_tokens,
                    )
                if chunk.choices:
                    choice = chunk.choices[0]
                    if choice.finish_reason == "length":
                        raise RuntimeError("output_limit")
                    part = choice.delta.content
                    if part:
                        event.setdefault("ttft", perf_counter() - begin)
                        yield part
                chunk = await anext(stream, None)


type Generate = Callable[
    [list[ChatCompletionMessageParam], bool, Attempt, list[dict]], AsyncIterator[str]
]

default_generate: Generate = partial(generate, client=http, model=llm)
