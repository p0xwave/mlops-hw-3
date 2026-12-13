from functools import partial

import httpx

from agent.auth import Actor
from agent.core import settings
from agent.external.http import http, retry
from agent.external.tracing import phase


async def remote(action: dict, actor: Actor, log: list[dict], fault: str = "") -> dict:
    headers = {
        "Authorization": "Bearer "
        + settings.tokens[actor.user.user_id].get_secret_value(),
        "X-Space": actor.space,
        "X-Internal": settings.internal_key.get_secret_value(),
        "X-Fault": fault,
    }
    kind = action.get("kind", "create_ticket")

    return await retry(partial(send_tool, kind, action, headers, log), log)


async def send_tool(
    kind: str, action: dict, headers: dict[str, str], log: list[dict]
) -> dict:
    with phase(log, kind, args=action) as event:
        response = await http.post(
            settings.tools_url + ("/create" if kind == "create_ticket" else "/read"),
            headers=headers,
            json=action,
        )
        if response.status_code == 404 and kind != "create_ticket":
            return {"denied": True}
        response.raise_for_status()
        result = response.json()
        if kind == "create_ticket" and not result.get("ticket_id"):
            raise httpx.ProtocolError("Invalid write response")
        event["result"] = result
        return result
