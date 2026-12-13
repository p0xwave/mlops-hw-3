from dataclasses import dataclass
from secrets import compare_digest
from typing import Annotated

from fastapi import Depends, Header, HTTPException
from pydantic import SecretStr

from agent.core import identities, settings
from agent.models import Identity, Space


@dataclass(frozen=True)
class Actor:
    user: Identity
    space: str

    @property
    def owner(self) -> str:
        return f"{self.space}:{self.user.user_id}"


def trusted(value: str) -> bool:
    secret = settings.internal_key.get_secret_value()
    return bool(secret) and compare_digest(value.encode(), secret.encode())


def authenticate(
    authorization: str = Header(),
    x_space: Annotated[Space, Header()] = "",
    x_internal: str = Header(default=""),
) -> Actor:
    return resolve_actor(authorization, x_space, x_internal, settings.tokens)


def resolve_actor(
    authorization: str, x_space: str, x_internal: str, tokens: dict[str, SecretStr]
) -> Actor:
    if x_space and not trusted(x_internal):
        raise HTTPException(403)
    for uid, token in tokens.items():
        raw = token.get_secret_value()
        if raw and compare_digest(authorization.encode(), f"Bearer {raw}".encode()):
            return Actor(identities[uid], x_space)
    raise HTTPException(401)


Auth = Annotated[Actor, Depends(authenticate)]
