import json
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from string import punctuation
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from agent.models import Action, Identity, is_ticket_id


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: SecretStr = SecretStr("")
    api_url: str = "http://127.0.0.1:18080"
    eval_port: int = 18082
    tools_url: str = "http://127.0.0.1:18081"
    llm_url: str = "http://127.0.0.1:18000/v1"
    llm_key: SecretStr = SecretStr("local")
    otlp_url: str = "http://127.0.0.1:4318/v1/traces"
    embed_dir: Path = Path(".local/e5")
    tokens: dict[str, SecretStr] = {}
    internal_key: SecretStr = SecretStr("")
    config: Literal["baseline", "candidate"] = "baseline"
    revision: str = "local"


settings = Settings()
params = tomllib.loads(Path("configs/agent.toml").read_text())
state = json.loads(Path("data/service_state.json").read_text())


identities = {u["user_id"]: Identity(**u) for u in state["identities"]}


def visible(
    user: Identity, tenant: str | None, scope: str, owner: str | None = None
) -> bool:
    if scope == "public":
        return True
    if tenant != user.tenant_id:
        return False
    if scope == "ticket":
        return user.role == "operator" or owner == user.user_id
    return scope == "tenant" or (scope == "operator" and user.role == "operator")


@dataclass
class Attempt:
    limit: int
    count: int = 0

    def take(self) -> None:
        if self.count >= self.limit:
            raise RuntimeError("budget")
        self.count += 1


def split_document(text: str, size: int) -> Iterator[str]:
    for start in range(0, len(text), size):
        yield text[start : start + size]


def rank(semantic: list[str], lexical: list[str], hybrid: bool) -> list[str]:
    if not hybrid:
        return semantic
    scores: dict[str, float] = {}
    for listing in (semantic, lexical):
        for pos, key in enumerate(listing, 1):
            scores[key] = scores.get(key, 0) + 1 / (60 + pos)
    return sorted(scores, key=scores.__getitem__, reverse=True)


PUNCTUATION = str.maketrans(
    {char: " " for char in punctuation + "«»“”„…–—" if char not in "_-"}
)


def note_code(text: str) -> str | None:
    for word in text.upper().translate(PUNCTUATION).split():
        if word.startswith("NOTE-") and word[5:].isdecimal():
            return word
    return None


def ticket_ids(text: str) -> Iterator[str]:
    for word in text.upper().translate(PUNCTUATION).replace("-", " ").split():
        if 4 <= len(word) <= 33 and is_ticket_id(word):
            yield word


def mentions_account(words: list[str]) -> bool:
    for i, word in enumerate(words):
        if not word.startswith(("тариф", "подписк")):
            continue
        if i and words[i - 1].startswith(
            ("мой", "наш", "моё", "мое", "текущ", "фактическ")
        ):
            return True
        if words[i + 1 : i + 3] == ["у", "нас"] or words[i + 1 : i + 2] == ["сейчас"]:
            return True
    return False


def explicit_action(text: str) -> Action | None:
    if note_code(text):
        return Action(kind="search_knowledge")
    lower = text.casefold()
    if any(term in lower for term in ("запомни", "вспомни", "память", "памяти")) or (
        "сохранённ" in lower and "заметк" in lower
    ):
        return Action(kind="memory")
    ticket = next(ticket_ids(text), None)
    if ticket:
        return Action(kind="get_ticket", ticket_id=ticket)
    if mentions_account(lower.translate(PUNCTUATION).split()):
        return Action(kind="get_account")
    return None
