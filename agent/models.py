from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator


def validate_name(value: str) -> str:
    if not value.isascii() or not all(c.isalnum() or c in "_-" for c in value):
        raise ValueError("Expected ASCII letters, digits, '-' or '_'")
    return value


Name = Annotated[str, Field(min_length=1, max_length=80), AfterValidator(validate_name)]


def validate_space(value: str) -> str:
    if not value.isascii() or not all(
        c.islower() or c.isdigit() or c == "-" for c in value
    ):
        raise ValueError("Invalid test space")
    return value


Space = Annotated[str, Field(max_length=64), AfterValidator(validate_space)]


def is_ticket_id(value: str) -> bool:
    return (
        value.startswith("T")
        and 2 <= len(value) <= 40
        and all(c in "0123456789ABCDEF" for c in value[1:])
    )


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    session: Name
    text: str = Field(min_length=1, max_length=1400)
    key: Name


class Fact(BaseModel):
    value: str = Field(min_length=1, max_length=250)


class Confirmation(BaseModel):
    key: Name


class Identity(BaseModel):
    user_id: str
    tenant_id: str
    role: Literal["operator", "user"]


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal[
        "get_account",
        "get_service_status",
        "get_ticket",
        "draft",
        "memory",
        "search_knowledge",
    ]
    service_id: Literal["auth", "upload", "search"] | None = None
    ticket_id: str | None = Field(default=None, max_length=40)

    @model_validator(mode="after")
    def check(self) -> Self:
        if self.ticket_id is not None and not is_ticket_id(self.ticket_id):
            raise ValueError("Invalid ticket ID")
        if (self.kind == "get_ticket") != (self.ticket_id is not None) or (
            self.kind == "get_service_status"
        ) != (self.service_id is not None):
            raise ValueError("Invalid tool arguments")
        return self


class Account(BaseModel):
    tenant_id: str
    plan: str
    name: str
    region: str
    storage_used_gib: int
    storage_limit_gib: int


class Status(BaseModel):
    service_id: str
    region: str
    status: str
    incident_id: str | None
    description: str


class Ticket(BaseModel):
    ticket_id: str
    tenant_id: str
    user_id: str
    description: str
    status: str
    subject: str
    priority: str
    service_id: str


class Create(BaseModel):
    model_config = ConfigDict(extra="forbid")
    proposal: UUID
    key: str
