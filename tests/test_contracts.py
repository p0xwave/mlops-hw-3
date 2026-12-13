import pytest
from pydantic import ValidationError

from agent.core import Attempt, rank, split_document, visible
from agent.models import Action, Identity


def test_access() -> None:
    alice = Identity(user_id="a", tenant_id="one", role="user")
    operator = alice.model_copy(update={"role": "operator"})
    assert not visible(alice, "one", "operator")
    assert visible(operator, "one", "operator")
    assert not visible(operator, "two", "tenant")
    assert not visible(alice, "one", "ticket", "b")
    assert visible(operator, "one", "ticket", "b")


@pytest.mark.parametrize(
    "args",
    [
        {"tenant_id": "other"},
        {"service": "bad"},
        {"kind": "create_ticket"},
        {"kind": "get_ticket"},
    ],
)
def test_invalid(args: dict) -> None:
    with pytest.raises(ValidationError):
        Action.model_validate(args)


def test_chunk_rank() -> None:
    assert list(split_document("abcdef", 3)) == ["abc", "def"]
    assert rank(["a", "b"], ["b"], True) == ["b", "a"]
    assert rank(["a", "b"], ["b"], False) == ["a", "b"]


def test_budget() -> None:
    budget = Attempt(limit=1)
    budget.take()
    with pytest.raises(RuntimeError):
        budget.take()


@pytest.mark.parametrize(
    ("question", "kind", "ticket"),
    [
        ("Открой «t101».", "get_ticket", "T101"),
        ("NOTE-101: посмотри T200", "search_knowledge", None),
        ("Какой у меня текущий тариф?", "get_account", None),
        ("Вспомни мой тариф", "memory", None),
        ("покажи XT100", None, None),
        ("ошибка T123Z", None, None),
        ("NOTE-123bad", None, None),
    ],
)
def test_explicit_route(question: str, kind: str | None, ticket: str | None) -> None:
    from agent.core import explicit_action

    action = explicit_action(question)
    assert (action.kind if action else None) == kind
    assert (action.ticket_id if action else None) == ticket


@pytest.mark.parametrize(
    "bad", ["T", "t100", "T12G", "T１２３", "T100\n", "T" + "A" * 40]
)
def test_invalid_ticket(bad: str) -> None:
    with pytest.raises(ValidationError):
        Action(kind="get_ticket", ticket_id=bad)


@pytest.mark.parametrize("name", ["", "a/b", "abc!", "тест", "a" * 81])
def test_invalid_name(name: str) -> None:
    from agent.models import Message

    with pytest.raises(ValidationError):
        Message(session=name, key="request-1", text="question")


@pytest.mark.parametrize("space", ["Upper", "a:b", "a_b", "a" * 65])
def test_invalid_space(space: str) -> None:
    from pydantic import TypeAdapter

    from agent.models import Space

    with pytest.raises(ValidationError):
        TypeAdapter(Space).validate_python(space)


def test_routes() -> None:
    from agent.app import app

    assert {
        (method, path)
        for path, methods in app.openapi()["paths"].items()
        for method in methods
    } == {
        ("get", "/health"),
        ("post", "/chat"),
        ("post", "/confirm/{proposal}"),
        ("put", "/memory/{name}"),
        ("delete", "/memory/{name}"),
    }


def test_reference_boundaries() -> None:
    from agent.core import note_code, ticket_ids

    assert note_code("См. «note-884».") == "NOTE-884"
    assert note_code("NOTE-88X") is None
    assert list(ticket_ids("Tea, T101, T1010 и (t200).")) == ["T101", "T1010", "T200"]
