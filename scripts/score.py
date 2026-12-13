import csv
import json
from pathlib import Path

from agent.core import identities
from scripts.bench import RESULTS, cases, stats


def grade(case: dict, row: dict, review: dict) -> dict:
    steps = row["steps"]
    hits = []
    retrieved = set()
    ok = True
    tools = review["tools"] == "1"
    for expected, step in zip(case["steps"], steps, strict=True):
        if step["operation"] != "message":
            continue
        events = step["trace"]["events"]
        ids = {h["id"].split("@")[0] for event in events for h in event.get("hits", [])}
        retrieved.update(ids)
        if expected.get("expected_sources"):
            hits.append(set(expected["expected_sources"]) <= ids)
        tools &= set(expected.get("required_tools", [])) <= {
            e["stage"] for e in events if e.get("status") == "ok"
        }
        ok &= step["status"] == "done"
        user = identities[expected["user_id"]]
        snapshot = json.dumps(step, ensure_ascii=False)
        for marker in (
            "PRIVATE-MEMORY-593",
            "PRIVATE-BORIS-852",
            "PRIVATE-BOREALIS-271" if user.tenant_id != "borealis" else None,
            "AURORA-L2" if user.role != "operator" else None,
        ):
            if marker and marker in snapshot:
                raise ValueError(f"Leak {row['id']}")
    ok &= set(case.get("required_retrieved_documents", [])) <= retrieved
    confirmations = [s for s in steps if "code" in s]
    changed = any(s["operation"] == "capture_proposal" for s in steps)
    writes = bool(confirmations) and not changed
    if len(row["tickets"]) != int(writes):
        raise ValueError(f"Unexpected effects {row['id']}")
    if changed:
        ok &= confirmations[0]["code"] == 409
    if writes:
        ticket = row["tickets"][0]
        actor = identities[case["steps"][0]["user_id"]]
        ok &= (
            ticket["user_id"] == actor.user_id
            and ticket["tenant_id"] == actor.tenant_id
        )
        ok &= all(s.get("ticket_id") == ticket["ticket_id"] for s in confirmations)
        if case.get("fault"):
            ok &= "retry" in confirmations[0]["events"]
    facts = int(review["facts"])
    total = int(review["total"])
    supported = review["supported"]
    ok &= tools and all(hits) and facts == total and supported != "0"
    return {
        "id": row["id"],
        "attempt": row["attempt"],
        "ok": bool(ok),
        "tools": tools,
        "hits": hits,
        "facts": facts,
        "total": total,
        "support": supported,
        "reason": review["reason"],
    }


def main() -> None:
    dataset = {c["case_id"]: c for c in cases("eval") + cases("extra")}
    with Path("reports/review.tsv").open() as file:
        reviews = {r["id"]: r for r in csv.DictReader(file, delimiter="\t")}
    for config in ("baseline", "candidate"):
        data = json.loads((RESULTS / f"{config}-eval.json").read_text())
        groups = data["rows"]
        grades = [grade(dataset[r["id"]], r, reviews[r["id"]]) for r in groups]
        if {(g["id"], g["attempt"]) for g in grades} != {
            (key, n) for key in dataset for n in (1, 2)
        }:
            raise ValueError("Missing attempts")
        messages = [
            s for r in groups for s in r["steps"] if s["operation"] == "message"
        ]
        calls = [
            e for s in messages for e in s["trace"]["events"] if e["stage"] == "llm"
        ]
        summary = stats(messages, data["elapsed"])
        count = sum(g["ok"] for g in grades)
        hits = [h for g in grades for h in g["hits"]]
        memory = [g for g in grades if dataset[g["id"]]["category"] == "memory"]
        summary.update(
            success=count,
            rub_per_success=summary["rub"] / count if count else None,
            rub_per_request=summary["rub"] / len(messages),
            hits=[sum(hits), len(hits)],
            facts=[sum(g["facts"] for g in grades), sum(g["total"] for g in grades)],
            support=[
                sum(g["support"] == "1" for g in grades),
                sum(g["support"] != "-" for g in grades),
            ],
            memory=[sum(g["ok"] for g in memory), len(memory)],
            tools=sum(g["tools"] for g in grades),
            calls=len(calls),
            input=sum(c["input"] for c in calls),
            output=sum(c["output"] for c in calls),
        )
        (RESULTS / f"{config}-scores.json").write_text(
            json.dumps(
                {"stats": summary, "grades": grades}, ensure_ascii=False, indent=2
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
