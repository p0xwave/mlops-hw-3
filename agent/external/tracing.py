from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from time import perf_counter
from typing import Any

from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from agent.core import settings

provider = TracerProvider(resource=Resource.create({"service.name": "nimbusdesk"}))


@cache
def enable_tracing() -> None:
    provider.add_span_processor(
        BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.otlp_url))
    )


tracer = provider.get_tracer("nimbusdesk")


@contextmanager
def phase(log: list[dict], name: str, **data: Any) -> Iterator[dict]:
    start = perf_counter()
    with tracer.start_as_current_span(
        name, record_exception=False, set_status_on_exception=False
    ) as span:
        item = {"stage": name, **data, "status": "error"}
        log.append(item)
        try:
            yield item
            item["status"] = "ok"
        finally:
            item["seconds"] = perf_counter() - start
            for key in (
                "status",
                "seconds",
                "model",
                "attempt",
                "input",
                "output",
                "ttft",
                "error",
                "kind",
            ):
                if key in item:
                    span.set_attribute(key, item[key])
