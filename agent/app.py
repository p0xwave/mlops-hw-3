from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from agent.engine import RunAgent, agent
from agent.external.tracing import enable_tracing
from agent.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    enable_tracing()
    yield


def create_app(run_agent: RunAgent = agent) -> FastAPI:
    application = FastAPI(lifespan=lifespan)
    application.state.run_agent = run_agent
    application.include_router(router)
    return application


app = create_app()
