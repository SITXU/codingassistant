import asyncio
import sys

if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(
        asyncio.WindowsProactorEventLoopPolicy()
    )

from fastapi import FastAPI

from router.chat import router as chat_router
from router.polling import router as polling_router

app = FastAPI(
    title="Agent Workflow API"
)

app.include_router(chat_router)
app.include_router(polling_router)
app = FastAPI(
    title="Agent Workflow API"
)

app.include_router(chat_router)
app.include_router(polling_router)