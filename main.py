import asyncio
import sys

if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

from fastapi import FastAPI

from router.chat import router as chat_router
from router.polling import router as polling_router
from router.files import router as files_router
from router.analytics import router as analytics_router

app = FastAPI(title="Agent Workflow API")

app.include_router(chat_router)
app.include_router(polling_router)
app.include_router(files_router)
app.include_router(analytics_router)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        reload_dirs=["router", "agents", "config"],
        reload_excludes=[
            "workspace",
            "workspace/*",
            "workspace/**",
            "*.pyc",
            "__pycache__/*",
        ],
    )