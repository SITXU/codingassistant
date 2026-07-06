import asyncio
import sys

if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

from fastapi import FastAPI

from router import router

app = FastAPI(title="Agent Workflow API")

app.include_router(router)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        reload_dirs=["agents", "config"],
        reload_excludes=[
            "workspace",
            "workspace/*",
            "workspace/**",
            "*.pyc",
            "__pycache__/*",
        ],
    )