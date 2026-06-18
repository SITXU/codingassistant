from datetime import datetime, timezone
from typing import Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import traceback

from Agents.agents import run_task

app = FastAPI(
    title="Coding Assistant API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    task: str
    session_id: Optional[str] = None
    user_id: Optional[str] = None


class SessionCreateRequest(BaseModel):
    user_id: Optional[str] = None


SESSIONS: dict[str, dict] = {}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_session(user_id: Optional[str] = None) -> dict:
    session_id = str(uuid4())
    now = utc_now()
    session = {
        "session_id": session_id,
        "user_id": user_id,
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }
    SESSIONS[session_id] = session
    return session


def get_or_create_session(session_id: Optional[str], user_id: Optional[str] = None) -> dict:
    if session_id:
        session = SESSIONS.get(session_id)
        if not session:
            raise HTTPException(
                status_code=404,
                detail=f"Session not found: {session_id}",
            )
        return session

    return create_session(user_id=user_id)


@app.get("/")
async def root():
    return {
        "status": "running",
        "service": "coding-assistant",
        "active_sessions": len(SESSIONS),
    }


@app.post("/sessions")
async def new_session(request: SessionCreateRequest):
    session = create_session(user_id=request.user_id)
    return {
        "success": True,
        "session_id": session["session_id"],
        "session": session,
    }


@app.get("/sessions/{session_id}")
async def get_session(session_id: str):
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(
            status_code=404,
            detail=f"Session not found: {session_id}",
        )

    return {
        "success": True,
        "session": session,
    }


@app.post("/chat")
async def chat(request: ChatRequest):
    task = request.task.strip()

    if not task:
        raise HTTPException(
            status_code=400,
            detail="Task cannot be empty",
        )

    try:
        session = get_or_create_session(request.session_id, request.user_id)
        user_message = {
            "source": "user",
            "content": task,
            "type": "UserMessage",
            "created_at": utc_now(),
        }
        session["messages"].append(user_message)

        messages = await run_task(task)
        timestamp = utc_now()
        for message in messages:
            message.setdefault("created_at", timestamp)
        session["messages"].extend(messages)
        session["updated_at"] = timestamp

        return {
            "success": True,
            "session_id": session["session_id"],
            "messages": messages,
            "session": session,
        }

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"{type(e).__name__}: {str(e)}",
        )
