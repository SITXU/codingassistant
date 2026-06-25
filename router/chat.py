from fastapi import APIRouter
from pydantic import BaseModel
import asyncio
import uuid

from agents.agents import run_workflow
from router.polling import workflows

router = APIRouter()


class ChatRequest(BaseModel):
    message: str


@router.post("/chat")
async def chat(request: ChatRequest):

    workflow_id = str(uuid.uuid4())

    workflows[workflow_id] = {
        "status": "running",
        "current_agent": None,
        "awaiting_human": False,
        "question": None,
        "events": [],
        "final_answer": None,
        "team_state": None,
    }

    asyncio.create_task(
        run_workflow(
            workflow_id,
            request.message
        )
    )

    return {
        "workflow_id": workflow_id,
        "status": "running"
    }