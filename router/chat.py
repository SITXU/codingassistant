import asyncio
import uuid
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

from agents.agents import run_workflow_with_session, resume_workflow_with_session
from store import workflows, get_lock

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    workflow_id: Optional[str] = None
    message: str


@router.post("/chat")
async def chat_endpoint(req: ChatRequest):
    workflow_id = req.workflow_id or str(uuid.uuid4())
    workflow = workflows.get(workflow_id)

    # ---- Case 1: no existing session under this id -> create it ----
    # Covers both "no id sent" (fresh uuid) and "user sent a custom id
    # that doesn't exist yet" (first message of that session).
    if workflow is None:
        workflows[workflow_id] = {
            "task": req.message,
            "status": "running",
            "current_agent": "",
            "events": [],
            "files": {},
            "awaiting_human": False,
            "question": None,
            "team_state": None,
            "final_answer": None,
            "latest_answer": None,
        }
        asyncio.create_task(run_workflow_with_session(workflow_id, req.message))
        return {"workflow_id": workflow_id, "status": "running"}

    # ---- Case 2: existing session -> this is a human reply / resume ----
    lock = get_lock(workflow_id)
    async with lock:
        if workflow.get("status") == "completed":
            raise HTTPException(status_code=400, detail="Workflow already completed")
        if workflow.get("status") == "failed":
            raise HTTPException(status_code=400, detail="Workflow failed, cannot resume")
        if not workflow.get("awaiting_human"):
            raise HTTPException(
                status_code=400,
                detail=f"Workflow {workflow_id} is {workflow.get('status')}; not awaiting input.",
            )

        workflow["awaiting_human"] = False
        workflow["question"] = None
        workflow["status"] = "running"
        workflow["events"].append({"agent": "human", "content": req.message})

        asyncio.create_task(resume_workflow_with_session(workflow_id, req.message))

    return {"workflow_id": workflow_id, "status": "running"}