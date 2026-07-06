import asyncio
import io
import uuid
from typing import Optional
from statistics import mean, median

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from agents.agents import run_workflow_with_session, resume_workflow_with_session
from store import workflows, get_lock

router = APIRouter()

# -----------------
# Analytics
# -----------------

def _get_workflows():
    from agents.agents import workflows
    return workflows

@router.get("/analytics/summary", tags=["analytics"])
async def get_summary():
    workflows_data = _get_workflows()

    if not workflows_data:
        return {
            "total_workflows": 0,
            "completed": 0,
            "failed": 0,
            "success_rate": 0,
            "avg_execution_time_seconds": 0,
            "avg_revisions": 0,
            "avg_qa_failures": 0,
            "avg_llm_calls": 0,
            "avg_tokens": 0,
        }

    total = len(workflows_data)
    completed = [w for w in workflows_data.values() if w.get("status") == "completed"]
    failed = [w for w in workflows_data.values() if w.get("status") == "failed"]

    exec_times = [w["execution_time"] for w in workflows_data.values() if w.get("execution_time") is not None]
    revisions = [w.get("revision_count", 0) for w in workflows_data.values()]
    qa_failures = [w.get("qa_failures", 0) for w in workflows_data.values()]
    llm_calls = [w.get("llm_calls", 0) for w in workflows_data.values()]
    tokens = [w.get("total_tokens", 0) for w in workflows_data.values()]

    return {
        "total_workflows": total,
        "completed": len(completed),
        "failed": len(failed),
        "success_rate": round((len(completed) / total) * 100, 2) if total else 0,
        "avg_execution_time_seconds": round(mean(exec_times), 2) if exec_times else 0,
        "median_execution_time": round(median(exec_times), 2) if exec_times else 0,
        "fastest_execution": round(min(exec_times), 2) if exec_times else 0,
        "slowest_execution": round(max(exec_times), 2) if exec_times else 0,
        "avg_revisions": round(mean(revisions), 2) if revisions else 0,
        "avg_qa_failures": round(mean(qa_failures), 2) if qa_failures else 0,
        "avg_llm_calls": round(mean(llm_calls), 2) if llm_calls else 0,
        "avg_tokens": round(mean(tokens), 2) if tokens else 0,
    }

# -----------------
# Chat
# -----------------

class ChatRequest(BaseModel):
    workflow_id: Optional[str] = None
    message: str

@router.post("/chat", tags=["chat"])
async def chat_endpoint(req: ChatRequest):
    workflow_id = req.workflow_id or str(uuid.uuid4())
    workflow = workflows.get(workflow_id)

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

# -----------------
# Files
# -----------------

@router.get("/workflow/{workflow_id}/download", tags=["files"])
async def download_workflow_files(workflow_id: str):
    from agents.agents import build_zip_bytes

    workflow = workflows.get(workflow_id)
    if workflow is None:
        raise HTTPException(status_code=404, detail="Workflow not found")
    if workflow.get("status") != "completed":
        raise HTTPException(status_code=400, detail="Workflow is not completed yet")

    files = workflow.get("files") or {}
    if not files:
        raise HTTPException(status_code=400, detail="No files available for this workflow")

    zip_bytes = build_zip_bytes(files)
    return StreamingResponse(
        io.BytesIO(zip_bytes),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{workflow_id}.zip"'},
    )

@router.get("/workflow/{workflow_id}/files", tags=["files"])
async def list_workflow_files(workflow_id: str):
    """Preview filenames before downloading the zip."""
    workflow = workflows.get(workflow_id)
    if workflow is None:
        raise HTTPException(status_code=404, detail="Workflow not found")
    files = workflow.get("files") or {}
    return {"files": list(files.keys())}

# -----------------
# Polling
# -----------------

PROGRESS_MAP = {
    "orchestrator": 10,
    "coder": 30,
    "reviewer": 50,
    "qa": 70,
    "executor": 90,
}

@router.get("/workflow/{workflow_id}", tags=["polling"])
async def get_workflow(workflow_id: str):
    """
    Read-only. Never executes, resumes, or mutates agent state.
    """
    workflow = workflows.get(workflow_id)
    if workflow is None:
        raise HTTPException(status_code=404, detail="Workflow not found")

    status = workflow.get("status")
    current_agent = workflow.get("current_agent", "")
    progress = 100 if status == "completed" else PROGRESS_MAP.get(current_agent, 0)

    return {
        "workflow_id": workflow_id,
        "status": status,
        "progress": progress,
        "current_agent": current_agent or None,
        "awaiting_human": workflow.get("awaiting_human", False),
        "question": workflow.get("question"),
        "events": workflow.get("events", []),
        "executor_logs": workflow.get("executor_logs", []),
        "final_answer": workflow.get("final_answer"),
        "files": list(workflow.get("files", {}).keys()) if status == "completed" else [],
    }
