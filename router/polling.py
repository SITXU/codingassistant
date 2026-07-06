from fastapi import APIRouter, HTTPException
from store import workflows

router = APIRouter()

PROGRESS_MAP = {
    "orchestrator": 10,
    "coder": 30,
    "reviewer": 50,
    "qa": 70,
    "executor": 90,
}


@router.get("/workflow/{workflow_id}")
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
        "final_answer": workflow.get("final_answer"),
        "files": list(workflow.get("files", {}).keys()) if status == "completed" else [],
    }