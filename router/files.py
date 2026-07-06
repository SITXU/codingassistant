# router/files.py
import io
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from store import workflows

router = APIRouter(prefix="/workflow", tags=["files"])


@router.get("/{workflow_id}/download")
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


@router.get("/{workflow_id}/files")
async def list_workflow_files(workflow_id: str):
    """Preview filenames before downloading the zip."""
    workflow = workflows.get(workflow_id)
    if workflow is None:
        raise HTTPException(status_code=404, detail="Workflow not found")
    files = workflow.get("files") or {}
    return {"files": list(files.keys())}