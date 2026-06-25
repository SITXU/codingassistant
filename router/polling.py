# from fastapi import APIRouter, HTTPException
# from pydantic import BaseModel
# import asyncio

# router = APIRouter()

# workflows = {}


# class HumanFeedbackRequest(BaseModel):
#     feedback: str


# @router.get("/workflow/{workflow_id}")
# async def get_workflow(workflow_id: str):

#     workflow = workflows.get(workflow_id)

#     if workflow is None:
#         raise HTTPException(
#             status_code=404,
#             detail="Workflow not found"
#         )
#     progress_map = {
#             "orchestrator": 10,
#             "coder": 30,
#             "reviewer": 50,
#             "qa": 70,
#             "executor": 90
#         }
#     current_agent = workflow.get("current_agent", "")

#     progress = progress_map.get(current_agent, 0)

#     if workflow.get("status") == "completed":
#             progress = 100

#     return {
#             **workflow,
#             "progress": progress
#         }

# @router.post("/workflow/{workflow_id}/human")
# async def human_feedback(
#     workflow_id: str,
#     request: HumanFeedbackRequest
# ):
#     # Import here to avoid circular import
#     from agents.agents import resume_workflow

#     workflow = workflows.get(workflow_id)

#     if workflow is None:
#         raise HTTPException(
#             status_code=404,
#             detail="Workflow not found"
#         )

#     if not workflow["awaiting_human"]:
#         raise HTTPException(
#             status_code=400,
#             detail="Workflow is not awaiting human input"
#         )

#     workflow["awaiting_human"] = False
#     workflow["question"] = None
#     workflow["status"] = "running"

#     workflow["events"].append(
#         {
#             "agent": "human",
#             "content": request.feedback
#         }
#     )

#     asyncio.create_task(
#         resume_workflow(
#             workflow_id,
#             request.feedback
#         )
#     )

#     return {
#         "message": "Human feedback received"
#     }

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import asyncio
import io

router = APIRouter()

workflows = {}

# One lock per workflow_id so concurrent/duplicate POSTs to /human
# can't both pass the awaiting_human check before either one flips it.
_human_feedback_locks: dict[str, asyncio.Lock] = {}


class HumanFeedbackRequest(BaseModel):
    feedback: str


@router.get("/workflow/{workflow_id}")
async def get_workflow(workflow_id: str):

    workflow = workflows.get(workflow_id)

    if workflow is None:
        raise HTTPException(
            status_code=404,
            detail="Workflow not found"
        )

    progress_map = {
        "orchestrator": 10,
        "coder": 30,
        "reviewer": 50,
        "qa": 70,
        "executor": 90
    }
    current_agent = workflow.get("current_agent", "")

    progress = progress_map.get(current_agent, 0)

    if workflow.get("status") == "completed":
        progress = 100

    return {
        **workflow,
        "progress": progress
    }


@router.post("/workflow/{workflow_id}/human")
async def human_feedback(
    workflow_id: str,
    request: HumanFeedbackRequest
):
    # Import here to avoid circular import
    from agents.agents import resume_workflow

    lock = _human_feedback_locks.setdefault(workflow_id, asyncio.Lock())

    async with lock:
        workflow = workflows.get(workflow_id)

        if workflow is None:
            raise HTTPException(
                status_code=404,
                detail="Workflow not found"
            )

        if not workflow["awaiting_human"]:
            raise HTTPException(
                status_code=400,
                detail="Workflow is not awaiting human input"
            )

        workflow["awaiting_human"] = False
        workflow["question"] = None
        workflow["status"] = "running"

        workflow["events"].append(
            {
                "agent": "human",
                "content": request.feedback
            }
        )

        asyncio.create_task(
            resume_workflow(
                workflow_id,
                request.feedback
            )
        )

    return {
        "message": "Human feedback received"
    }


@router.get("/workflow/{workflow_id}/download")
async def download_workflow_files(workflow_id: str):
    # Lazy import to avoid circular import
    from agents.agents import parse_files_from_response, build_zip_bytes

    workflow = workflows.get(workflow_id)

    if workflow is None:
        raise HTTPException(status_code=404, detail="Workflow not found")

    if workflow.get("status") != "completed":
        raise HTTPException(status_code=400, detail="Workflow is not completed yet")

    final_answer = workflow.get("final_answer")
    if not final_answer:
        raise HTTPException(status_code=400, detail="No final answer available")

    files = parse_files_from_response(final_answer)

    if not files:
        raise HTTPException(status_code=400, detail="No files could be parsed from final answer")

    zip_bytes = build_zip_bytes(files)

    return StreamingResponse(
        io.BytesIO(zip_bytes),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{workflow_id}.zip"'
        },
    )


@router.get("/workflow/{workflow_id}/files")
async def list_workflow_files(workflow_id: str):
    """Optional: preview filenames before downloading the zip."""
    from agents.agents import parse_files_from_response

    workflow = workflows.get(workflow_id)
    if workflow is None:
        raise HTTPException(status_code=404, detail="Workflow not found")

    final_answer = workflow.get("final_answer")
    if not final_answer:
        return {"files": []}

    files = parse_files_from_response(final_answer)
    return {"files": list(files.keys())}