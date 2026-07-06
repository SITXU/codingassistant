from fastapi import APIRouter
from statistics import mean, median

router = APIRouter(prefix="/analytics", tags=["analytics"])


def _get_workflows():
    from agents.agents import workflows
    return workflows


@router.get("/summary")
async def get_summary():
    workflows = _get_workflows()

    if not workflows:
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

    total = len(workflows)
    completed = [w for w in workflows.values() if w.get("status") == "completed"]
    failed = [w for w in workflows.values() if w.get("status") == "failed"]

    exec_times = [w["execution_time"] for w in workflows.values() if w.get("execution_time") is not None]
    revisions = [w.get("revision_count", 0) for w in workflows.values()]
    qa_failures = [w.get("qa_failures", 0) for w in workflows.values()]
    llm_calls = [w.get("llm_calls", 0) for w in workflows.values()]
    tokens = [w.get("total_tokens", 0) for w in workflows.values()]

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
