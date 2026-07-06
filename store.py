# store.py
import asyncio

# Single source of truth for all workflow state — imported by chat.py,
# polling.py, files.py, and agents.py. Nobody else should define this dict.
workflows: dict = {}

# One lock per workflow_id so concurrent/duplicate /chat resume calls
# can't both pass the awaiting_human check before either flips it.
human_feedback_locks: dict[str, asyncio.Lock] = {}


def get_lock(workflow_id: str) -> asyncio.Lock:
    return human_feedback_locks.setdefault(workflow_id, asyncio.Lock())