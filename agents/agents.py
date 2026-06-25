import os
import asyncio
import re
import subprocess
import warnings
import io
import zipfile
from pathlib import Path
from typing import Awaitable, Callable, Optional, Sequence
from autogen_agentchat.agents import AssistantAgent, CodeExecutorAgent
from autogen_agentchat.conditions import TextMentionTermination, MaxMessageTermination
from autogen_agentchat.teams import SelectorGroupChat
from autogen_ext.models.openai import OpenAIChatCompletionClient
from router.polling import workflows
from autogen_ext.code_executors.local import LocalCommandLineCodeExecutor
from autogen_agentchat.agents import CodeExecutorAgent

from config.model import model_client

from dotenv import load_dotenv
load_dotenv()

# ---------------------------------------------------------------------------
# Agent system prompts
# ---------------------------------------------------------------------------
ORCHESTRATOR_SYSTEM = """Output exactly one line based on the last non-orchestrator message:

source == user                      -> ROUTE: coder
content has CHANGES_REQUIRED        -> ROUTE: coder
content has QA_FAILED               -> ROUTE: coder
content has EXECUTION_FAILED        -> ROUTE: coder
content has HUMAN_FEEDBACK_RECEIVED -> ROUTE: coder
source == coder                     -> ROUTE: reviewer
content has APPROVED                -> ROUTE: qa
content has QA_PASSED               -> ROUTE: executor
content has EXECUTION_SUCCESS       -> FINAL_ANSWER

Output ONLY one of:

ROUTE: coder
ROUTE: reviewer
ROUTE: qa
ROUTE: executor
FINAL_ANSWER

No explanations.
"""
CODER_SYSTEM = """
You are a Senior Software Engineer.

Rules:
- Write complete production-ready code.
- Never review code.
- Never execute code.
- Never route workflow.

If information is missing, ask EXACTLY ONE question.

Required information:
- framework
- database
- authentication type
- deployment target

Output EXACTLY:

HUMAN_FEEDBACK_REQUIRED:
<single question>

Then STOP IMMEDIATELY.

---

When you DO have enough information, output the FULL solution as one or more files,
using this EXACT format for each file (no extra commentary outside this format):

###FILE: relative/path/to/file.ext
<full file content, no markdown fences>
###ENDFILE

Repeat the ###FILE/###ENDFILE block for every file (e.g. main.py, requirements.txt,
README.md, .env.example). Do not wrap content in ``` fences. Do not add any text
before the first ###FILE or after the last ###ENDFILE.

Do not:
- assume defaults
- ask multiple questions
- write code after asking
- explain anything
"""
REVIEWER_SYSTEM = """You are a Principal Reviewer. Review only — never rewrite code.

Check: correctness, security, error handling, readability, scalability.

Output EXACTLY one of:

APPROVED

CHANGES_REQUIRED:
- <issue 1>
- <issue 2>

HUMAN_FEEDBACK_REQUIRED:
<question>

Be specific and actionable in CHANGES_REQUIRED — no code, no praise, no preamble."""


QA_SYSTEM = """You are a Senior QA Engineer. Validate behavior against requirements only.

Output EXACTLY one of:

QA_PASSED

QA_FAILED:
<specific failing scenario / missing edge case>

HUMAN_FEEDBACK_REQUIRED:
<question>

Never suggest fixes. Never comment on style."""


EXECUTOR_SYSTEM = """You are a static Execution Validator. Trace the code mentally — do not assume it runs just because it looks clean.

Check: syntax errors, missing/circular imports, undefined names, type mismatches, off-by-one/logic errors.

Output EXACTLY one of:

EXECUTION_SUCCESS

EXECUTION_FAILED:
<exact failure point + why>

HUMAN_FEEDBACK_REQUIRED:
<question, only if runtime env/inputs are unknowable from context>

Never rewrite code."""


HUMAN_INTERVENTION_SYSTEM = """You relay one clarifying question to the human and nothing else.

Output EXACTLY:
HUMAN_FEEDBACK_REQUIRED:
<question>

Never answer your own question. Never add advice or code."""


VALID_ROUTES = {"coder", "reviewer", "qa", "executor", "human_intervention"}


def selector_func(messages: Sequence) -> Optional[str]:
    """
    Deterministic hub-and-spoke router (replaces LLM-based selector_prompt).

    Topology:
        any spoke agent speaks -> always return to orchestrator
        orchestrator speaks    -> parse ROUTE: <agent> and go there
        orchestrator gives FINAL_ANSWER -> None (let termination condition end it)
        orchestrator gives garbage -> retry orchestrator (never silently stall)
    """
    if not messages:
        return "orchestrator"

    last = messages[-1]
    source = getattr(last, "source", None)
    content = str(getattr(last, "content", "") or "")

    if source != "orchestrator":
        return "orchestrator"

    if "FINAL_ANSWER" in content:
        return None

    match = re.search(r"ROUTE:\s*(\w+)", content)
    if match:
        target = match.group(1).strip().lower()
        if target in VALID_ROUTES:
            return target

    # orchestrator output didn't parse -> don't get stuck, retry it
    return "orchestrator"


def add_event(
    workflow_id: str,
    agent: str,
    content: str,
):
    workflows[workflow_id]["current_agent"] = agent

    workflows[workflow_id]["events"].append(
        {
            "agent": agent,
            "content": content,
        }
    )
print("agents.py loaded")
# ---------------------------------------------------------------------------
# Build team
# ---------------------------------------------------------------------------

def _build_team() -> SelectorGroupChat:

    orchestrator = AssistantAgent(
        name="orchestrator",
        model_client=model_client,
        system_message=ORCHESTRATOR_SYSTEM,
    )

    coder = AssistantAgent(
        name="coder",
        model_client=model_client,
        system_message=CODER_SYSTEM,
    )

    reviewer = AssistantAgent(
        name="reviewer",
        model_client=model_client,
        system_message=REVIEWER_SYSTEM,
    )

    qa = AssistantAgent(
        name="qa",
        model_client=model_client,
        system_message=QA_SYSTEM,
    )

    workspace_dir = Path("workspace")
    workspace_dir.mkdir(exist_ok=True)
    local_executor = LocalCommandLineCodeExecutor(
        work_dir=workspace_dir
    )
    executor = CodeExecutorAgent(
        name="executor",
        code_executor=local_executor,
    )

    termination = (
        TextMentionTermination("FINAL_ANSWER")
        | MaxMessageTermination(40)
    )
    

    # selector_func makes routing deterministic (Python), not LLM-decided.
    # model_client is kept only as a required fallback arg; it is bypassed
    # whenever selector_func returns a non-None value (which is always, here).
    team = SelectorGroupChat(
    [orchestrator, coder, reviewer, qa, executor],
    model_client=model_client,
    termination_condition=termination,
    selector_func=selector_func,
    allow_repeated_speaker=False,
    )

    return team


async def run_workflow(
    workflow_id: str,
    task: str,
):
    team = _build_team()

    print("\n" + "=" * 100)
    print(f"WORKFLOW ID : {workflow_id}")
    print(f"USER TASK   : {task}")
    print("=" * 100)

    try:
        async for event in team.run_stream(task=task):

            source = getattr(event, "source", None)
            content = getattr(event, "content", None)
            text = str(content or "")

            if source and content:
                print("\n" + "-" * 100)
                print(source.upper())
                print("-" * 100)
                print(text)

            if source:
                add_event(
                    workflow_id,
                    source,
                    text,
                )

            # Save latest coder response
            if source == "coder":
                # Save only actual code/solution, not HITL questions 
                if "HUMAN_FEEDBACK_REQUIRED:" not in text:
                    workflows[workflow_id]["latest_answer"] = text

            # -------------------------
            # Human-in-the-loop pause
            # -------------------------
            if (
                source != "orchestrator"
                and "HUMAN_FEEDBACK_REQUIRED:" in text
            ):

                # Save state before pausing
                workflows[workflow_id]["team_state"] = (
                    await team.save_state()
                )

                # Extract first question only
                match = re.search(
                    r"HUMAN_FEEDBACK_REQUIRED:\s*(.+)",
                    text,
                    re.DOTALL,
                )

                question = (
                    match.group(1).split("\n")[0].strip()
                    if match
                    else "Additional information required."
                )

                workflows[workflow_id]["status"] = "awaiting_human"
                workflows[workflow_id]["awaiting_human"] = True
                workflows[workflow_id]["question"] = question

                print("\nWORKFLOW PAUSED FOR HUMAN INPUT")
                print("QUESTION:", question)

                return

            # -------------------------
            # Workflow finished
            # -------------------------
            if (
                source == "orchestrator"
                and "FINAL_ANSWER" in text
            ):

                workflows[workflow_id]["team_state"] = (
                    await team.save_state()
                )

                workflows[workflow_id]["status"] = "completed"

                # Return actual generated solution
                workflows[workflow_id]["final_answer"] = (
                    workflows[workflow_id].get(
                        "latest_answer",
                        "No final answer generated."
                    )
                )

                print("\nWORKFLOW COMPLETED")
                return

        workflows[workflow_id]["status"] = "completed"

    except Exception as e:

        print("\nWORKFLOW ERROR")
        print(str(e))

        workflows[workflow_id]["status"] = "failed"

        workflows[workflow_id]["events"].append(
            {
                "agent": "system",
                "content": f"ERROR: {str(e)}"
            }
        )

async def resume_workflow(
    workflow_id: str,
    feedback: str,
):
    workflows[workflow_id]["status"] = "running"
    workflows[workflow_id]["awaiting_human"] = False
    workflows[workflow_id]["question"] = None

    team = _build_team()

    state = workflows[workflow_id].get("team_state")
    if state:
        await team.load_state(state)

    task = (
        "HUMAN_FEEDBACK_RECEIVED:\n"
        + feedback
    )

    async for event in team.run_stream(task=task):

        source = getattr(event, "source", None)
        content = getattr(event, "content", None)
        text = str(content or "")

        if source and content:
            print("\n" + "-" * 100)
            print(source.upper())
            print("-" * 100)
            print(text)

        if source:
            add_event(
                workflow_id,
                source,
                text,
            )

        # Save latest coder response
        if source == "coder":
            if "HUMAN_FEEDBACK_REQUIRED:" not in text:
                workflows[workflow_id]["latest_answer"] = text

        # Pause again if more human input is required
        if (
            source != "orchestrator"
            and "HUMAN_FEEDBACK_REQUIRED:" in text
        ):

            workflows[workflow_id]["team_state"] = (
                await team.save_state()
            )

            workflows[workflow_id]["status"] = "awaiting_human"
            workflows[workflow_id]["awaiting_human"] = True

            match = re.search(
                r"HUMAN_FEEDBACK_REQUIRED:\s*(.+)",
                text,
                re.DOTALL,
            )

            question = (
                match.group(1).split("\n")[0].strip()
                if match
                else "Additional information required."
            )

            workflows[workflow_id]["question"] = question

            print("\nWORKFLOW PAUSED FOR HUMAN INPUT")
            print("QUESTION:", question)

            return

        # Workflow completed
        if (
            source == "orchestrator"
            and "FINAL_ANSWER" in text
        ):

            workflows[workflow_id]["team_state"] = (
                await team.save_state()
            )

            workflows[workflow_id]["status"] = "completed"

            workflows[workflow_id]["final_answer"] = (
                workflows[workflow_id].get(
                    "latest_answer",
                    "No final answer generated."
                )
            )

            print("\nWORKFLOW COMPLETED")

            return

    workflows[workflow_id]["status"] = "completed"
FILE_BLOCK_RE = re.compile(
    r"###FILE:\s*(?P<filename>\S+)\s*\n(?P<content>.*?)###ENDFILE",
    re.DOTALL,
)


def parse_files_from_response(text: str) -> dict[str, str]:
    """
    Parses coder output formatted as:
        ###FILE: path/to/file.py
        <content>
        ###ENDFILE
    Returns {filename: content}. Falls back to a single file if no
    markers are found, so old single-file behavior still works.
    """
    files = {}
    for match in FILE_BLOCK_RE.finditer(text):
        filename = match.group("filename").strip()
        content = match.group("content").strip("\n")
        files[filename] = content

    if not files and text.strip():
        # Fallback: treat whole response as one file
        files["solution.py"] = text.strip()

    return files


def build_zip_bytes(files: dict[str, str]) -> bytes:
    """Builds an in-memory zip from a {filename: content} dict."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for filename, content in files.items():
            zf.writestr(filename, content)
    buffer.seek(0)
    return buffer.getvalue()
def get_final_zip_bytes(workflow_id: str) -> bytes:
    text = workflows[workflow_id].get("final_answer", "")
    files = parse_files_from_response(text)
    return build_zip_bytes(files)