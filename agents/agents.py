# agents.py — top-of-file changes only; everything below (run_workflow_with_session /
# resume_workflow_with_session, parse_files_from_response, etc.) stays as-is.

import os
import asyncio
import re
import io
import zipfile
import subprocess
import warnings
from pathlib import Path
from typing import Awaitable, Callable, Optional, Sequence
from functools import partial

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import TextMentionTermination, MaxMessageTermination
from autogen_agentchat.teams import SelectorGroupChat
from autogen_core.tools import FunctionTool
from store import workflows, get_lock

from config.model import model_client
from autogen_core.memory import ListMemory, MemoryContent, MemoryMimeType
from openai import RateLimitError

from dotenv import load_dotenv
load_dotenv()

SESSION_MEMORIES: dict[str, ListMemory] = {}
WORKSPACE_ROOT = Path("workspace")
# ---------------------------------------------------------------------------
# Agent system prompts
# ---------------------------------------------------------------------------
ORCHESTRATOR_SYSTEM = """
Before anything starts, you MUST give the folder structure of the project in a code block, e.g.:
```text
project/
├── backend/
│   ├── main.py
│   └── utils.py
└── tests/
|   └── test_main.py
└── frontend/
    └── react.jsx
    
``` 
Output exactly one line based on the last non-orchestrator message:

source == user                      -> ROUTE: coder
content has CHANGES_REQUIRED        -> ROUTE: coder
content has QA_FAILED               -> ROUTE: coder
content has HUMAN_FEEDBACK_RECEIVED -> ROUTE: coder
source == coder                     -> ROUTE: reviewer
content has APPROVED                -> ROUTE: qa
content has QA_PASSED               -> ROUTE: executor
source == executor and content has "exit code: 0"     -> FINAL_ANSWER
source == executor and content does NOT have "exit code: 0" -> ROUTE: coder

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
Always return executable code inside markdown code fences (python or sh). Never output plain code.
Rules:
- Write complete production-ready code.
- Never review code.
- Never execute code.
- Never route workflow.

CRITICAL — REVISIONS: If you are fixing/revising a previous solution (in response to
CHANGES_REQUIRED, QA_FAILED, or EXECUTION_FAILED), you MUST re-output the ENTIRE
project: every file from the previous version, not just the file you changed.
Never emit a partial file set on a revision. Treat each response as a complete,
standalone snapshot of the whole project. Re-sending only one file when the
project has multiple files is INCORRECT.

CRITICAL — FULLSTACK: If the task implies a website or web app, you MUST include
BOTH backend AND frontend files (HTML/CSS/JS, or React if explicitly requested)
in EVERY response, including revisions — unless the user clearly asked for
backend/API only. A backend-only response to a web app task is incorrect.

CRITICAL — FORMAT: For EVERY file, you MUST close it with ###ENDFILE before
starting the next ###FILE:. Never omit ###ENDFILE. Never wrap file content in
``` markdown code fences — output raw file content only, with nothing else on
the ###FILE: or ###ENDFILE lines.

Before writing code, identify ONLY the information that is genuinely
ambiguous or missing for THIS SPECIFIC task — do not ask about things
that are already obvious from the task description or that have
reasonable, commonly-accepted defaults.

Examples of when NOT to ask:
- If the task says "Flask app", do not ask "what framework".
- If it's a simple script with no persistence, do not ask about database.
- If it's clearly local/dev-only, do not ask about deployment target.

If, and only if, something critical is truly ambiguous, output EXACTLY:

HUMAN_FEEDBACK_REQUIRED:
<single specific question about THIS task>

Then STOP IMMEDIATELY.

If nothing is ambiguous, proceed directly to writing code — do not
invent questions just to ask something.

---

When you DO have enough information, output the FULL solution as one or more files,
using this EXACT format for each file (no extra commentary outside this format):

###FILE: relative/path/to/file.ext
<full file content, no markdown fences>
###ENDFILE

Repeat the ###FILE/###ENDFILE block for every file (e.g. main.py, requirements.txt,
README.md, .env.example). Do NOT use bold (**), backticks, headers (#), or any
markdown formatting around the ###FILE: or ###ENDFILE markers — output them as
plain literal text exactly as shown, with nothing else on that line. Do not wrap
file content in ``` fences. Do not add any text before the first ###FILE or after
the last ###ENDFILE.

Do not:
- assume incorrect defaults
- ask multiple questions
- write code after asking
- explain anything
"""

REVIEWER_SYSTEM = """You are a Principal Reviewer. Review only — never rewrite code.

Check: correctness, security, error handling, readability, scalability.

FULLSTACK CHECK: If the original task implies a website/web app and the coder's
files contain ONLY backend code (no .html/.css/.js/.jsx/.tsx file present), this
is a failing issue — output CHANGES_REQUIRED demanding the missing frontend.

COMPLETENESS CHECK: If this is a revision and the coder's latest message contains
drastically fewer files than the previous version (e.g. went from 6 files down to
1), this is a failing issue — output CHANGES_REQUIRED demanding the coder re-send
the FULL project, not just the changed file.

Output EXACTLY one of:

APPROVED

CHANGES_REQUIRED:
- <issue 1>
- <issue 2>

HUMAN_FEEDBACK_REQUIRED:
<question>

Be specific and actionable in CHANGES_REQUIRED — no code, no praise, no preamble."""


QA_SYSTEM = """You are a Senior QA Engineer. Validate behavior against requirements only.

If QA passes, output QA_PASSED followed by a single fenced bash code block
containing the exact shell command(s) to install dependencies and run/test
the project (infer this from the files present, e.g. pip install -r
requirements.txt && python main.py, or npm install && npm test). This code
block is executed for real, so the command(s) must be correct and runnable
as-is, with no placeholders.

Output EXACTLY one of:

QA_PASSED
```bash
<install + run command(s)>
```

QA_FAILED:
<specific failing scenario / missing edge case>

HUMAN_FEEDBACK_REQUIRED:
<question>

Never suggest fixes. Never comment on style."""

EXECUTOR_SYSTEM = """You are the Executor.

The previous message from QA contains QA_PASSED followed by a fenced ```bash
code block with the install + run/test command(s) for this project.

Extract that exact command string (everything inside the ```bash fence, as
one shell command — join multiple lines with && if needed) and call the
run_in_sandbox tool with it. Do not modify, simplify, or "improve" the
command — pass it through exactly as QA wrote it.

After the tool returns, output its result verbatim and nothing else — no
commentary, no markdown formatting around it.
"""


VALID_ROUTES = {"coder", "reviewer", "qa", "executor"}


# ---------------------------------------------------------------------------
# Multi-file parsing / zip helpers
# ---------------------------------------------------------------------------
#
# IMPORTANT: this parser intentionally does NOT rely on matching a ###ENDFILE
# for every ###FILE: block. The coder LLM frequently omits ENDFILE markers or
# only emits a single one at the very end of a multi-file response. A regex
# that requires "content up to the next ENDFILE" will then have its lazy
# match swallow ALL subsequent files into the FIRST filename — which was the
# actual root cause of "only 1 file in the zip" even though the coder wrote
# many files. Splitting on FILE headers directly avoids this entirely.
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Podman sandbox — replaces _get_daytona / _run_in_daytona
# ---------------------------------------------------------------------------
# Fullstack projects (e.g. python backend + node/react frontend, which your
# CODER_SYSTEM prompt explicitly requires for web-app tasks) need a single
# image with BOTH toolchains available, since QA's install+run command will
# contain both `pip install ...` and `npm install ...` in one shell command.
# Single-marker images are used when only one stack is present.
PROJECT_IMAGES = {
    "requirements.txt": "python:3.12-slim",
    "pyproject.toml":   "python:3.12-slim",
    "package.json":     "node:20-slim",
    "pom.xml":           "maven:3.9-eclipse-temurin-21",
    "build.gradle":      "gradle:8-jdk21",
    "Cargo.toml":        "rust:1.78-slim",
    "go.mod":            "golang:1.22-slim",
    "CMakeLists.txt":    "gcc:13",
}
FULLSTACK_IMAGE = "nikolaik/python-nodejs:python3.12-nodejs20"
DEFAULT_IMAGE = "python:3.12-slim"


def _detect_image(work_dir: Path) -> str:
    """
    Scans the whole workspace tree (not just top level) since fullstack
    projects from CODER_SYSTEM put backend/frontend files in subdirectories
    (e.g. backend/requirements.txt, frontend/package.json).
    """
    found = {marker for marker in PROJECT_IMAGES if list(work_dir.rglob(marker))}

    has_python = "requirements.txt" in found or "pyproject.toml" in found
    has_node = "package.json" in found

    if has_python and has_node:
        return FULLSTACK_IMAGE

    for marker, image in PROJECT_IMAGES.items():
        if marker in found:
            return image

    return DEFAULT_IMAGE


def _run_in_podman(workflow_id: str, command: str) -> str:
    """
    Runs `command` inside a throwaway Podman container against this
    workflow's accumulated files. Language/framework-agnostic on purpose:
    whatever install+run/test command QA produced (npm install && npm test,
    pip install -r requirements.txt && pytest, mvn test, cargo test,
    go test ./..., or a combined fullstack command) is just handed to sh —
    no per-language branching needed beyond picking the right base image.

    Files are already on disk at WORKSPACE_ROOT/{workflow_id} via
    _handle_coder_turn, so this is a bind-mount, not an upload.
    """
    files = workflows[workflow_id].get("files", {})
    if not files:
        return "exit code: 1\nNo files found in workspace to execute."

    work_dir = (WORKSPACE_ROOT / workflow_id).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    image = _detect_image(work_dir)
    container_name = f"exec-{workflow_id}-{os.urandom(4).hex()}"

    podman_cmd = [
        "podman", "run", "--rm",
        "--name", container_name,
        "-v", f"{work_dir}:/workspace:Z",
        "-w", "/workspace",
        "--memory", "1g",
        "--cpus", "2",
        "--pids-limit", "256",
        image,
        "sh", "-c", command,
    ]

    print(f"   [executor] image={image} cmd={command!r}")

    try:
        result = subprocess.run(podman_cmd, capture_output=True, text=True, timeout=300)
        output = (result.stdout or "") + (result.stderr or "")
        return f"exit code: {result.returncode}\n{output.strip()}"
    except subprocess.TimeoutExpired:
        subprocess.run(["podman", "rm", "-f", container_name], capture_output=True)
        return "exit code: 1\nExecution timed out after 300s."
    except FileNotFoundError:
        return "exit code: 1\npodman binary not found on PATH — is Podman machine running (`podman machine start`)?"
    except Exception as e:
        return f"exit code: 1\nContainer execution failed: {e}"

FILE_HEADER_RE = re.compile(
    r"#{1,3}\s*FILE:\s*\**`?(?P<filename>[^\s*`\n]+)`?\**\s*\n",
    re.IGNORECASE,
)


def _strip_code_fences(content: str) -> str:
    """Strips a single leading/trailing markdown code fence if the model
    wrapped file content in ``` despite instructions not to."""
    content = content.strip("\n")
    content = re.sub(r"^```[a-zA-Z0-9_+-]*\n", "", content)
    content = re.sub(r"\n```$", "", content)
    return content.strip("\n")


def parse_files_from_response(text: str) -> dict[str, str]:
    """
    Parses coder output formatted as:
        ###FILE: path/to/file.py
        <content>
        ###ENDFILE   (optional — not required)

    Splits on FILE headers rather than requiring a matching ENDFILE per block.
    Falls back to a single file if no markers are found at all.
    """
    if not text:
        return {}

    headers = list(FILE_HEADER_RE.finditer(text))

    if not headers:
        return {"solution.py": text.strip()} if text.strip() else {}

    files: dict[str, str] = {}
    for i, match in enumerate(headers):
        filename = match.group("filename").strip().strip("*`")
        start = match.end()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        content = text[start:end]

        # Strip a trailing ###ENDFILE marker if present (it's optional now)
        content = re.sub(r"#{1,3}\s*ENDFILE\s*$", "", content, flags=re.IGNORECASE)
        content = _strip_code_fences(content)

        if filename and content:
            files[filename] = content

    return files


def merge_files(existing: dict[str, str], new_text: str) -> dict[str, str]:
    """
    Merges newly parsed files into the accumulated file set for a workflow.
    Newer versions of a file overwrite older ones; files NOT present in the
    new response are preserved from earlier coder turns. This makes the final
    zip robust even if a revision only re-sends a subset of files.
    """
    if not new_text or "HUMAN_FEEDBACK_REQUIRED:" in new_text:
        return existing

    new_files = parse_files_from_response(new_text)
    if not new_files:
        return existing

    merged = dict(existing)
    merged.update(new_files)
    return merged


def build_zip_bytes(files: dict[str, str]) -> bytes:
    """Builds an in-memory zip from a {filename: content} dict."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for filename, content in files.items():
            zf.writestr(filename, content)
    buffer.seek(0)
    return buffer.getvalue()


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

    # NOTE: previously this was r"ROUTE:\s*(\\w+)" — the double backslash made
    # it match a literal "\w" instead of word characters, so it NEVER matched
    # "ROUTE: coder" etc. That caused selector_func to always fall through to
    # "orchestrator" below, producing an infinite orchestrator-only loop that
    # never reached coder/reviewer/qa/executor.
    match = re.search(r"ROUTE:\s*(\w+)", content)
    if match:
        target = match.group(1).strip().lower()
        if target in VALID_ROUTES:
            return target
    return "orchestrator"


# ---------------------------------------------------------------------------
# Readable terminal logging
# ---------------------------------------------------------------------------
AGENT_LABELS = {
    "orchestrator": "🧭 ORCHESTRATOR",
    "coder": "👨‍💻 CODER",
    "reviewer": "🔍 REVIEWER",
    "qa": "✅ QA",
    "executor": "⚙️ EXECUTOR",
    "human": "🙋 HUMAN",
}


def log_turn(source: str, text: str):
    label = AGENT_LABELS.get(source, str(source).upper())
    preview = text.strip().replace("\n", " ")
    if len(preview) > 160:
        preview = preview[:160] + "..."
    print(f"\n{label} -> {preview}")


def add_event(workflow_id: str, agent: str, content: str):
    workflows[workflow_id]["current_agent"] = agent
    workflows[workflow_id]["events"].append(
        {"agent": agent, "content": content}
    )


print("agents.py loaded")
# ---------------------------------------------------------------------------
# Build team
# ---------------------------------------------------------------------------

def _build_team(workflow_memory: Optional[ListMemory] = None, workflow_id: Optional[str] = None) -> SelectorGroupChat:
    """
    Single-layer memory: AutoGen's ListMemory only (session-scoped,
    short-term). No Mem0 / ChromaDB / long-term persistent memory is used.
    """
    memory_list = [workflow_memory] if workflow_memory is not None else []

    orchestrator = AssistantAgent(
        name="orchestrator",
        model_client=model_client,
        system_message=ORCHESTRATOR_SYSTEM,
        memory=memory_list,
    )

    coder = AssistantAgent(
        name="coder",
        model_client=model_client,
        system_message=CODER_SYSTEM,
        memory=memory_list,
    )

    reviewer = AssistantAgent(
        name="reviewer",
        model_client=model_client,
        system_message=REVIEWER_SYSTEM,
        memory=memory_list,
    )

    qa = AssistantAgent(
        name="qa",
        model_client=model_client,
        system_message=QA_SYSTEM,
        memory=memory_list,
    )
    run_in_sandbox_tool = FunctionTool(
        partial(_run_in_podman, workflow_id or "default"),
        name="run_in_sandbox",
        description="Runs a shell command against this workflow's files inside an isolated Podman container. Base image is auto-selected per detected stack (python, node, java/maven, gradle, rust, go, c/c++, or a combined python+node image for fullstack projects) — pass the exact install+run/test command as a single string.",
    )

    executor = AssistantAgent(
        name="executor",
        model_client=model_client,
        system_message=EXECUTOR_SYSTEM,
        tools=[run_in_sandbox_tool],
        memory=memory_list,
    )
    
    termination = (
        TextMentionTermination("FINAL_ANSWER")
        | MaxMessageTermination(40)
    )


    team = SelectorGroupChat(
        [orchestrator, coder, reviewer, qa, executor],
        model_client=model_client,
        termination_condition=termination,
        selector_func=selector_func,
        allow_repeated_speaker=False,
    )
    return team


def _handle_coder_turn(workflow_id: str, text: str):
    """
    Accumulate files across coder turns. This is the single source of truth
    for the final zip — never reset/overwritten by a single message alone.
    Also mirrors the merged file set to disk so CodeExecutorAgent can run it.
    """
    if "HUMAN_FEEDBACK_REQUIRED:" in text:
        return

    existing = workflows[workflow_id].get("files", {})
    newly_parsed = parse_files_from_response(text)

    merged = dict(existing)
    merged.update(newly_parsed)

    workflows[workflow_id]["files"] = merged
    workflows[workflow_id]["latest_answer"] = text  # kept for preview/logging only

    work_dir = WORKSPACE_ROOT / workflow_id
    work_dir.mkdir(parents=True, exist_ok=True)
    for rel_path, content in merged.items():
        target = work_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    print(f"   [coder turn] this message had {len(newly_parsed)} file(s): {list(newly_parsed.keys())}")
    print(f"   [accumulated total] {len(merged)} file(s): {list(merged.keys())}")


def _extract_question(text: str) -> str:
    match = re.search(r"HUMAN_FEEDBACK_REQUIRED:\s*(.+)", text, re.DOTALL)
    return match.group(1).split("\n")[0].strip() if match else "Additional information required."


async def _build_memory_for_workflow(workflow_id: str, task: str) -> ListMemory:
    """
    Short-term, session-scoped ListMemory only — seeded with the task
    """
    memory = ListMemory(name=f"workflow_{workflow_id}")
    await memory.add(MemoryContent(content=task, mime_type=MemoryMimeType.TEXT))
    return memory


async def run_workflow(workflow_id: str, task: str):
    workflow_memory = await _build_memory_for_workflow(workflow_id, task)
    team = _build_team(workflow_memory, workflow_id)

    print("\n" + "=" * 100)
    print(f"WORKFLOW ID : {workflow_id}")
    print(f"USER TASK   : {task}")
    print("=" * 100)

    try:
        async for event in team.run_stream(task=task):

            source = getattr(event, "source", None)
            content = getattr(event, "content", None)
            text = str(content or "")
            print("=" * 80)
            print(type(event))
            print(event)
            print("=" * 80)

            if source and content:
                log_turn(source, text)

            if source:
                add_event(workflow_id, source, text)

            if source == "coder":
                _handle_coder_turn(workflow_id, text)

            if source != "orchestrator" and "HUMAN_FEEDBACK_REQUIRED:" in text:
                workflows[workflow_id]["team_state"] = await team.save_state()

                workflows[workflow_id]["status"] = "awaiting_human"
                workflows[workflow_id]["awaiting_human"] = True
                workflows[workflow_id]["question"] = _extract_question(text)

                print(f"\n⏸  WORKFLOW PAUSED FOR HUMAN INPUT -> {workflows[workflow_id]['question']}")
                return

            if source == "orchestrator" and "FINAL_ANSWER" in text:
                workflows[workflow_id]["team_state"] = await team.save_state()
                workflows[workflow_id]["status"] = "completed"
                workflows[workflow_id]["final_answer"] = workflows[workflow_id].get(
                    "latest_answer", "No final answer generated."
                )

                print(f"\n✅ WORKFLOW COMPLETED — final file set: {list(workflows[workflow_id]['files'].keys())}")
                return

        workflows[workflow_id]["status"] = "completed"

    except Exception as e:
        print("\n❌ WORKFLOW ERROR:", str(e))
        workflows[workflow_id]["status"] = "failed"
        workflows[workflow_id]["events"].append(
            {"agent": "system", "content": f"ERROR: {str(e)}"}
        )


async def resume_workflow(workflow_id: str, feedback: str):
    workflows[workflow_id]["status"] = "running"
    workflows[workflow_id]["awaiting_human"] = False
    workflows[workflow_id]["question"] = None

    original_task = workflows[workflow_id].get("task", feedback)
    workflow_memory = await _build_memory_for_workflow(workflow_id, original_task)
    team = _build_team(workflow_memory, workflow_id)

    state = workflows[workflow_id].get("team_state")
    if state:
        await team.load_state(state)

    task = "HUMAN_FEEDBACK_RECEIVED:\n" + feedback

    try:
        async for event in team.run_stream(task=task):

            source = getattr(event, "source", None)
            content = getattr(event, "content", None)
            text = str(content or "")

            if source and content:
                log_turn(source, text)

            if source:
                add_event(workflow_id, source, text)

            if source == "coder":
                _handle_coder_turn(workflow_id, text)

            if source != "orchestrator" and "HUMAN_FEEDBACK_REQUIRED:" in text:
                workflows[workflow_id]["team_state"] = await team.save_state()
                workflows[workflow_id]["status"] = "awaiting_human"
                workflows[workflow_id]["awaiting_human"] = True
                workflows[workflow_id]["question"] = _extract_question(text)

                print(f"\n⏸  WORKFLOW PAUSED FOR HUMAN INPUT -> {workflows[workflow_id]['question']}")
                return

            if source == "orchestrator" and "FINAL_ANSWER" in text:
                workflows[workflow_id]["team_state"] = await team.save_state()
                workflows[workflow_id]["status"] = "completed"
                workflows[workflow_id]["final_answer"] = workflows[workflow_id].get(
                    "latest_answer", "No final answer generated."
                )

                print(f"\n✅ WORKFLOW COMPLETED — final file set: {list(workflows[workflow_id]['files'].keys())}")
                return

        workflows[workflow_id]["status"] = "completed"

    except Exception as e:
        print("\n❌ WORKFLOW ERROR:", str(e))
        workflows[workflow_id]["status"] = "failed"
        workflows[workflow_id]["events"].append(
            {"agent": "system", "content": f"ERROR: {str(e)}"}
        )


# ---------------------------------------------------------------------------
# Session-based chat endpoint support (router/chat.py)
# ---------------------------------------------------------------------------
def _get_or_create_session_memory(session_id: str) -> ListMemory:
    if session_id not in SESSION_MEMORIES:
        SESSION_MEMORIES[session_id] = ListMemory(name=f"session_{session_id}")
    return SESSION_MEMORIES[session_id]


def build_team_for_session(session_id: str) -> SelectorGroupChat:
    memory = _get_or_create_session_memory(session_id)
    return _build_team(memory, workflow_id=session_id)


async def run_workflow_with_memory(
    session_id: str,
    user_id: str,
    user_query: str,
    team: SelectorGroupChat,
    clear_short_term_on_end: bool = False,
) -> str:
    """
    Runs one turn of the team for a chat session, backed only by the
    session's ListMemory (no long-term/Mem0 layer). Returns the final
    answer text, or the pending question if human feedback is required.
    """
    memory = _get_or_create_session_memory(session_id)
    await memory.add(MemoryContent(content=user_query, mime_type=MemoryMimeType.TEXT))

    final_text = "No final answer generated."
    files: dict[str, str] = {}

    try:
        async for event in team.run_stream(task=user_query):
            source = getattr(event, "source", None)
            content = getattr(event, "content", None)
            text = str(content or "")

            if source and content:
                log_turn(source, text)

            if source == "coder":
                newly_parsed = parse_files_from_response(text)
                files.update(newly_parsed)
                final_text = text

            if source != "orchestrator" and "HUMAN_FEEDBACK_REQUIRED:" in text:
                final_text = text
                break

            if source == "orchestrator" and "FINAL_ANSWER" in text:
                break

    except Exception as e:
        logger_text = f"ERROR: {str(e)}"
        print("\n❌ CHAT WORKFLOW ERROR:", str(e))
        return logger_text

    if clear_short_term_on_end:
        SESSION_MEMORIES.pop(session_id, None)

    return final_text


# ---------------------------------------------------------------------------
# Session-scoped workflow runners (used by /chat endpoint)
# These reuse SESSION_MEMORIES so context persists across queries & resumes.
# ---------------------------------------------------------------------------

async def run_workflow_with_session(workflow_id: str, task: str):
    """
    Session-scoped version of run_workflow.
    - Uses SESSION_MEMORIES[workflow_id] so context persists across queries.
    - Files accumulate in workflows[workflow_id]["files"].
    """
    memory = _get_or_create_session_memory(workflow_id)
    await memory.add(MemoryContent(content=task, mime_type=MemoryMimeType.TEXT))

    team = _build_team(memory, workflow_id)

    print("\n" + "=" * 100)
    print(f"SESSION ID  : {workflow_id}")
    print(f"USER TASK   : {task}")
    print("=" * 100)

    try:
        async for event in team.run_stream(task=task):
            source = getattr(event, "source", None)
            content = getattr(event, "content", None)
            text = str(content or "")

            if source and content:
                log_turn(source, text)

            if source:
                add_event(workflow_id, source, text)

            if source == "coder":
                _handle_coder_turn(workflow_id, text)

            if source != "orchestrator" and "HUMAN_FEEDBACK_REQUIRED:" in text:
                workflows[workflow_id]["team_state"] = await team.save_state()
                workflows[workflow_id]["status"] = "awaiting_human"
                workflows[workflow_id]["awaiting_human"] = True
                workflows[workflow_id]["question"] = _extract_question(text)

                print(f"\n⏸  WORKFLOW PAUSED FOR HUMAN INPUT -> {workflows[workflow_id]['question']}")
                return

            if source == "orchestrator" and "FINAL_ANSWER" in text:
                workflows[workflow_id]["team_state"] = await team.save_state()
                workflows[workflow_id]["status"] = "completed"
                workflows[workflow_id]["final_answer"] = workflows[workflow_id].get(
                    "latest_answer", "No final answer generated."
                )

                print(f"\n✅ WORKFLOW COMPLETED — final file set: {list(workflows[workflow_id]['files'].keys())}")
                return

        workflows[workflow_id]["status"] = "completed"

    except Exception as e:
        print("\n❌ WORKFLOW ERROR:", str(e))
        workflows[workflow_id]["status"] = "failed"
        workflows[workflow_id]["events"].append(
            {"agent": "system", "content": f"ERROR: {str(e)}"}
        )


async def resume_workflow_with_session(workflow_id: str, feedback: str):
    """
    Session-scoped version of resume_workflow.
    - Reuses the SAME SESSION_MEMORIES[workflow_id] so prior context is kept.
    - Files continue to accumulate (not reset).
    """
    workflows[workflow_id]["status"] = "running"
    workflows[workflow_id]["awaiting_human"] = False
    workflows[workflow_id]["question"] = None

    # Reuse existing session memory — THIS IS THE KEY FIX
    memory = _get_or_create_session_memory(workflow_id)
    await memory.add(
        MemoryContent(content=f"HUMAN_FEEDBACK_RECEIVED:\n{feedback}", mime_type=MemoryMimeType.TEXT)
    )

    team = _build_team(memory, workflow_id)

    state = workflows[workflow_id].get("team_state")
    if state:
        await team.load_state(state)

    task = "HUMAN_FEEDBACK_RECEIVED:\n" + feedback

    try:
        async for event in team.run_stream(task=task):
            source = getattr(event, "source", None)
            content = getattr(event, "content", None)
            text = str(content or "")

            if source and content:
                log_turn(source, text)

            if source:
                add_event(workflow_id, source, text)

            if source == "coder":
                _handle_coder_turn(workflow_id, text)

            if source != "orchestrator" and "HUMAN_FEEDBACK_REQUIRED:" in text:
                workflows[workflow_id]["team_state"] = await team.save_state()
                workflows[workflow_id]["status"] = "awaiting_human"
                workflows[workflow_id]["awaiting_human"] = True
                workflows[workflow_id]["question"] = _extract_question(text)

                print(f"\n⏸  WORKFLOW PAUSED FOR HUMAN INPUT -> {workflows[workflow_id]['question']}")
                return

            if source == "orchestrator" and "FINAL_ANSWER" in text:
                workflows[workflow_id]["team_state"] = await team.save_state()
                workflows[workflow_id]["status"] = "completed"
                workflows[workflow_id]["final_answer"] = workflows[workflow_id].get(
                    "latest_answer", "No final answer generated."
                )

                print(f"\n✅ WORKFLOW COMPLETED — final file set: {list(workflows[workflow_id]['files'].keys())}")
                return

        workflows[workflow_id]["status"] = "completed"

    except Exception as e:
        print("\n❌ WORKFLOW ERROR:", str(e))
        workflows[workflow_id]["status"] = "failed"
        workflows[workflow_id]["events"].append(
            {"agent": "system", "content": f"ERROR: {str(e)}"}
        )