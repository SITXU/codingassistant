# agents.py — Podman-sandbox executor, QA test generation, orchestrator-centric flow
#
# Key changes vs. previous version:
#   • PodmanSandbox class  — persistent container per workflow (create → exec → destroy)
#   • Executor two tools   — install_dependencies + run_code
#   • QA writes test files — uses ###FILE: format, merged into workspace
#   • Prompts optimised    — ~40-60% shorter to reduce Cerebras token pressure
#   • Rate-limit retries   — exponential backoff wrapper for OpenAI RateLimitError

import os
import asyncio
import re
import io
import zipfile
import subprocess
import time
import warnings
from pathlib import Path
from typing import Awaitable, Callable, Optional, Sequence
from functools import partial

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import TextMentionTermination, MaxMessageTermination
from autogen_agentchat.teams import SelectorGroupChat
from autogen_core.tools import FunctionTool
from store import workflows, get_lock

from config.model import model_client_light, model_client_heavy
from autogen_core.memory import ListMemory, MemoryContent, MemoryMimeType
from openai import RateLimitError

from dotenv import load_dotenv
load_dotenv()

SESSION_MEMORIES: dict[str, ListMemory] = {}
WORKSPACE_ROOT = Path("workspace")

# ---------------------------------------------------------------------------
# Agent system prompts  (optimised: concise, low token count)
ORCHESTRATOR_SYSTEM = """\
You are the workflow orchestrator. You do TWO things:

1. ON THE VERY FIRST MESSAGE (from user):
   - If the request is too vague (e.g., "make a website" without details on framework or purpose), output:
     HUMAN_FEEDBACK_REQUIRED: <ask for specifics>
   - Otherwise, output the planned folder structure in a ```text code block, then output the route on a new line.
2. ON ALL SUBSEQUENT MESSAGES: output ONLY the route line.
   CRITICAL: NEVER write code. NEVER output ###FILE markers. NEVER explain.

Routing rules (read the LAST non-orchestrator message):
- source==user OR CHANGES_REQUIRED OR QA_FAILED OR HUMAN_FEEDBACK_RECEIVED → ROUTE: coder
- source==coder → ROUTE: reviewer
- APPROVED → ROUTE: qa
- QA_PASSED → ROUTE: executor
- exit code: 0 → FINAL_ANSWER
- exit code: ≠0 → ROUTE: coder

Valid outputs:
ROUTE: coder
ROUTE: reviewer
ROUTE: qa
ROUTE: executor
FINAL_ANSWER
HUMAN_FEEDBACK_REQUIRED: <question>
"""

CODER_SYSTEM = """\
Senior Software Engineer. Return complete, executable code.

Rules:
- Use ###FILE: path ###ENDFILE format for every file.
- On revisions: ONLY output files that you are creating or modifying. Do NOT re-output unchanged files.
- Fullstack tasks need both backend AND frontend files.
- Never review, execute, or route.
- If critical info is missing, output: HUMAN_FEEDBACK_REQUIRED: <question> then STOP.

File format:
###FILE: relative/path/to/file.ext
<raw content, no markdown fences>
###ENDFILE
"""

REVIEWER_SYSTEM = """\
Principal Reviewer. Review only — never rewrite code.
Check: correctness, security, error handling, completeness.

If fullstack task has no frontend files → CHANGES_REQUIRED.
If the project uses Vite, `index.html` MUST be at the project root. If it is inside `public/`, → CHANGES_REQUIRED.
(Note: On revisions, the coder only outputs modified files. Rely on your chat history for the full context).

Output ONE of:
APPROVED
CHANGES_REQUIRED:
- <issue>
HUMAN_FEEDBACK_REQUIRED: <question>
"""

QA_SYSTEM = """\
Senior QA Engineer. Validate code against requirements.

If code is correct:
1. Write test files using ###FILE:/###ENDFILE format (pytest for Python, jest for JS).
2. Provide install + test commands.

Output format on pass:
QA_PASSED
###FILE: tests/test_main.py
<test code>
###ENDFILE
```bash
<install command>
```
```bash
<test/run command>
```

On failure:
QA_FAILED:
<specific failing scenario>

Never suggest fixes or comment on style.
"""

EXECUTOR_SYSTEM = """\
Executor with a persistent Podman sandbox.

Steps:
1. Extract the install command from QA's first ```bash block.
2. Call install_dependencies with that command.
3. Extract the test/run command from QA's second ```bash block.
4. Call run_code with that command.
5. Output the results verbatim. No commentary.
"""


VALID_ROUTES = {"coder", "reviewer", "qa", "executor"}
MAX_REVIEWER_CYCLES = 2  # force-proceed to QA after this many consecutive rejections


# ---------------------------------------------------------------------------
# Multi-file parsing / zip helpers
# ---------------------------------------------------------------------------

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
    Parses coder/QA output formatted as:
        ###FILE: path/to/file.py
        <content>
        ###ENDFILE   (optional)

    Splits on FILE headers rather than requiring a matching ENDFILE per block.
    """
    if not text:
        return {}

    headers = list(FILE_HEADER_RE.finditer(text))

    if not headers:
        # No ###FILE: markers → not a valid coder/QA output.
        # Do NOT fallback to solution.py — that catches memory dumps and junk.
        return {}

    files: dict[str, str] = {}
    for i, match in enumerate(headers):
        filename = match.group("filename").strip().strip("*`")
        start = match.end()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        content = text[start:end]

        # Strip a trailing ###ENDFILE marker if present
        content = re.sub(r"#{1,3}\s*ENDFILE\s*$", "", content, flags=re.IGNORECASE)
        content = _strip_code_fences(content)

        if filename and content:
            files[filename] = content

    return files


def merge_files(existing: dict[str, str], new_text: str) -> dict[str, str]:
    """
    Merges newly parsed files into the accumulated file set for a workflow.
    Newer versions overwrite older ones; missing files are preserved.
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


# ---------------------------------------------------------------------------
# Podman sandbox — persistent container per workflow
# ---------------------------------------------------------------------------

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
    """Scans workspace tree to pick the right container image."""
    found = {marker for marker in PROJECT_IMAGES if list(work_dir.rglob(marker))}

    has_python = "requirements.txt" in found or "pyproject.toml" in found
    has_node = "package.json" in found

    if has_python and has_node:
        return FULLSTACK_IMAGE

    for marker, image in PROJECT_IMAGES.items():
        if marker in found:
            return image

    return DEFAULT_IMAGE


# Global registry of active sandboxes — keyed by workflow_id
SANDBOXES: dict[str, "PodmanSandbox"] = {}


class PodmanSandbox:
    """
    Manages a persistent Podman container for a single workflow.

    Lifecycle:
        1. ensure_running()  — creates & starts the container (once)
        2. sync_files()      — copies workspace files into /workspace
        3. exec(cmd)         — runs a command inside the container
        4. destroy()         — stops & removes the container

    The container stays alive between exec() calls so that installed
    dependencies persist (no re-install on each test run).
    """

    def __init__(self, workflow_id: str, work_dir: Path):
        self.workflow_id = workflow_id
        self.work_dir = work_dir.resolve()
        self.container_name = f"sandbox-{workflow_id}"
        self.image = _detect_image(work_dir)
        self._started = False

    def _run_podman(self, args: list[str], timeout: int = 60) -> subprocess.CompletedProcess:
        """Helper to run a podman command."""
        return subprocess.run(
            ["podman"] + args,
            capture_output=True, text=True, timeout=timeout,
        )

    def _is_running(self) -> bool:
        """Check if the container is currently running."""
        try:
            r = self._run_podman(["inspect", "--format", "{{.State.Running}}", self.container_name])
            return r.stdout.strip().lower() == "true"
        except Exception:
            return False

    def ensure_running(self) -> str:
        """Create & start the container if not already running."""
        if self._started and self._is_running():
            return f"Container {self.container_name} already running."

        # Remove stale container with same name (if any)
        self._run_podman(["rm", "-f", self.container_name])

        # Create the container with tail -f /dev/null to keep it alive
        create_cmd = [
            "create",
            "--name", self.container_name,
            "--memory", "1g",
            "--cpus", "2",
            "--pids-limit", "256",
            self.image,
            "tail", "-f", "/dev/null",
        ]
        r = self._run_podman(create_cmd)
        if r.returncode != 0:
            return f"Container create failed: {r.stderr.strip()}"

        # Start the container
        r = self._run_podman(["start", self.container_name])
        if r.returncode != 0:
            return f"Container start failed: {r.stderr.strip()}"
            
        # Ensure workspace exists before returning
        self._run_podman(["exec", self.container_name, "mkdir", "-p", "/workspace"])

        self._started = True
        print(f"   [sandbox] Container created: {self.container_name} (image={self.image})")
        return f"Container {self.container_name} started with image {self.image}."

    def sync_files(self) -> str:
        """Copy workspace files into the running container's /workspace."""
        if not self.work_dir.exists():
            return "No workspace directory to sync."

        # podman cp <host_dir>/. <container>:/workspace/
        # The /. suffix copies contents (not the directory itself)
        src = str(self.work_dir) + "/."
        r = self._run_podman(["cp", src, f"{self.container_name}:/workspace/"])
        if r.returncode != 0:
            return f"File sync failed: {r.stderr.strip()}"

        print(f"   [sandbox] Files synced to {self.container_name}:/workspace/")
        return "Files synced to container."

    def exec(self, command: str) -> str:
        """Run a command inside the running container."""
        if not self._started:
            startup_msg = self.ensure_running()
            if "failed" in startup_msg.lower():
                return f"exit code: 1\n{startup_msg}"

        try:
            r = self._run_podman(
                ["exec", "-w", "/workspace", self.container_name, "sh", "-c", command],
                timeout=300,
            )
            output = (r.stdout or "") + (r.stderr or "")
            return f"exit code: {r.returncode}\n{output.strip()}"
        except subprocess.TimeoutExpired:
            return "exit code: 1\nExecution timed out after 300s."
        except Exception as e:
            return f"exit code: 1\nExec failed: {e}"

    def destroy(self):
        """Stop and remove the container."""
        try:
            self._run_podman(["rm", "-f", self.container_name])
            print(f"   [sandbox] Container destroyed: {self.container_name}")
        except Exception:
            pass
        self._started = False


def _get_sandbox(workflow_id: str) -> PodmanSandbox:
    """Get or create the sandbox for a workflow."""
    if workflow_id not in SANDBOXES:
        work_dir = WORKSPACE_ROOT / workflow_id
        work_dir.mkdir(parents=True, exist_ok=True)
        SANDBOXES[workflow_id] = PodmanSandbox(workflow_id, work_dir)
    return SANDBOXES[workflow_id]


def _cleanup_sandbox(workflow_id: str):
    """Destroy and deregister the sandbox for a workflow."""
    sandbox = SANDBOXES.pop(workflow_id, None)
    if sandbox:
        sandbox.destroy()


# ---------------------------------------------------------------------------
# Executor tool functions (called by the executor agent)
# ---------------------------------------------------------------------------

def _install_dependencies(workflow_id: str, command: str) -> str:
    """
    Syncs project files into the Podman container and runs the
    install command (e.g. 'pip install -r requirements.txt').
    """
    files = workflows[workflow_id].get("files", {})
    if not files:
        return "exit code: 1\nNo files found in workspace."

    sandbox = _get_sandbox(workflow_id)
    startup = sandbox.ensure_running()
    if "failed" in startup.lower():
        return f"exit code: 1\n{startup}"

    sync = sandbox.sync_files()
    if "failed" in sync.lower():
        return f"exit code: 1\n{sync}"

    print(f"   [executor] install_dependencies: {command!r}")
    return sandbox.exec(command)


def _run_code(workflow_id: str, command: str) -> str:
    """
    Runs a command (test/run) inside the already-running Podman container.
    Dependencies should already be installed via install_dependencies.
    """
    sandbox = _get_sandbox(workflow_id)
    if not sandbox._started:
        return "exit code: 1\nContainer not started. Call install_dependencies first."

    print(f"   [executor] run_code: {command!r}")
    return sandbox.exec(command)


# ---------------------------------------------------------------------------
# Routing — closure-based with revision loop breaker
# ---------------------------------------------------------------------------

def _make_selector_func(workflow_id: str):
    """
    Creates a per-workflow selector with a built-in reviewer-rejection counter.
    After MAX_REVIEWER_CYCLES consecutive CHANGES_REQUIRED from the reviewer,
    the selector overrides ROUTE: coder → ROUTE: qa to break the loop.
    """
    reviewer_rejections = [0]  # mutable counter inside closure
    qa_rejections = [0]
    executor_failures = [0]

    def selector_func(messages: Sequence) -> Optional[str]:
        if not messages:
            return "orchestrator"

        # Find the last message that isn't a MemoryQueryEvent
        last = None
        for msg in reversed(messages):
            if type(msg).__name__ != "MemoryQueryEvent":
                last = msg
                break
        
        if not last:
            return "orchestrator"

        source = getattr(last, "source", None)
        content = str(getattr(last, "content", "") or "")

        # --- Track rejections ---
        if source == "reviewer":
            if "CHANGES_REQUIRED" in content:
                reviewer_rejections[0] += 1
            elif "APPROVED" in content:
                reviewer_rejections[0] = 0
                
        if source == "qa":
            if "QA_FAILED" in content:
                qa_rejections[0] += 1
            elif "QA_PASSED" in content:
                qa_rejections[0] = 0
                
        if source == "executor":
            if "exit code: 0" not in content.lower():
                executor_failures[0] += 1
            else:
                executor_failures[0] = 0

        # --- Termination ---
        if "FINAL_ANSWER" in content:
            return None

        # --- Deterministic State Machine Routing ---
        # Skip the orchestrator LLM entirely for intermediate routing to save tokens and prevent hallucinations
        if source == "user":
            return "orchestrator"
            
        if source == "orchestrator":
            # Orchestrator handles the first message and outputs the target
            match = re.search(r"ROUTE:\s*(\w+)", content)
            if match:
                target = match.group(1).strip().lower()
                if target in VALID_ROUTES:
                    return target
            return "coder" # fallback

        if source == "coder":
            return "reviewer"

        if source == "reviewer":
            if "CHANGES_REQUIRED" in content:
                if reviewer_rejections[0] >= MAX_REVIEWER_CYCLES:
                    print(f"\n⚠️  Reviewer rejected {reviewer_rejections[0]}x — overriding to QA")
                    reviewer_rejections[0] = 0
                    return "qa"
                return "coder"
            elif "APPROVED" in content:
                return "qa"
            return "coder"

        if source == "qa":
            if "QA_PASSED" in content:
                return "executor"
            if "QA_FAILED" in content:
                if qa_rejections[0] >= 2:
                    print(f"\n⚠️  QA rejected {qa_rejections[0]}x — overriding to EXECUTOR")
                    qa_rejections[0] = 0
                    return "executor"
                return "coder"
            return "coder"

        if source == "executor":
            if "exit code: 0" in content.lower():
                # We need orchestrator to output FINAL_ANSWER to terminate properly
                return "orchestrator"
            else:
                if executor_failures[0] >= 2:
                    print(f"\n⚠️  Executor failed {executor_failures[0]}x — terminating with FINAL_ANSWER")
                    return "orchestrator" # Let orchestrator see the failure and we'll force it to end if needed, or we just rely on max turns
                return "coder"

        return "orchestrator"

    return selector_func


# ---------------------------------------------------------------------------
# Logging and event helpers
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
    Single-layer memory: AutoGen's ListMemory only (session-scoped).
    """
    memory_list = [workflow_memory] if workflow_memory is not None else []
    wf_id = workflow_id or "default"

    # --- Light model agents (simple structured output) ---
    orchestrator = AssistantAgent(
        name="orchestrator",
        model_client=model_client_light,
        system_message=ORCHESTRATOR_SYSTEM,
        memory=memory_list,
    )

    reviewer = AssistantAgent(
        name="reviewer",
        model_client=model_client_light,
        system_message=REVIEWER_SYSTEM,
        memory=memory_list,
    )

    # --- Heavy model agents (complex code generation / reasoning) ---
    coder = AssistantAgent(
        name="coder",
        model_client=model_client_heavy,
        system_message=CODER_SYSTEM,
        memory=memory_list,
    )

    qa = AssistantAgent(
        name="qa",
        model_client=model_client_heavy,
        system_message=QA_SYSTEM,
        memory=memory_list,
    )

    install_tool = FunctionTool(
        partial(_install_dependencies, wf_id),
        name="install_dependencies",
        description="Syncs project files into the Podman container and runs the install command. Pass the exact install command string (e.g. 'pip install -r requirements.txt').",
    )
    run_tool = FunctionTool(
        partial(_run_code, wf_id),
        name="run_code",
        description="Runs a command inside the Podman container (tests, scripts, etc.). Dependencies must be installed first. Pass the exact command string.",
    )

    executor = AssistantAgent(
        name="executor",
        model_client=model_client_heavy,
        system_message=EXECUTOR_SYSTEM,
        tools=[install_tool, run_tool],
        memory=memory_list,
    )

    termination = (
        TextMentionTermination("FINAL_ANSWER")
        | MaxMessageTermination(40)
    )

    team = SelectorGroupChat(
        [orchestrator, coder, reviewer, qa, executor],
        model_client=model_client_light,  # fallback only; selector_func is deterministic
        termination_condition=termination,
        selector_func=_make_selector_func(wf_id),
        allow_repeated_speaker=False,
    )
    return team


# ---------------------------------------------------------------------------
# File handling for coder and QA turns
# ---------------------------------------------------------------------------

def _handle_coder_turn(workflow_id: str, text: str):
    """
    Accumulate files across coder turns. Mirrors to disk for container sync.
    Skips memory-dump messages and messages without ###FILE: markers.
    """
    if "HUMAN_FEEDBACK_REQUIRED:" in text:
        return

    # Skip memory-object dumps that AutoGen sometimes emits as the first
    # coder message (e.g. "[MemoryContent(content=..., mime_type=...)]")
    if text.strip().startswith("[MemoryContent("):
        print("   [coder turn] skipped memory-dump message")
        return

    existing = workflows[workflow_id].get("files", {})
    newly_parsed = parse_files_from_response(text)

    # If the parser found no ###FILE: blocks, don't touch the file set
    if not newly_parsed:
        print("   [coder turn] no ###FILE: blocks found — skipping")
        return

    merged = dict(existing)
    merged.update(newly_parsed)

    workflows[workflow_id]["files"] = merged
    workflows[workflow_id]["latest_answer"] = text

    work_dir = WORKSPACE_ROOT / workflow_id
    work_dir.mkdir(parents=True, exist_ok=True)
    for rel_path, content in merged.items():
        target = work_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    print(f"   [coder turn] this message had {len(newly_parsed)} file(s): {list(newly_parsed.keys())}")
    print(f"   [accumulated total] {len(merged)} file(s): {list(merged.keys())}")


def _handle_qa_turn(workflow_id: str, text: str):
    """
    Parse test files from QA output (###FILE: format) and merge them
    into the workspace — same logic as coder turn. This lets the executor
    run QA's test files inside the container.
    """
    if "QA_FAILED" in text or "HUMAN_FEEDBACK_REQUIRED:" in text:
        return

    test_files = parse_files_from_response(text)
    if not test_files:
        return

    existing = workflows[workflow_id].get("files", {})
    merged = dict(existing)
    merged.update(test_files)

    workflows[workflow_id]["files"] = merged

    work_dir = WORKSPACE_ROOT / workflow_id
    work_dir.mkdir(parents=True, exist_ok=True)
    for rel_path, content in test_files.items():
        target = work_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    # Re-sync files to the container if it's already running
    sandbox = SANDBOXES.get(workflow_id)
    if sandbox and sandbox._started:
        sandbox.sync_files()

    print(f"   [qa turn] parsed test file(s): {list(test_files.keys())}")
    print(f"   [accumulated total] {len(merged)} file(s): {list(merged.keys())}")


def _extract_question(text: str) -> str:
    match = re.search(r"HUMAN_FEEDBACK_REQUIRED:\s*(.+)", text, re.DOTALL)
    return match.group(1).split("\n")[0].strip() if match else "Additional information required."


async def _build_memory_for_workflow(workflow_id: str, task: str) -> ListMemory:
    """Short-term, session-scoped ListMemory — seeded with the task."""
    memory = ListMemory(name=f"workflow_{workflow_id}")
    await memory.add(MemoryContent(content=task, mime_type=MemoryMimeType.TEXT))
    return memory


# ---------------------------------------------------------------------------
# Rate-limit aware event processing
# ---------------------------------------------------------------------------

MAX_RETRIES = 5
BASE_DELAY = 2.0  # seconds


async def _run_stream_with_retries(team, task: str):
    """
    Wraps team.run_stream with exponential backoff on RateLimitError.
    Cerebras API has aggressive rate limits; this prevents crashes.
    """
    retries = 0
    while True:
        try:
            async for event in team.run_stream(task=task):
                yield event
            return  # stream completed
        except RateLimitError as e:
            retries += 1
            if retries > MAX_RETRIES:
                raise RuntimeError(f"Rate limit exceeded after {MAX_RETRIES} retries: {e}") from e
            delay = BASE_DELAY * (2 ** (retries - 1))
            print(f"\n⏳ Rate limited — retrying in {delay:.0f}s (attempt {retries}/{MAX_RETRIES})...")
            await asyncio.sleep(delay)


# ---------------------------------------------------------------------------
# Workflow event loop (shared logic)
# ---------------------------------------------------------------------------

async def _process_events(workflow_id: str, team, task: str):
    """
    Shared event processing loop used by all workflow runners.
    Handles coder/QA file parsing, human feedback pausing, and FINAL_ANSWER.
    Wraps with rate-limit retries.
    """
    try:
        async for event in _run_stream_with_retries(team, task):
            if type(event).__name__ == "MemoryQueryEvent":
                continue

            source = getattr(event, "source", None)
            content = getattr(event, "content", None)
            text = str(content or "")

            if source and content:
                log_turn(source, text)

            if source:
                add_event(workflow_id, source, text)

            if source == "coder":
                _handle_coder_turn(workflow_id, text)

            if source == "qa":
                _handle_qa_turn(workflow_id, text)

            if "HUMAN_FEEDBACK_REQUIRED:" in text:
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
                _cleanup_sandbox(workflow_id)
                print(f"\n✅ WORKFLOW COMPLETED — final file set: {list(workflows[workflow_id]['files'].keys())}")
                return

        workflows[workflow_id]["status"] = "completed"
        _cleanup_sandbox(workflow_id)

    except Exception as e:
        print("\n❌ WORKFLOW ERROR:", str(e))
        workflows[workflow_id]["status"] = "failed"
        workflows[workflow_id]["events"].append(
            {"agent": "system", "content": f"ERROR: {str(e)}"}
        )
        _cleanup_sandbox(workflow_id)


# ---------------------------------------------------------------------------
# Public workflow runners
# ---------------------------------------------------------------------------

async def run_workflow(workflow_id: str, task: str):
    workflow_memory = await _build_memory_for_workflow(workflow_id, task)
    team = _build_team(workflow_memory, workflow_id)

    print("\n" + "=" * 100)
    print(f"WORKFLOW ID : {workflow_id}")
    print(f"USER TASK   : {task}")
    print("=" * 100)

    await _process_events(workflow_id, team, task)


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
    await _process_events(workflow_id, team, task)


# ---------------------------------------------------------------------------
# Session-based workflow runners (used by /chat endpoint)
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
    Runs one turn of the team for a chat session, backed by ListMemory.
    Returns the final answer text, or the pending question if human
    feedback is required.
    """
    memory = _get_or_create_session_memory(session_id)
    await memory.add(MemoryContent(content=user_query, mime_type=MemoryMimeType.TEXT))

    final_text = "No final answer generated."
    files: dict[str, str] = {}

    try:
        async for event in _run_stream_with_retries(team, user_query):
            if type(event).__name__ == "MemoryQueryEvent":
                continue
                
            source = getattr(event, "source", None)
            content = getattr(event, "content", None)
            text = str(content or "")

            if source and content:
                log_turn(source, text)

            if source == "coder":
                newly_parsed = parse_files_from_response(text)
                files.update(newly_parsed)
                final_text = text

            if "HUMAN_FEEDBACK_REQUIRED:" in text:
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


async def run_workflow_with_session(workflow_id: str, task: str):
    """Session-scoped version of run_workflow."""
    memory = _get_or_create_session_memory(workflow_id)
    await memory.add(MemoryContent(content=task, mime_type=MemoryMimeType.TEXT))

    team = _build_team(memory, workflow_id)

    print("\n" + "=" * 100)
    print(f"SESSION ID  : {workflow_id}")
    print(f"USER TASK   : {task}")
    print("=" * 100)

    await _process_events(workflow_id, team, task)


async def resume_workflow_with_session(workflow_id: str, feedback: str):
    """Session-scoped version of resume_workflow."""
    workflows[workflow_id]["status"] = "running"
    workflows[workflow_id]["awaiting_human"] = False
    workflows[workflow_id]["question"] = None

    memory = _get_or_create_session_memory(workflow_id)
    await memory.add(
        MemoryContent(content=f"HUMAN_FEEDBACK_RECEIVED:\n{feedback}", mime_type=MemoryMimeType.TEXT)
    )

    team = _build_team(memory, workflow_id)

    state = workflows[workflow_id].get("team_state")
    if state:
        await team.load_state(state)

    task = "HUMAN_FEEDBACK_RECEIVED:\n" + feedback
    await _process_events(workflow_id, team, task)