import asyncio
import warnings
from pathlib import Path
from typing import Awaitable, Callable, Optional

from autogen_agentchat.agents import AssistantAgent, CodeExecutorAgent, UserProxyAgent
from autogen_agentchat.agents._code_executor_agent import ApprovalResponse
from autogen_agentchat.base import TaskResult
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import SelectorGroupChat
from autogen_core import CancellationToken
from autogen_ext.code_executors.local import LocalCommandLineCodeExecutor

from config.model import model_client

warnings.filterwarnings("ignore", category=UserWarning, module="autogen_ext")
warnings.filterwarnings("ignore", message=".*LocalCommandLineCodeExecutor.*")

HumanInputFunc = Callable[[str, Optional[CancellationToken]], Awaitable[str]]
ExecutionApprovalFunc = Callable[[object], ApprovalResponse]
StreamEventFunc = Callable[[dict[str, str]], None]

APPROVED = "##HUMAN_APPROVED##"
MAX_REVISION_ROUNDS = 3


async def auto_human_input(prompt: str, cancellation_token=None) -> str:
    return APPROVED


async def terminal_human_input(prompt: str, cancellation_token=None) -> str:
    print("\n" + "=" * 60)
    print("[HUMAN CHECKPOINT] Reviewer is asking for approval.")
    print("=" * 60)
    print(f"\n{prompt}\n")
    print("=" * 60)
    print("Press Enter alone to approve, or type feedback for the Coder.")
    print("=" * 60)

    user_input = input("\nYour response: ").strip()
    return user_input or APPROVED


def auto_execution_approval(code_block) -> ApprovalResponse:
    return ApprovalResponse(approved=True, reason="Approved automatically by web mode.")


def terminal_execution_approval(code_block) -> ApprovalResponse:
    print("\n" + "=" * 60)
    print("[EXECUTION CHECKPOINT] Code is about to run locally.")
    print("=" * 60)

    code_text = getattr(code_block, "code", str(code_block))
    print(code_text)
    print("=" * 60)

    decision = input("Allow execution? (y/n): ").strip().lower()
    return ApprovalResponse(
        approved=(decision == "y"),
        reason="Approved in terminal." if decision == "y" else "Denied in terminal.",
    )


def _make_orchestrator() -> AssistantAgent:
    return AssistantAgent(
        name="Orchestrator",
        description="Plans work and summarizes results.",
        system_message="""You are the Orchestrator.

FIRST TURN:
- Analyze the user request.
- Break the task into steps.
- Tell the Coder exactly what to implement.

FINAL TURN:
- Summarize implementation, review, QA, and execution.
- Do NOT rewrite code.
- End with TERMINATE.

Keep responses concise. Do not add farewells.""",
        model_client=model_client,
    )


def _make_coder() -> AssistantAgent:
    return AssistantAgent(
        name="Coder",
        description="Writes implementation code.",
        system_message="""You are the Coder.

Implement the requested solution.

Requirements:
- Production-ready Python
- Complete runnable code
- Single python code block
- No placeholder code

Start your response with:

FINAL_IMPLEMENTATION

Only include the code block and a brief explanation.""",
        model_client=model_client,
    )


def _make_reviewer() -> AssistantAgent:
    return AssistantAgent(
        name="Reviewer",
        description="Reviews implementation.",
        system_message="""You are the Reviewer.

Review the implementation.

Check:
- correctness
- edge cases
- readability
- maintainability

If changes are required, start with:

##CHANGES_REQUIRED##

and explain the issues.

If implementation is acceptable, start with:

##APPROVED##""",
        model_client=model_client,
    )


def _make_qa() -> AssistantAgent:
    return AssistantAgent(
        name="QA",
        description="Creates tests and validates implementation.",
        system_message="""You are the QA Agent.

Create runnable pytest tests for the implementation and inspect likely runtime behavior.

Rules:
- Include one python code block containing tests that can be executed.
- Include the implementation under test in the same code block if needed.
- Keep tests self-contained.

If the implementation is testable and the tests cover important behavior, start with:

##QA_APPROVED##

If tests would fail or important coverage is missing, start with:

##QA_FAILED##

Then explain what must be fixed.""",
        model_client=model_client,
    )


def selector_fn(messages):
    if not messages:
        return "Orchestrator"

    last_msg = messages[-1]
    last_src = getattr(last_msg, "source", "user")
    last_content = str(getattr(last_msg, "content", ""))

    if last_src in ("user", "Orchestrator_task"):
        return "Orchestrator"

    if last_src == "Orchestrator":
        count = sum(1 for m in messages if getattr(m, "source", "") == "Orchestrator")
        return "Coder" if count == 1 else None

    if last_src == "Coder":
        return "Reviewer"

    if last_src == "Reviewer":
        if "##APPROVED##" in last_content:
            return "Human"
        review_failures = sum(
            1
            for m in messages
            if getattr(m, "source", "") == "Reviewer"
            and "##CHANGES_REQUIRED##" in str(getattr(m, "content", ""))
        )
        if review_failures >= 2:
            return "Human"
        return "Coder"

    if last_src == "Human":
        if APPROVED in last_content:
            return "QA"
        return "Coder"

    if last_src == "QA":
        if "##QA_APPROVED##" in last_content:
            return "Executioner"
        qa_failures = sum(
            1
            for m in messages
            if getattr(m, "source", "") == "QA"
            and "##QA_FAILED##" in str(getattr(m, "content", ""))
        )
        if qa_failures >= 2:
            return "Executioner"
        return "Coder"

    if last_src == "Executioner":
        content_lower = last_content.lower()
        failure_signals = ("traceback", "exception", "exited with an error", "exit code: 1")
        if any(signal in content_lower for signal in failure_signals):
            return "Coder"
        return "Orchestrator"

    return "Coder"


def create_team(
    human_input_func: Optional[HumanInputFunc] = None,
    execution_approval_func: Optional[ExecutionApprovalFunc] = None,
    execution_dir: Optional[Path] = None,
) -> SelectorGroupChat:
    """Create a fresh team for one request.

    AutoGen teams keep conversational state, so sharing a global team between
    FastAPI, Streamlit, and terminal runs can leak messages across requests.
    """
    human_input_func = human_input_func or auto_human_input
    execution_approval_func = execution_approval_func or auto_execution_approval
    execution_dir = execution_dir or Path("artifacts/execution")
    execution_dir.mkdir(parents=True, exist_ok=True)

    human = UserProxyAgent(
        name="Human",
        description="Human approval checkpoint.",
        input_func=human_input_func,
    )

    executioner = CodeExecutorAgent(
        name="Executioner",
        description="Runs approved code locally when selected.",
        code_executor=LocalCommandLineCodeExecutor(work_dir=execution_dir),
        approval_func=execution_approval_func,
    )

    termination = TextMentionTermination("TERMINATE") | MaxMessageTermination(25)

    return SelectorGroupChat(
        participants=[
            _make_orchestrator(),
            _make_coder(),
            _make_reviewer(),
            human,
            _make_qa(),
            executioner,
        ],
        model_client=model_client,
        selector_func=selector_fn,
        termination_condition=termination,
        emit_team_events=True,
    )


def message_to_dict(message) -> dict[str, str]:
    source = getattr(message, "source", "")
    content = getattr(message, "content", None)

    if content is None and hasattr(message, "result"):
        result = getattr(message, "result")
        content = getattr(result, "output", str(result))

    if content is None:
        content = str(message)

    event_type = type(message).__name__
    if not source:
        source = "system"

    return {
        "source": str(source),
        "content": str(content),
        "type": event_type,
    }


async def run_task_stream(
    task: str,
    human_input_func: Optional[HumanInputFunc] = None,
    execution_approval_func: Optional[ExecutionApprovalFunc] = None,
    on_event: Optional[StreamEventFunc] = None,
) -> list[dict[str, str]]:
    """Run a deterministic Copilot-style coding workflow.

    SelectorGroupChat is useful for open-ended collaboration, but this app needs
    predictable product behavior: the human should always see what they are
    approving, then QA and Executioner must always get a turn.
    """
    human_input_func = human_input_func or auto_human_input
    execution_approval_func = execution_approval_func or auto_execution_approval

    messages: list[dict[str, str]] = []

    def emit(source: str, content: str, event_type: str = "TextMessage") -> dict[str, str]:
        event = {"source": source, "content": str(content), "type": event_type}
        messages.append(event)
        if on_event is not None and event["content"].strip():
            on_event(event)
        return event

    async def run_agent(agent: AssistantAgent, prompt: str) -> str:
        result = await agent.run(task=prompt)
        content = ""
        for message in result.messages:
            event = message_to_dict(message)
            if event["source"] == agent.name and event["content"].strip():
                content = event["content"]
        emit(agent.name, content or f"{agent.name} produced no text output.")
        return content

    orchestrator = _make_orchestrator()
    coder = _make_coder()
    reviewer = _make_reviewer()
    qa_agent = _make_qa()

    execution_dir = Path("artifacts/execution")
    execution_dir.mkdir(parents=True, exist_ok=True)
    executioner = CodeExecutorAgent(
        name="Executioner",
        description="Runs QA tests or generated code locally.",
        code_executor=LocalCommandLineCodeExecutor(work_dir=execution_dir),
        approval_func=execution_approval_func,
    )

    plan = await run_agent(
        orchestrator,
        f"""Plan this coding task for the Coder.

Task:
{task}

Return a concise implementation plan.""",
    )

    feedback = ""
    code_response = ""
    review = ""

    for round_number in range(1, MAX_REVISION_ROUNDS + 1):
        coder_prompt = f"""Task:
{task}

Plan:
{plan}

Return the complete implementation in one python code block."""
        if feedback:
            coder_prompt += f"\n\nHuman/reviewer feedback to address:\n{feedback}"

        code_response = await run_agent(coder, coder_prompt)

        review = await run_agent(
            reviewer,
            f"""Review this implementation for correctness, edge cases, readability, and maintainability.

Task:
{task}

Implementation:
{code_response}

Start with ##APPROVED## if this is good enough for human approval.
Start with ##CHANGES_REQUIRED## if the human should consider sending feedback.""",
        )

        approval_prompt = f"""Reviewer output:
{review}

Candidate implementation:
{code_response}

Approve to continue to QA and execution, or type feedback for the Coder."""
        human_response = await human_input_func(approval_prompt, None)
        emit("Human", human_response or APPROVED)

        if APPROVED in human_response:
            break

        feedback = human_response.strip()
    else:
        emit(
            "Human",
            "Maximum revision rounds reached. Continuing to QA and execution with the latest candidate.",
        )

    qa = await run_agent(
        qa_agent,
        f"""Create runnable pytest tests for this implementation.

Task:
{task}

Implementation:
{code_response}

Return a short QA verdict and one self-contained python code block that can be executed.""",
    )

    execution_input = f"""Run the QA test code below. If the QA output does not contain runnable tests, run any python code block that is present and report the result.

QA output:
{qa}

Candidate implementation:
{code_response}
"""
    execution_result = await executioner.run(task=execution_input)
    execution_text = ""
    for message in execution_result.messages:
        event = message_to_dict(message)
        if event["source"] == "Executioner" and event["content"].strip():
            execution_text = event["content"]
    emit("Executioner", execution_text or "Executioner produced no output.")

    await run_agent(
        orchestrator,
        f"""Summarize the completed coding assistant run.

Task:
{task}

Review:
{review}

QA:
{qa}

Execution:
{execution_text}

Mention whether QA and execution ran. End with TERMINATE.""",
    )

    return messages


async def run_task(
    task: str,
    human_input_func: Optional[HumanInputFunc] = None,
    execution_approval_func: Optional[ExecutionApprovalFunc] = None,
) -> list[dict[str, str]]:
    return await run_task_stream(
        task,
        human_input_func=human_input_func,
        execution_approval_func=execution_approval_func,
    )


async def main():
    print("\n" + "=" * 60)
    print("CODING ASSISTANT - Multi-Agent Pipeline")
    print("Flow: Orchestrator -> Coder -> Reviewer -> Human -> QA -> Orchestrator")
    print("=" * 60)

    task = input("\nEnter your task: ").strip()
    if not task:
        print("No task entered. Exiting.")
        return

    messages = await run_task(
        task,
        human_input_func=terminal_human_input,
        execution_approval_func=terminal_execution_approval,
    )

    print("\n" + "=" * 60)
    print("[Pipeline] Complete conversation log")
    print("=" * 60)

    for msg in messages:
        print(f"\n[{msg['source'].upper()}]\n{msg['content']}")


if __name__ == "__main__":
    asyncio.run(main())
