import asyncio
import os
import sys
import threading
from pathlib import Path

from autogen_agentchat.agents import AssistantAgent, CodeExecutorAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import SelectorGroupChat
from autogen_ext.code_executors.local import LocalCommandLineCodeExecutor
from autogen_ext.models.openai import OpenAIChatCompletionClient
from dotenv import load_dotenv

load_dotenv()

# # Windows asyncio fix recommended for local code execution.
# if sys.platform == "win32":
#     asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

api_key = os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("Missing LLM API key. Add GROQ_API_KEY or OPENAI_API_KEY to your .env file before running this agent.")

model_client = OpenAIChatCompletionClient(
    model="meta-llama/llama-4-scout-17b-16e-instruct",
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1",
    model_info={
        "vision": False,
        "function_calling": True,
        "json_output": True,
        "family": "unknown",
        "structured_output": False,
    },
)

orchestrator = AssistantAgent(
    name="Orchestrator",
    description="Plans the coding task and delegates work to the right specialist agents.",
    system_message=(
        "You are the Orchestrator for a coding assistant team. "
        "Break the task into clear steps, assign the work to the Coder, Reviewer, Executioner, and QA agents, "
        "and ensure the generated code and tests are self-contained and executable in the sandbox. "
        "End with TERMINATE once the work is complete."
    ),
    model_client=model_client,
)

coder = AssistantAgent(
    name="Coder",
    description="Writes the implementation for the requested Python feature.",
    system_message=(
        "You are the Coder. Implement the requested feature in clean, production-ready Python. "
        "Provide a self-contained code block that can run as-is in the sandbox. "
        "Do not rely on missing helper modules or imports that are not defined in the same snippet. "
        "Keep the logic concise and runnable."
    ),
    model_client=model_client,
)

reviewer = AssistantAgent(
    name="Reviewer",
    description="Reviews the implementation for quality, correctness, and style.",
    system_message=(
        "You are the Reviewer. Inspect the code for bugs, edge cases, readability, and maintainability. "
        "Return targeted feedback and a corrected version if needed."
    ),
    model_client=model_client,
)

execution_dir = Path("artifacts/execution")
execution_dir.mkdir(parents=True, exist_ok=True)

executioner = CodeExecutorAgent(
    name="Executioner",
    description="Runs Python snippets and tests provided by the team in a local sandbox.",
    code_executor=LocalCommandLineCodeExecutor(work_dir=execution_dir),
)

qa_agent = AssistantAgent(
    name="QA",
    description="Creates tests and validates the solution with edge cases.",
    system_message=(
        "You are the QA agent. Write pytest tests for the feature, target edge cases, and confirm the implementation is verified. "
        "Make the tests self-contained and runnable in the sandbox. "
        "Do not import helper modules that are not present in the execution environment. "
        "Do not rely on `if __name__ == '__main__':` inside test functions to run sample code; call the function directly in the test and assert on its return value or captured output. "
        "If the implementation is in a separate file, include the needed code or use a single self-contained block."
    ),
    model_client=model_client,
)

termination = TextMentionTermination("TERMINATE") | MaxMessageTermination(15)

team = SelectorGroupChat(
    participants=[orchestrator, coder, reviewer, executioner, qa_agent],
    model_client=model_client,
    termination_condition=termination,
)


async def run_task(task: str) -> list[dict[str, str]]:
    """Run the multi-agent team for a given user task and return the agent messages."""
    result = await team.run(task=task)
    messages = []
    for msg in result.messages:
        source = getattr(msg, "source", "system")
        content = getattr(msg, "content", None)
        if content is None:
            content = str(msg)
        messages.append({"source": source, "content": content})
    return messages


def run_coding_assistant(task: str) -> list[dict[str, str]]:
    """Synchronous wrapper for Streamlit or other front-end callers."""
    result: list[dict[str, str]] = []
    error = None

    def _runner() -> None:
        nonlocal result, error
        try:
            result = asyncio.run(run_task(task))
        except Exception as exc:
            error = exc

    worker = threading.Thread(target=_runner)
    worker.start()
    worker.join()

    if error is not None:
        raise error

    return result


async def main() -> None:
    print("=== Coding Assistant Agent (AutoGen) ===\n")
    print("Roles: Orchestrator, Coder, Reviewer, Executioner, QA")
    print("Type your coding question or task, then press Enter.\n")

    user_task = input("Coding question: ").strip()
    if not user_task:
        user_task = "Implement a small Python utility and verify it with tests."

    messages = await run_task(user_task)

    for item in messages:
        print(f"[{item['source']}]\n{item['content']}\n{'-' * 60}")


if __name__ == "__main__":
    asyncio.run(main())