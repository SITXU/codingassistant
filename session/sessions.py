#!/usr/bin/env python3
"""Compatibility session wrapper around the shared agent runner."""

import asyncio
from dataclasses import dataclass
from typing import Optional

from Agents.agents import (
    run_task,
    terminal_execution_approval,
    terminal_human_input,
)


@dataclass
class CodingSessionResult:
    status: str
    messages: list[dict[str, str]]
    error: Optional[str] = None


class CodingAssistantSession:
    async def run_async(self, task: str, interactive: bool = False) -> CodingSessionResult:
        if not task.strip():
            return CodingSessionResult(
                status="ERROR",
                messages=[],
                error="Task cannot be empty",
            )

        try:
            if interactive:
                messages = await run_task(
                    task.strip(),
                    human_input_func=terminal_human_input,
                    execution_approval_func=terminal_execution_approval,
                )
            else:
                messages = await run_task(task.strip())
        except Exception as exc:
            return CodingSessionResult(
                status="ERROR",
                messages=[],
                error=f"{type(exc).__name__}: {exc}",
            )

        return CodingSessionResult(status="SUCCESS", messages=messages)

    def run(self, task: str, interactive: bool = False) -> CodingSessionResult:
        return asyncio.run(self.run_async(task, interactive=interactive))


def main() -> None:
    print("=" * 60)
    print("CODING ASSISTANT")
    print("Human approval is enabled in this terminal session.")
    print("=" * 60)

    task = input("\nEnter your coding task: ").strip()
    result = CodingAssistantSession().run(task, interactive=True)

    print("\n" + "=" * 60)
    print(f"FINAL RESULT: {result.status}")
    print("=" * 60)

    if result.error:
        print(result.error)
        return

    for message in result.messages:
        print(f"\n[{message['source'].upper()}]\n{message['content']}")


if __name__ == "__main__":
    main()
