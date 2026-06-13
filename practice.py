# async def run_task(task: str) -> list[dict[str, str]]:
#     """Run the multi-agent team for a given user task and return the agent messages."""
#     result = await team.run(task=task)
#     messages = []
#     for msg in result.messages:
#         source = getattr(msg, "source", "system")
#         content = getattr(msg, "content", None)
#         if content is None:
#             content = str(msg)
#         messages.append({"source": source, "content": content})
#     return messages