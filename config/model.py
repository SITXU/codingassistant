import os
from dotenv import load_dotenv
from autogen_ext.models.openai import OpenAIChatCompletionClient

load_dotenv()

api_key = os.getenv("GROQ_API_KEY") or os.getenv("CEREBRAS_API_KEY")
if not api_key:
    raise RuntimeError("Missing LLM API key. Add GROQ_API_KEY or CEREBRAS_API_KEY to your .env file.")

_BASE_URL = "https://api.cerebras.ai/v1"

# ---------------------------------------------------------------------------
# Light model  — used for orchestrator (routing) and reviewer (approve/reject)
# These agents produce short, structured outputs → small model is sufficient
# and avoids burning through rate limits on simple decisions.
# ---------------------------------------------------------------------------
model_client_light = OpenAIChatCompletionClient(
    model="gemma-4-31b",
    api_key=api_key,
    base_url=_BASE_URL,
    timeout=120.0,
    model_info={
        "vision": False,
        "function_calling": True,
        "json_output": True,
        "family": "unknown",
        "structured_output": False,
        "multiple_system_messages": True,
    },
    temperature=0.1,       # very deterministic for routing
    max_tokens=1024,       # routing/review never needs more
)

# ---------------------------------------------------------------------------
# Heavy model  — used for coder (code generation), QA (test writing),
# and executor (tool-calling). These agents need strong reasoning and
# code quality → flagship model is worth the extra tokens.
# ---------------------------------------------------------------------------
model_client_heavy = OpenAIChatCompletionClient(
    model="zai-glm-4.7",
    api_key=api_key,
    base_url=_BASE_URL,
    timeout=180.0,
    model_info={
        "vision": False,
        "function_calling": True,
        "json_output": True,
        "family": "unknown",
        "structured_output": False,
        "multiple_system_messages": True,
    },
    temperature=0.2,
    max_tokens=8192,       # coder needs room for full project output
)

# Backward-compat alias (used if anything imports the old name)
model_client = model_client_light