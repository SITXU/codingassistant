import os
from dotenv import load_dotenv
from autogen_ext.models.openai import OpenAIChatCompletionClient
import httpx

load_dotenv()

api_key = os.getenv("GROQ_API_KEY") or os.getenv("CEREBRAS_API_KEY")
if not api_key:
    raise RuntimeError("Missing LLM API key. Add GROQ_API_KEY or CEREBRAS_API_KEY to your .env file.")

model_client = OpenAIChatCompletionClient(
    model="gemma-4-31b",
    api_key=api_key,
    base_url="https://api.cerebras.ai/v1",
    timeout=120.0,
    model_info={
        "vision": False,
        "function_calling": True,
        "json_output": True,
        "family": "unknown",
        "structured_output": False,
        "multiple_system_messages": True,
        # "max_completion_tokens": 32768,
    },
    
    temperature=0.2,
)