from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_nvidia_ai_endpoints import ChatNVIDIA

load_dotenv()


class OrderIdSchema(BaseModel):
    order_id: int | None = None


candidates = [
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "openai/gpt-oss-20b",
    "z-ai/glm-5.3-flash",
    "google/gemma-4-31b-it",
    "deepseek-ai/deepseek-v4.1-flash",
    "nvidia/nemotron-3-ultra-550b-a55b",
]

for model in candidates:
    print(f"Testing {model}...", flush=True)
    try:
        client = ChatNVIDIA(model=model, temperature=0, max_completion_tokens=1024)
        extractor = client.with_structured_output(OrderIdSchema)
        result = extractor.invoke("Where is my order #12345?")
        if result and result.order_id == 12345:
            print(f"\nUse this one: {model}")
            break
        print(f"  Wrong or empty result: {result}")
    except Exception as e:
        print(f"  Failed: {str(e)[:200]}")