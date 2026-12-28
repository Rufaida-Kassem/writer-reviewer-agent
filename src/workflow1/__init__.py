"""Order status workflow built with LangGraph and an NVIDIA-hosted LLM."""

from pathlib import Path
from typing import NotRequired, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

load_dotenv()  # reads NVIDIA_API_KEY from .env

# Fake database: a real system would query a database or an API
ORDERS = {
    12345: {"status": "Shipped", "estimated_time": "2 days"},
    67890: {"status": "Processing", "estimated_time": "5 days"},
}

EXTRACT_PROMPT = (
    "Extract the order ID from the customer's message. "
    "If no order ID is given, return null. Never guess or invent one."
)


class State(TypedDict):
    """State of the workflow."""

    message: str
    order_id: NotRequired[int | None]
    status: NotRequired[str]
    estimated_time: NotRequired[str | None]
    response: NotRequired[str]


class OrderIdSchema(BaseModel):
    """Structured output expected from the LLM."""

    order_id: int | None = Field(
        default=None,
        description="The order number the user mentions, or null if there is none",
    )


client = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    temperature=0,
    max_completion_tokens=1024,
)
extractor = client.with_structured_output(OrderIdSchema)


def extract_order_id(state: State) -> dict:
    """Extract the order ID from the user's message."""
    # A bare number like "12345" or "#12345" is the order ID
    text = state["message"].strip().lstrip("#").strip()
    if text.isdecimal():
        return {"order_id": int(text)}

    # Anything else: ask the LLM
    result = extractor.invoke([
        SystemMessage(content=EXTRACT_PROMPT),
        HumanMessage(content=state["message"]),
    ])
    return {"order_id": result.order_id if result else None}


# routing function NOT a node
def route_order_id(state: State) -> str:
    """Route to the next node based on whether an order ID was found."""
    return "available" if state.get("order_id") is not None else "missing"


def ask_for_order_id(state: State) -> dict:
    """Ask the user for an order ID if none was provided."""
    return {
        "response": (
            "I'm sorry, I couldn't find an order ID in your message. "
            "Could you please provide it?"
        )
    }
    
def check_order_status(state: State) -> dict:
    """Look up the order in the database."""
    order_id = state.get("order_id")
    if order_id is None:
        return {"status": "Order ID not provided", "estimated_time": None}

    order = ORDERS.get(order_id)
    if order is None:
        return {"status": "Unknown", "estimated_time": None}

    return {"status": order["status"], "estimated_time": order["estimated_time"]}


def generate_response(state: State) -> dict:
    """Build the reply for the user."""
    order_id = state.get("order_id")
    if state["status"] == "Unknown":
        response = (
            f"I'm sorry, I couldn't find any information for order #{order_id}. "
            "Please check the order ID and try again."
        )
    else:
        response = (
            f"Your order #{order_id} is currently '{state['status']}'. "
            f"Estimated delivery time is {state['estimated_time']}."
        )

    return {"response": response}


builder = StateGraph(State)

builder.add_node("extract_order_id", extract_order_id)
builder.add_node("ask_for_order_id", ask_for_order_id)
builder.add_node("check_order_status", check_order_status)
builder.add_node("generate_response", generate_response)

builder.add_edge(START, "extract_order_id")
# takes 3 values: origin node, destination node, and routing function
builder.add_conditional_edges("extract_order_id", route_order_id, {
    "available": "check_order_status",
    "missing": "ask_for_order_id",
})

builder.add_edge("check_order_status", "generate_response")
builder.add_edge("ask_for_order_id", END)
builder.add_edge("generate_response", END)

workflow = builder.compile()


#     # Save a diagram of the graph next to this file
#     png = workflow.get_graph().draw_mermaid_png()
#     (Path(__file__).parent / "workflow1.png").write_bytes(png)

def chat() -> None:
    """Chat with the workflow in the terminal."""
    print("Order assistant. Type 'exit' to quit.")

    while True:
        try:
            message = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if message.lower() in {"exit", "quit"}:
            break
        if not message:
            continue

        try:
            result = workflow.invoke({"message": message})
            print(f"Bot: {result['response']}")
        except Exception as e:
            print(f"Bot: Sorry, something went wrong: {e}")

    print("\nGoodbye!")


if __name__ == "__main__":
    chat()