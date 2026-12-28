"""Writer-reviewer loop built with LangGraph.

START -> writer -> reviewer -> (score >= 8 or out of attempts?) -> finalize -> END
            ^___________________________| no
"""

from typing import NotRequired, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

load_dotenv()

PASS_SCORE = 8
MAX_ATTEMPTS = 3  # stops the loop if the score never reaches PASS_SCORE

WRITER_PROMPT = (
    "You are a writer. Write a short, clear article for the user's request. "
    "If you get a previous draft and feedback, improve the draft. "
    "Return only the article."
)
REVIEWER_PROMPT = (
    "You are a strict reviewer. Score the article from 1 to 10 for how well "
    "it answers the request, its clarity and its accuracy. "
    "Give short, specific feedback on what to improve."
)


class State(TypedDict):
    message: str
    article: NotRequired[str]
    score: NotRequired[int]
    feedback: NotRequired[str]
    attempt: NotRequired[int]
    best_article: NotRequired[str]
    best_score: NotRequired[int]


class Review(BaseModel):
    score: int = Field(ge=1, le=10, description="Quality score from 1 to 10")
    feedback: str = Field(description="What to improve")


llm = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    temperature=0.5,
    max_completion_tokens=4096,
)
reviewer_llm = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    temperature=0,
    max_completion_tokens=4096,
).with_structured_output(Review)


def writer(state: State) -> dict:
    """Write the first draft, or revise it using the feedback."""
    prompt = f"Request: {state['message']}"
    if state.get("feedback"):
        prompt += (
            f"\n\nPrevious draft:\n{state['article']}"
            f"\n\nFeedback:\n{state['feedback']}"
        )

    reply = llm.invoke([
        SystemMessage(content=WRITER_PROMPT),
        HumanMessage(content=prompt),
    ])
    return {"article": reply.content, "attempt": state.get("attempt", 0) + 1}


def reviewer(state: State) -> dict:
    """Score the draft and remember the best one so far."""
    review = reviewer_llm.invoke([
        SystemMessage(content=REVIEWER_PROMPT),
        HumanMessage(
            content=f"Request: {state['message']}\n\nArticle:\n{state['article']}"
        ),
    ])
    if review is None:
        raise ValueError("The reviewer did not return a valid review.")

    update = {"score": review.score, "feedback": review.feedback}
    if review.score > state.get("best_score", 0):
        update["best_score"] = review.score
        update["best_article"] = state["article"]

    print(f"Attempt {state['attempt']}: score {review.score}/10")
    return update


def should_continue(state: State) -> str:
    """Routing function for the conditional edge."""
    if state["score"] >= PASS_SCORE or state["attempt"] >= MAX_ATTEMPTS:
        return "done"
    return "revise"


def finalize(state: State) -> dict:
    """Return the best draft, which may not be the last one."""
    return {"article": state["best_article"], "score": state["best_score"]}


builder = StateGraph(State)

builder.add_node("writer", writer)
builder.add_node("reviewer", reviewer)
builder.add_node("finalize", finalize)

builder.add_edge(START, "writer")
builder.add_edge("writer", "reviewer")
builder.add_conditional_edges("reviewer", should_continue, {
    "revise": "writer",
    "done": "finalize",
})
builder.add_edge("finalize", END)

workflow = builder.compile()


def chat() -> None:
    """Chat with the writer-reviewer workflow in the terminal."""
    print("Writing assistant. Type 'exit' to quit.")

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
            print(f"\nBot (best score {result['score']}/10):\n{result['article']}")
        except Exception as e:
            print(f"Bot: Sorry, something went wrong: {e}")

    print("\nGoodbye!")
import pathlib
from pathlib import Path
def draw_workflow() -> None:
    """Save the graph diagram next to this file."""
    png = workflow.get_graph().draw_mermaid_png()
    path = Path(__file__).parent / "writer_reviewer.png"
    path.write_bytes(png)
    print(f"Saved {path}")
    
if __name__ == "__main__":
    draw_workflow()
    chat()