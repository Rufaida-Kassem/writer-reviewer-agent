"""Streamlit chat UI for the writer-reviewer workflow."""

import os

import streamlit as st

# Load the key BEFORE importing the workflow, which creates the NVIDIA client
try:
    os.environ["NVIDIA_API_KEY"] = st.secrets["NVIDIA_API_KEY"].strip()
except (KeyError, FileNotFoundError):
    pass  # running locally: the key comes from .env

from writer_reviewer import MAX_ATTEMPTS, PASS_SCORE, workflow

st.set_page_config(page_title="Writer and reviewer")
st.title("Writer and reviewer")
st.caption(
    f"Drafts are revised until one scores {PASS_SCORE}/10, "
    f"up to {MAX_ATTEMPTS} attempts."
)

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    if st.button("Clear chat"):
        st.session_state.history = []
    st.subheader("Workflow")
    st.code(workflow.get_graph().draw_mermaid(), language="text")


def show_reply(reply: dict) -> None:
    """Show the best article and the review of every attempt."""
    st.markdown(reply["article"])
    st.caption(f"Best score: {reply['score']}/10")
    with st.expander("Reviews"):
        for number, review in enumerate(reply["reviews"], start=1):
            st.markdown(f"**Attempt {number}: {review['score']}/10**")
            st.write(review["feedback"])


for message in st.session_state.history:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            show_reply(message["content"])

topic = st.chat_input("What should I write about?")

if topic:
    st.session_state.history.append({"role": "user", "content": topic})
    with st.chat_message("user"):
        st.markdown(topic)

    with st.chat_message("assistant"):
        reply = {"reviews": []}
        try:
            with st.status("Writing the first draft...") as status:
                # stream() yields each node's update as soon as it finishes
                for step in workflow.stream({"message": topic}, stream_mode="updates"):
                    for node, update in step.items():
                        if node == "writer":
                            status.update(label=f"Reviewing draft {update['attempt']}...")
                        elif node == "reviewer":
                            reply["reviews"].append(update)
                            st.write(f"Draft scored {update['score']}/10")
                            status.update(label="Working on it...")
                        elif node == "finalize":
                            reply.update(update)
                status.update(label="Done", state="complete")

            show_reply(reply)
            st.session_state.history.append({"role": "assistant", "content": reply})
        except Exception as e:
            st.error(f"Couldn't finish the article. Try again. Details: {e}")