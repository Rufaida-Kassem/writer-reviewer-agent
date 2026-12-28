# Writer and reviewer agent

A LangGraph workflow where a writer drafts an article and a reviewer scores it.
The draft is revised until it scores 8/10 or reaches 3 attempts, and the best one is returned.
## Workflow

```mermaid
graph TD;
    __start__([start]) --> writer
    writer --> reviewer
    reviewer -. revise .-> writer
    reviewer -. done .-> finalize
    finalize --> __end__([end])
```

The loop ends when the score reaches 8/10 or after 3 attempts.


## Run locally

1. Add `NVIDIA_API_KEY=your-key` to a `.env` file.
2. `pip install -r requirements.txt`
3. `streamlit run app.py` (or `python writer_reviewer.py` for the terminal chat)