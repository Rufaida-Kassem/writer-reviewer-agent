# Writer and reviewer agent

A LangGraph workflow where a writer drafts an article and a reviewer scores it.
The draft is revised until it scores 8/10 or reaches 3 attempts, and the best one is returned.

## Run locally

1. Add `NVIDIA_API_KEY=your-key` to a `.env` file.
2. `pip install -r requirements.txt`
3. `streamlit run app.py` (or `python writer_reviewer.py` for the terminal chat)