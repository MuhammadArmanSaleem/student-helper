# Student Helper Agent

A runnable Python CLI implementation of slides 23–28 of the LangChain introduction deck.

## Run

Requires Python 3.10+ and an OpenAI API key. From this directory:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env
```

Edit `.env` and set your own `OPENAI_API_KEY`. Never commit or share it. Then:

```bash
python agent.py
```

Try these prompts in order:

1. `Hi, I'm Ali. When is the LangChain class?`
2. `What is an agent?`
3. `I have 5 topics, 1.5 hours each. Total time?`
4. `What's my name?`
5. `/plan`, then `Plan LangChain basics, 1 hour per topic`.

The first four questions share one `thread_id`. `/plan` returns a validated `StudyPlan` with topics, hours per topic, total hours and a tip. It uses a separate agent. Memory uses `InMemorySaver` and lasts only while this Python process runs. Change `THREAD_ID` for a new conversation. The timings and glossary are sample values; edit `SCHEDULE` and `GLOSSARY` in `agent.py` for your actual classes. API calls may incur charges; the project has not been run against a live model without your key.

## Streamlit UI

With the same virtual environment active and `.env` configured:

```bash
streamlit run app.py
```

The UI has two options at the top (switching with a capsule selector rather than tabs so the chat input stays pinned to the bottom):

- **Ask a question** — chat with your helper about class times, AI terms, and study hours.
- **Make a study plan** — generates a study plan (topics, hours per topic, total hours, tip) from your goal.

The sidebar has a "Start a new conversation" button to clear the chat, plus a **Previous chats** list to reopen earlier conversations. Chats are saved locally in `.chat_history.json` (ignored by git), and the open conversation is remembered in the page URL (`?thread=...`), so refreshing the page keeps your chat history and the agent's memory. Delete `.chat_history.json` to erase saved chats. The model is read from `MODEL` in `.env`. The strict topic filter uses Gemini thinking; set `SCOPE_THINKING_LEVEL` (`minimal`, `low`, `medium`, `high`, `xhigh`) in `.env` to change it (default `low`).

## Check the assignment steps

With the virtual environment active and `.env` configured, run:

```bash
python check_steps.py
```

It exercises the three tools directly (Step 1), asks the four memory questions on `thread_id="student-1"` and prints every tool call and result (Step 2), shows that `thread_id="student-2"` does not know the name, and generates a typed `StudyPlan` (Step 3). It makes a few real API calls to your configured model.

## What maps to the slides

- Slide 25: `@tool` functions and sample data.
- Slides 26–27: `create_agent`, system instructions, `InMemorySaver`, and `thread_id`.
- Slide 28: `StudyPlan` Pydantic schema and `structured_response`.

Reference: [LangChain Quickstart](https://docs.langchain.com/oss/python/langchain/quickstart), [agents](https://docs.langchain.com/oss/python/langchain/agents), [short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory), [structured output](https://docs.langchain.com/oss/python/langchain/structured-output).
