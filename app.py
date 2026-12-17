"""Streamlit UI for the Student Helper Agent."""
import json
import os
import sys
import time
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from agent import (
    REFUSAL_MESSAGE,
    check_input,
    check_scope,
    guard_output,
    guard_plan,
    make_agent,
    make_planner,
    make_scope_checker,
    message_text,
)

load_dotenv()

MODEL = os.getenv("MODEL", "google_genai:gemini-2.5-flash")
HISTORY_FILE = Path(__file__).with_name(".chat_history.json")


@st.cache_resource(show_spinner=False)
def get_agent(model: str):
    return make_agent(model)


@st.cache_resource(show_spinner=False)
def get_planner(model: str):
    return make_planner(model)


@st.cache_resource(show_spinner=False)
def get_scope_checker(model: str):
    return make_scope_checker(model)


def load_history() -> dict:
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}
    history = data if isinstance(data, dict) else {}
    for convo in history.values():
        if not isinstance(convo, dict):
            continue
        messages = convo.get("messages", [])
        if isinstance(messages, list):
            for message in messages:
                if (
                    isinstance(message, dict)
                    and message.get("role") == "assistant"
                    and isinstance(message.get("content"), str)
                ):
                    message["content"] = guard_output(message["content"])
        plan = convo.get("plan")
        if isinstance(plan, dict):
            try:
                convo["plan"] = guard_plan(plan)
            except (KeyError, TypeError):
                pass
    return history


def save_history(history: dict) -> None:
    try:
        tmp = HISTORY_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(HISTORY_FILE)
    except OSError as exc:
        print(f"[student-helper] could not save history: {exc}", file=sys.stderr)


def save_conversation(
    thread_id: str, messages: list[dict], plan: dict | None = None
) -> None:
    if not messages and plan is None:
        return
    history = load_history()
    title = next(
        (message["content"] for message in messages if message["role"] == "user"),
        "Study plan",
    )
    title = " ".join(str(title).split())[:48] or "New chat"
    history[thread_id] = {
        "title": title,
        "updated_at": time.time(),
        "messages": messages,
        "plan": plan,
    }
    save_history(history)


def set_thread(
    thread_id: str, messages: list[dict], plan: dict | None = None
) -> None:
    st.session_state.thread_id = thread_id
    st.session_state.messages = messages
    st.session_state.plan = plan
    st.query_params["thread"] = thread_id


def new_conversation() -> None:
    set_thread(f"student-{uuid.uuid4().hex[:8]}", [], None)


def ensure_memory(thread_id: str, messages: list[dict]) -> None:
    """Re-seed the agent's memory from saved messages after a reload or restart."""
    if not messages or missing_key(MODEL):
        return
    agent = get_agent(MODEL)
    config = {"configurable": {"thread_id": thread_id}}
    if agent.get_state(config).values.get("messages"):
        return
    history = [
        HumanMessage(content=message["content"])
        if message["role"] == "user"
        else AIMessage(content=message["content"])
        for message in messages
        if message.get("content")
    ]
    if not history:
        return
    try:
        agent.update_state(config, {"messages": history})
    except Exception as exc:
        print(f"[student-helper] could not restore memory: {exc}", file=sys.stderr)


def missing_key(model: str) -> str | None:
    if model.startswith("google_genai") and not os.getenv("GOOGLE_API_KEY"):
        return "GOOGLE_API_KEY"
    if model.startswith("openai") and not os.getenv("OPENAI_API_KEY"):
        return "OPENAI_API_KEY"
    return None


def friendly_error(exc: Exception, what: str) -> None:
    print(f"[student-helper] {what} failed: {exc}", file=sys.stderr)
    st.error("Sorry, I couldn't get an answer just now. Please try again in a moment.")


st.set_page_config(page_title="Student Helper", page_icon="🎓", layout="centered")

st.title("🎓 Student Helper")
st.caption("Ask about class times, AI terms, or how long to study.")

if "thread_id" not in st.session_state:
    requested = st.query_params.get("thread")
    saved = load_history().get(requested) if requested else None
    if saved:
        set_thread(requested, list(saved.get("messages", [])), saved.get("plan"))
    else:
        new_conversation()

key = missing_key(MODEL)
if key:
    st.info("The helper isn't set up yet. Ask your teacher to add the API key to the .env file.")
    st.stop()

with st.sidebar:
    st.markdown("### 👋 Welcome!")
    st.write(
        "I'm your study buddy. I can look up **sample class times**, "
        "explain **AI terms**, and help you **plan study hours**."
    )
    if st.button("Start a new conversation", use_container_width=True):
        new_conversation()
        st.rerun()

    history = load_history()
    previous = [
        (thread_id, convo)
        for thread_id, convo in sorted(
            history.items(), key=lambda item: item[1].get("updated_at", 0), reverse=True
        )
        if thread_id != st.session_state.thread_id
    ]
    if previous:
        st.divider()
        st.markdown("### 🕘 Previous chats")
        for thread_id, convo in previous[:15]:
            if st.button(
                convo.get("title", "Chat"),
                key=f"open-{thread_id}",
                use_container_width=True,
            ):
                set_thread(
                    thread_id, list(convo.get("messages", [])), convo.get("plan")
                )
                st.rerun()

ASK_MODE = "💬 Ask a question"
PLAN_MODE = "📚 Make a study plan"

mode = st.radio(
    "Choose an option",
    [ASK_MODE, PLAN_MODE],
    horizontal=True,
    label_visibility="collapsed",
)

if mode == ASK_MODE:
    if not st.session_state.messages:
        with st.chat_message("assistant"):
            st.markdown(
                "Hi! 👋 You can ask me things like:\n"
                "- *When is the LangChain class?*\n"
                "- *What is an agent?*\n"
                "- *I have 5 topics, 1.5 hours each. How long will that take?*"
            )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("")
    if prompt:
        cleaned, problem = check_input(prompt)
        if not problem and not check_scope(get_scope_checker(MODEL), cleaned):
            problem = REFUSAL_MESSAGE
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        if problem:
            with st.chat_message("assistant"):
                st.markdown(problem)
            st.session_state.messages.append({"role": "assistant", "content": problem})
            save_conversation(
                st.session_state.thread_id, st.session_state.messages, st.session_state.plan
            )
        else:
            try:
                ensure_memory(st.session_state.thread_id, st.session_state.messages[:-1])
                with st.chat_message("assistant"):
                    with st.spinner("Thinking…"):
                        result = get_agent(MODEL).invoke(
                            {"messages": [{"role": "user", "content": cleaned}]},
                            {"configurable": {"thread_id": st.session_state.thread_id}},
                        )
                    answer = guard_output(message_text(result["messages"][-1]))
                    st.markdown(answer)
            except Exception as exc:
                friendly_error(exc, "chat")
            else:
                st.session_state.messages.append({"role": "assistant", "content": answer})
                save_conversation(
                    st.session_state.thread_id,
                    st.session_state.messages,
                    st.session_state.plan,
                )

else:
    st.subheader("What would you like to study?")
    goal = st.text_area(
        "Tell me your goal",
        placeholder="For example: Plan LangChain basics, 1 hour per topic",
        height=100,
        label_visibility="collapsed",
    )
    if st.button("Make my plan", type="primary"):
        cleaned, problem = check_input(goal)
        if not goal.strip():
            st.info("Tell me what you'd like to study first. 🙂")
        else:
            if not problem and not check_scope(get_scope_checker(MODEL), cleaned):
                problem = REFUSAL_MESSAGE
            if problem:
                st.warning(problem)
            else:
                try:
                    with st.spinner("Making your plan…"):
                        result = get_planner(MODEL).invoke(
                            {"messages": [{"role": "user", "content": cleaned}]}
                        )
                    st.session_state.plan = guard_plan(
                        result["structured_response"].model_dump()
                    )
                    save_conversation(
                        st.session_state.thread_id,
                        st.session_state.messages,
                        st.session_state.plan,
                    )
                except Exception as exc:
                    friendly_error(exc, "plan")

    plan = st.session_state.plan
    if plan:
        col1, col2 = st.columns(2)
        col1.metric("Total hours", f"{plan['total_hours']:g}")
        col2.metric("Hours per topic", f"{plan['hours_per_topic']:g}")
        st.markdown("**Your topics**")
        for index, topic in enumerate(plan["topics"], start=1):
            st.markdown(f"{index}. {topic}")
        st.success(f"💡 Tip: {plan['tip']}")
