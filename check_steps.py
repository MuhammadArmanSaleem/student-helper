"""Manual check for Steps 1-3 of the Student Helper assignment.

Run from this folder with the virtual environment active:

    source venv/bin/activate
    python check_steps.py

It prints every model answer, each tool call, and each tool result so you can
see which tool the agent called. It uses the API key from `.env`.
"""
import os

from dotenv import load_dotenv

from agent import (
    course_schedule,
    define_term,
    make_agent,
    make_planner,
    message_text,
    study_hours,
)

load_dotenv()

QUESTIONS = [
    "Hi, I'm Ali. When is the LangChain class?",
    "What is an agent?",
    "I have 5 topics, 1.5 hours each. Total time?",
    "What's my name?",
]


def print_new_messages(messages, start):
    for message in messages[start:]:
        if message.type == "ai":
            for call in getattr(message, "tool_calls", None) or []:
                print(f"  -> tool call: {call['name']}({call['args']})")
            text = message_text(message)
            if text:
                print(f"  answer: {text}")
        elif message.type == "tool":
            print(f"  <- tool result ({message.name}): {message_text(message)}")


def main():
    if not os.getenv("GOOGLE_API_KEY"):
        raise SystemExit("Set GOOGLE_API_KEY in .env first (see README.md).")
    model = os.getenv("MODEL", "google_genai:gemini-2.5-flash")
    print("Model:", model)

    print("\n=== Step 1: the three tools ===")
    print("course_schedule('LangChain') ->", course_schedule.invoke({"course": "LangChain"}))
    print("define_term('agent') ->", define_term.invoke({"term": "agent"}))
    print(
        "study_hours(5, 1.5) ->",
        study_hours.invoke({"topics": 5, "hours_per_topic": 1.5}),
    )

    print("\n=== Step 2: agent with memory (thread_id='student-1') ===")
    agent = make_agent(model)
    config = {"configurable": {"thread_id": "student-1"}}
    previous_count = 0
    for question in QUESTIONS:
        print(f"\nQ: {question}")
        result = agent.invoke(
            {"messages": [{"role": "user", "content": question}]}, config
        )
        print_new_messages(result["messages"], previous_count)
        previous_count = len(result["messages"])

    print("\n=== Step 2 extra: same question on thread_id='student-2' ===")
    config2 = {"configurable": {"thread_id": "student-2"}}
    result2 = agent.invoke(
        {"messages": [{"role": "user", "content": "What's my name?"}]}, config2
    )
    print_new_messages(result2["messages"], 0)

    print("\n=== Step 3: typed StudyPlan with response_format ===")
    planner = make_planner(model)
    plan_result = planner.invoke(
        {
            "messages": [
                {"role": "user", "content": "Plan LangChain basics, 1 hour per topic"}
            ]
        }
    )
    plan = plan_result["structured_response"]
    print("topics:", plan.topics)
    print("hours_per_topic:", plan.hours_per_topic)
    print("total_hours:", plan.total_hours)
    print("tip:", plan.tip)
    print("print(plan.topics, plan.total_hours) ->", plan.topics, plan.total_hours)


if __name__ == "__main__":
    main()
