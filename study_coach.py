import os
from dataclasses import dataclass
from getpass import getpass
from math import ceil
from pydantic import BaseModel

from langchain.agents import create_agent
from langchain.tools import ToolRuntime, tool
from langgraph.checkpoint.memory import InMemorySaver

LEARNER_PROFILES = {
    "learner-001": {
        "name": "Alex",
        "course_name": "Python Basics",
        "topics": [
            "Variables and data types",
            "Conditionals",
            "Loops",
            "Functions",
            "Lists and dictionaries",
            "File handling",
        ],
    }
}

@dataclass
class LearnerContext:
    user_id: str
class StudyPlan(BaseModel):
    """A validated study plan returned by the coach."""

    learner_name: str
    course_name: str
    summary: str
    total_minutes: int
    days: int
    session_minutes: int
    sessions_needed: int
    schedule: list[str]

def ensure_api_key() -> None:
    """Load a Google API key into this process without storing it in the file."""
    if "GOOGLE_API_KEY" not in os.environ:
        api_key = getpass("Enter your Google AI API key: ").strip()
        if not api_key:
            raise ValueError("A Google AI API key is required.")
        os.environ["GOOGLE_API_KEY"] = api_key

# profile look-up tool<-context_aware
@tool
def get_learner_profile(runtime: ToolRuntime[LearnerContext]) -> dict:
    """Return the private learner profile and ordered course topics for the current user."""
    profile = LEARNER_PROFILES.get(runtime.context.user_id)
    if profile is None:
        return {"error": "No learner profile was found for the current user."}
    return profile

@tool
def calculate_study_sessions(
    total_minutes: int,
    days: int,
    session_minutes: int = 45,
) -> dict:
    """Calculate the number and daily distribution of fixed-length study sessions."""
    if total_minutes <= 0 or days <= 0 or session_minutes <= 0:
        return {"error": "All time values and the number of days must be positive."}

    sessions_needed = ceil(total_minutes / session_minutes)
    base_sessions_per_day = sessions_needed // days
    days_with_one_extra_session = sessions_needed % days

    return {
        "total_minutes": total_minutes,
        "days": days,
        "session_minutes": session_minutes,
        "sessions_needed": sessions_needed,
        "base_sessions_per_day": base_sessions_per_day,
        "days_with_one_extra_session": days_with_one_extra_session,
    }

SYSTEM_PROMPT = """You are the Stateful Study Coach.

Rules:
1. Before creating or revising a study plan, call get_learner_profile.
2. For every plan or time-based revision, call calculate_study_sessions.
3. Use conversation history to resolve follow-up instructions.
4. Use only the learner and course information returned by get_learner_profile.
5. Preserve the returned topic order unless the user explicitly requests a change.
6. Return a StudyPlan with all fields completed from tool results and the conversation.
7. Make schedule contain one concise string for each study day.
8. If a tool returns an error, explain the problem instead of inventing values.
"""

def build_agent():
    """Create the stateful coach with tools, context, memory, and structured output."""
    return create_agent(
        model="google_genai:gemini-4-hydrogen",
        tools=[get_learner_profile, calculate_study_sessions],
        system_prompt=SYSTEM_PROMPT,
        context_schema=LearnerContext,
        checkpointer=InMemorySaver(),
        response_format=StudyPlan,
    )

def run_agent(agent, user_request: str, config: dict, context: LearnerContext) -> None:
    """Run one turn in the active conversation thread."""
    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_request}]},
        config=config,
        context=context,
    )

    print("\nCoach:")
    print(result["structured_response"])

def main() -> None:
    ensure_api_key()
    agent = build_agent()
    
    context = LearnerContext(user_id="learner-001")
    thread_number = 1
    config = {
        "configurable": {
            "thread_id": f"alex-study-thread-{thread_number}"
        }
    }

    print("Stateful Study Coach")
    print(f"Active thread: alex-study-thread-{thread_number}")
    print("Type 'new' to start a fresh thread.")
    print("Type 'quit' or 'exit' to stop.")
    print(
        "Try: Create a seven-day study plan for me. I have 360 total "
        "minutes and prefer 45-minute sessions."
    )

    while True:
        user_request = input("\nYou: ").strip()
        command = user_request.lower()

        if command in {"quit", "exit"}:
            print("Goodbye!")
            break
        if command == "new":
            thread_number += 1
            thread_id = f"alex-study-thread-{thread_number}"
            config = {"configurable": {"thread_id": thread_id}}
            print(f"Started fresh thread: {thread_id}")
            continue
        if not user_request:
            continue

        run_agent(agent, user_request, config, context)


if __name__ == "__main__":
    main()