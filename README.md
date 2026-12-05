# Stateful Study Coach Agent

A local-first, production-grade study scheduling assistant built with **LangChain**, **LangGraph**, and **Pydantic**. 

This project implements a secure, zero-trust AI architecture designed to safely orchestrate personalized study plans without leaking sensitive user identifiers into LLM prompts.

## Key Architectural Patterns
* **Zero-Trust Context Injection**: Uses custom `LearnerContext` and `ToolRuntime` layers to pass private student data securely out-of-band.
* **Deterministic Scheduling Calculator**: Offloads study calculations to a strict Python math tool, achieving 100% computational accuracy and eliminating LLM hallucinations.
* **Thread Isolation & Memory**: Uses LangGraph's `InMemorySaver` checkpointer to isolate user chat histories into secure, stable thread IDs.
* **Structured Output Enforcement**: Enforces a strict response contract using a Pydantic `StudyPlan` schema.

## Security & Secrets
This project strictly avoids hardcoding API keys in script files. To defend against credentials leaks:
* The Google AI Studio API key is securely injected at runtime into the session environment using Python's native `getpass` library.
* The API key remains strictly in temporary memory and is never written to disk or pushed to GitHub.

## Setup & Running Locally

1. **Clone the repository:**
   ```bash
   git clone 
   cd stateful-study-coach
   ```

2. **Set up a Python 3.12 virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the agent:**
   ```bash
   python study_coach.py
   ```
