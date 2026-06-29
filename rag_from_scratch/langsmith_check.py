"""Check LangSmith environment configuration and send a tiny test trace."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from langsmith import Client, traceable


@traceable(run_type="chain", name="LangSmith smoke test")
def smoke_test() -> str:
    """Create a tiny trace to verify LangSmith ingestion."""

    return "LangSmith tracing works."


def main() -> None:
    """Print LangSmith configuration and run a test trace if enabled."""

    load_dotenv()

    tracing = os.getenv("LANGSMITH_TRACING", "")
    api_key = os.getenv("LANGSMITH_API_KEY", "")
    endpoint = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    project = os.getenv("LANGSMITH_PROJECT", "default")

    print("LangSmith configuration")
    print("-----------------------")
    print(f"LANGSMITH_TRACING={tracing or '<not set>'}")
    print(f"LANGSMITH_API_KEY={_redact(api_key)}")
    print(f"LANGSMITH_ENDPOINT={endpoint}")
    print(f"LANGSMITH_PROJECT={project}")

    if tracing.lower() != "true":
        print("\nTracing is disabled. Set LANGSMITH_TRACING=true in .env.")
        return

    if not api_key or api_key == "your_langsmith_key_here":
        print("\nLangSmith API key is missing or still set to the placeholder.")
        return

    client = Client(api_key=api_key, api_url=endpoint)
    client.create_project(project_name=project, if_exists="ignore")

    result = smoke_test()
    print(f"\nSent test trace: {result}")
    print("Refresh LangSmith and open the project shown above.")


def _redact(value: str) -> str:
    """Hide secrets while still showing whether a value was loaded."""

    if not value:
        return "<not set>"
    if value == "your_langsmith_key_here":
        return "<placeholder>"
    if len(value) <= 8:
        return "<set>"
    return f"{value[:4]}...{value[-4:]}"


if __name__ == "__main__":
    main()
