"""Minimal entry point for the agent-study project."""

import openai


def main() -> None:
    print("Agent Study is ready.")
    print(f"OpenAI SDK version: {openai.__version__}")
    print("Set OPENAI_API_KEY in the environment before making API requests.")


if __name__ == "__main__":
    main()
