"""Interactive command-line chat entry point."""

from __future__ import annotations

import sys

from openai import APIError

from agent_study.models import LLMClient


def main() -> None:
    """Run a small interactive conversation with the configured model."""
    try:
        with LLMClient() as model:
            print(
                f"Chatting with {model.provider} model {model.model}. "
                "Type 'exit' or 'quit' to stop."
            )
            messages: list[dict[str, str]] = [
                {"role": "system", "content": "You are a helpful assistant."}
            ]

            while True:
                try:
                    user_text = input("You: ").strip()
                except EOFError:
                    print()
                    break

                if user_text.lower() in {"exit", "quit"}:
                    break
                if not user_text:
                    continue

                messages.append({"role": "user", "content": user_text})
                print("Assistant: ", end="", flush=True)
                assistant_parts: list[str] = []
                try:
                    for chunk in model.stream_chat(messages):
                        if not chunk.choices:
                            continue
                        text = chunk.choices[0].delta.content
                        if isinstance(text, str):
                            print(text, end="", flush=True)
                            assistant_parts.append(text)
                except APIError as error:
                    messages.pop()
                    print(f"\nModel request failed: {error}", file=sys.stderr)
                    continue

                print()
                messages.append(
                    {"role": "assistant", "content": "".join(assistant_parts)}
                )
    except ValueError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
    except KeyboardInterrupt:
        print("\nChat stopped.")


if __name__ == "__main__":
    main()
