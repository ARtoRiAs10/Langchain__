"""Lesson 05 (intermediate): tools — @tool decorator, ToolNode-shaped dispatch, agent-lite loop.

Run: PYTHONPATH=. python -m lessons.05_tools
"""
from langchain_core.tools import tool


@tool
def word_count(text: str) -> int:
    """Count words in text."""
    return len(text.split())


@tool
def shout(text: str) -> str:
    """Uppercase text with an exclamation."""
    return text.upper() + "!"


TOOLS = {t.name: t for t in [word_count, shout]}


def dispatch(tool_calls: list[dict]) -> list[str]:
    """Agent-lite: execute model-requested tool calls (real agents add the model loop)."""
    results = []
    for call in tool_calls:
        tool = TOOLS[call["name"]]
        results.append(str(tool.invoke(call["args"])))
    return results


def main():
    print(word_count.invoke({"text": "one two three"}))
    print(dispatch([{"name": "shout", "args": {"text": "hello"}}]))


if __name__ == "__main__":
    main()
