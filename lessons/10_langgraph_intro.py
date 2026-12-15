"""Lesson 10 (advanced): state-graph thinking (LangGraph concept, dependency-free mini-runner).

Real LangGraph: StateGraph + nodes + conditional edges, compiled and invoked/streamed.
This mini-runner teaches the same mental model with plain functions: state dicts flow
node -> node until an END decision. Swap in `langgraph` (requirements note) for production graphs.

Run: PYTHONPATH=. python -m lessons.10_langgraph_intro
"""
from collections.abc import Callable


class MiniGraph:
    def __init__(self):
        self.nodes: dict[str, Callable[[dict], dict]] = {}
        self.edges: dict[str, str] = {}
        self.conditional: dict[str, Callable[[dict], str]] = {}

    def add_node(self, name, fn):
        self.nodes[name] = fn
        return self

    def add_edge(self, src, dst):
        self.edges[src] = dst
        return self

    def add_conditional(self, src, fn):
        self.conditional[src] = fn
        return self

    def run(self, state: dict, start: str, max_steps=20) -> dict:
        current, steps = start, 0
        while current != "__end__" and steps < max_steps:
            state = {**state, **self.nodes[current](state)}
            steps += 1
            current = self.conditional[current](state) if current in self.conditional else self.edges.get(current, "__end__")
        state["steps"] = steps
        return state


def build_demo_graph() -> MiniGraph:
    g = MiniGraph()
    g.add_node("retrieve", lambda s: {"docs": ["doc1", "doc2"]})
    g.add_node("answer", lambda s: {"answer": "based on " + ",".join(s["docs"])})
    g.add_node("refine", lambda s: {"answer": s["answer"] + " (refined)"})
    g.add_edge("retrieve", "answer")
    g.add_conditional("answer", lambda s: "refine" if len(s["answer"]) < 30 else "__end__")
    g.add_edge("refine", "__end__")
    return g


def main():
    print(build_demo_graph().run({"question": "hi"}, start="retrieve"))


if __name__ == "__main__":
    main()
