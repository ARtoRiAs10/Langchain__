"""Lesson 04 (intermediate): conversation memory with RunnableWithMessageHistory.
NOTE: LangChain 1.x deprecates this in favour of LangGraph persistence — this lesson
teaches the concept with the classic API; see lesson 10 for the graph-based direction.

Run: PYTHONPATH=. python -m lessons.04_memory
"""
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory


def build_chat(llm):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are helpful and remember the conversation."),
        MessagesPlaceholder("history"),
        ("human", "{input}"),
    ])
    chain = prompt | llm
    store = {}

    def get_session_history(session_id: str):
        return store.setdefault(session_id, InMemoryChatMessageHistory())

    return RunnableWithMessageHistory(chain, get_session_history,
                                      input_messages_key="input", history_messages_key="history")


def main():
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    llm = FakeListChatModel(responses=["Hi!", "Your name is Ada."])
    chat = build_chat(llm)
    cfg = {"configurable": {"session_id": "s1"}}
    print(chat.invoke({"input": "My name is Ada"}, cfg))
    print(chat.invoke({"input": "What is my name?"}, cfg))


if __name__ == "__main__":
    main()
