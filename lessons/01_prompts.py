"""Lesson 01 (basic): prompt templates — ChatPromptTemplate, few-shot, partials.

Run: PYTHONPATH=. python -m lessons.01_prompts
"""
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate


def build_greeting_chain(llm):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a concise assistant."),
        ("human", "Greet {name} in a {style} tone about {topic}."),
    ])
    return prompt | llm


def fewshot_example():
    examples = [
        {"input": "happy", "output": "upbeat"},
        {"input": "sad", "output": "melancholy"},
    ]
    example_prompt = ChatPromptTemplate.from_messages([("human", "{input}"), ("ai", "{output}")])
    return FewShotChatMessagePromptTemplate(example_prompt=example_prompt, examples=examples)


def main():
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from langchain_core.output_parsers import StrOutputParser

    llm = FakeListChatModel(responses=["Hey Ada, compilers all the way!"])
    chain = build_greeting_chain(llm) | StrOutputParser()
    print(chain.invoke({"name": "Ada", "style": "warm", "topic": "compilers"}))
    print(fewshot_example().format(input="angry"))


if __name__ == "__main__":
    main()
